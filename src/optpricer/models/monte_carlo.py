"""Monte Carlo pricing under GBM with variance reduction and MC Greeks.

Design principles
-----------------
- **Exact simulation.** Terminal spots are drawn from the exact log-normal
  law ``S_T = S0 * exp((r - q - vol^2/2) T + vol * W_T)``; there is no
  discretization error, so ``n_steps`` defaults to 1. Multiple steps produce
  the same terminal law (a sum of exact Gaussian increments) and exist only
  for path *display* and future path-dependent payoffs.
- **The standard error is part of the answer.** :func:`mc_price` returns an
  :class:`MCResult` with a 95% confidence interval, never a bare float.
- **Reproducibility.** All randomness flows through
  ``numpy.random.Generator(PCG64(seed))``; the same :class:`MCConfig` gives
  bit-identical results.

Variance reduction
------------------
- **Antithetic variates** pair every draw ``W`` with ``-W``. Statistics are
  computed on *pair averages*: the two legs of a pair are (negatively)
  correlated, so treating them as 2N independent samples would understate
  the standard error; N pair-averages are genuinely i.i.d.
- **Control variate**: the discounted terminal stock ``exp(-rT) S_T`` is a
  martingale with known mean ``S0 exp(-qT)``. The estimator subtracts
  ``beta * (C - E[C])`` with the variance-optimal ``beta = Cov(X,C)/Var(C)``
  estimated from the same sample (the induced bias is O(1/N) and far below
  the Monte Carlo noise; documented trade-off vs. sample splitting).

Greeks
------
- **Pathwise** delta/vega differentiate the payoff along each path and rely
  on interchanging derivative and expectation, valid because the vanilla
  payoff is Lipschitz (a.e. differentiable with integrable envelope). It
  *fails* for discontinuous payoffs (digitals -- Phase 4), where the
  derivative of the expectation has a term the pathwise estimator misses.
- **Finite differences with common random numbers**: central differences
  where the bumped and base estimates reuse the *same* normals. Differencing
  per path and averaging gives an honest standard error for the Greek; with
  independent seeds the difference variance is ~2 Var(payoff)/h^2, which
  explodes as the bump h shrinks.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from optpricer.instruments import VanillaOption
from optpricer.market import Market

__all__ = [
    "FDGreeks",
    "MCConfig",
    "MCEstimate",
    "MCResult",
    "PathwiseGreeks",
    "mc_greeks_fd",
    "mc_greeks_pathwise",
    "mc_price",
    "simulate_paths",
]

_Z95 = 1.959963984540054  # two-sided 95% normal quantile


@dataclass(frozen=True)
class MCConfig:
    """Monte Carlo run configuration.

    Attributes
    ----------
    n_paths : int
        Requested number of paths. With ``antithetic`` the effective count
        is rounded up to an even number and organized as pairs.
    n_steps : int, default 1
        Time steps per path. 1 is exact for European payoffs under GBM
        (see module docstring); >1 only matters for path display and
        future path-dependent payoffs.
    seed : int, default 0
        PCG64 seed; same seed => bit-identical results.
    antithetic : bool, default False
        Pair each draw with its negation; statistics on pair averages.
    control_variate : bool, default False
        Discounted terminal stock as control with sample-optimal beta.
    """

    n_paths: int = 100_000
    n_steps: int = 1
    seed: int = 0
    antithetic: bool = False
    control_variate: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.n_paths, (int, np.integer)) or self.n_paths < 2:
            raise ValueError(f"n_paths must be an integer >= 2, got {self.n_paths!r}")
        if not isinstance(self.n_steps, (int, np.integer)) or self.n_steps < 1:
            raise ValueError(f"n_steps must be a positive integer, got {self.n_steps!r}")


#: Shared immutable default (MCConfig is frozen, so reuse is safe).
_DEFAULT_CONFIG = MCConfig()


@dataclass(frozen=True)
class MCEstimate:
    """A Monte Carlo point estimate with its standard error."""

    value: float
    std_error: float

    @property
    def ci_low(self) -> float:
        """Lower 95% confidence bound."""
        return self.value - _Z95 * self.std_error

    @property
    def ci_high(self) -> float:
        """Upper 95% confidence bound."""
        return self.value + _Z95 * self.std_error


@dataclass(frozen=True)
class MCResult:
    """Monte Carlo price with uncertainty and variance-reduction diagnostics.

    Attributes
    ----------
    price, std_error, ci_low, ci_high : float
        Point estimate and 95% confidence interval.
    n_effective : int
        Number of i.i.d. samples behind the standard error (pairs when
        antithetic).
    vr_factor : float or None
        Variance reduction factor achieved by the control variate,
        ``Var(raw) / Var(adjusted)`` on the same sample; None when the
        control variate is off.
    control_beta : float or None
        Sample-optimal control coefficient; None when the control is off.
    """

    price: float
    std_error: float
    ci_low: float
    ci_high: float
    n_effective: int
    vr_factor: float | None = None
    control_beta: float | None = None


@dataclass(frozen=True)
class PathwiseGreeks:
    """Pathwise-derivative Greek estimates (delta and vega)."""

    delta: MCEstimate
    vega: MCEstimate


@dataclass(frozen=True)
class FDGreeks:
    """Central finite-difference Greeks under common random numbers."""

    delta: MCEstimate
    gamma: MCEstimate
    vega: MCEstimate
    theta: MCEstimate
    rho: MCEstimate

    def as_dict(self) -> dict[str, MCEstimate]:
        """Return the Greeks as a plain ``{name: estimate}`` dict."""
        return {
            "delta": self.delta,
            "gamma": self.gamma,
            "vega": self.vega,
            "theta": self.theta,
            "rho": self.rho,
        }


def _require_european_scalar(
    option: VanillaOption, market: Market, vol: float
) -> tuple[float, float, float]:
    if option.exercise != "european":
        raise TypeError(
            "plain Monte Carlo cannot price American exercise (optimal stopping "
            "requires Longstaff-Schwartz regression -- planned for a later phase); "
            "use optpricer.models.binomial"
        )
    spot = np.asarray(market.spot, dtype=float)
    strike = np.asarray(option.strike, dtype=float)
    expiry = np.asarray(option.expiry, dtype=float)
    if spot.ndim or strike.ndim or expiry.ndim:
        raise ValueError("mc pricing requires scalar spot/strike/expiry; loop over a chain")
    if not np.isfinite(vol) or vol <= 0.0:
        raise ValueError(f"mc pricing requires finite vol > 0, got {vol!r}")
    if float(expiry) <= 0.0:
        raise ValueError("mc pricing requires expiry > 0; price intrinsic value directly")
    return float(spot), float(strike), float(expiry)


def _standard_normals(config: MCConfig) -> NDArray[np.float64]:
    """Draw the (n_samples, n_steps) normals, stacking antithetic pairs.

    With antithetic on, rows [0, m) and [m, 2m) are mirror pairs.
    """
    rng = np.random.Generator(np.random.PCG64(config.seed))
    if config.antithetic:
        m = (config.n_paths + 1) // 2
        z_half = rng.standard_normal((m, config.n_steps))
        return np.concatenate([z_half, -z_half], axis=0)
    return rng.standard_normal((config.n_paths, config.n_steps))


def _total_brownian(z: NDArray[np.float64], expiry: float) -> NDArray[np.float64]:
    """Aggregate per-step normals into W_T ~ N(0, T) per path."""
    n_steps = z.shape[1]
    dt = expiry / n_steps
    return np.sqrt(dt) * z.sum(axis=1)


def _pair_average(x: NDArray[np.float64], antithetic: bool) -> NDArray[np.float64]:
    """Collapse antithetic mirror pairs into their averages (i.i.d. samples)."""
    if not antithetic:
        return x
    m = x.shape[0] // 2
    return 0.5 * (x[:m] + x[m:])


def _mean_se(x: NDArray[np.float64]) -> tuple[float, float]:
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.shape[0]))


def simulate_paths(
    market: Market,
    vol: float,
    expiry: float,
    config: MCConfig,
) -> NDArray[np.float64]:
    """Simulate GBM paths under the risk-neutral measure.

    Returns
    -------
    ndarray, shape (n_samples, n_steps + 1)
        Path values including the initial spot in column 0. Each step is an
        exact log-normal increment with drift ``r - q - vol^2/2``. With
        ``antithetic`` the first and second half of the rows are mirror
        pairs (and ``n_samples`` is the even round-up of ``n_paths``).
    """
    spot = float(np.asarray(market.spot, dtype=float))
    if not np.isfinite(vol) or vol <= 0.0:
        raise ValueError(f"simulate_paths requires finite vol > 0, got {vol!r}")
    if expiry <= 0.0:
        raise ValueError("simulate_paths requires expiry > 0")
    z = _standard_normals(config)
    dt = expiry / config.n_steps
    drift = (market.rate - market.div_yield - 0.5 * vol * vol) * dt
    log_increments = drift + vol * np.sqrt(dt) * z
    log_paths = np.cumsum(log_increments, axis=1)
    paths = np.empty((z.shape[0], config.n_steps + 1))
    paths[:, 0] = spot
    paths[:, 1:] = spot * np.exp(log_paths)
    return paths


def _terminal_state(
    option: VanillaOption, market: Market, vol: float, config: MCConfig
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """Terminal spots and total Brownian increments plus (strike, expiry)."""
    spot, strike, expiry = _require_european_scalar(option, market, vol)
    z = _standard_normals(config)
    w = _total_brownian(z, expiry)
    drift = (market.rate - market.div_yield - 0.5 * vol * vol) * expiry
    terminal = spot * np.exp(drift + vol * w)
    return terminal, w, strike, expiry


def mc_price(
    option: VanillaOption,
    market: Market,
    vol: float,
    config: MCConfig = _DEFAULT_CONFIG,
) -> MCResult:
    """Monte Carlo price of a European option with a 95% confidence interval.

    Parameters
    ----------
    option : VanillaOption
        European contract (American exercise raises: see module docstring).
    market : Market
        Market state (scalar spot).
    vol : float
        Annualized volatility, strictly positive.
    config : MCConfig
        Paths, seed and variance-reduction switches.

    Returns
    -------
    MCResult
        Price, standard error, 95% CI, effective sample count and (when the
        control variate is on) the variance reduction factor and beta.
    """
    terminal, _, strike, expiry = _terminal_state(option, market, vol, config)
    disc = np.exp(-market.rate * expiry)
    sign = 1.0 if option.is_call else -1.0
    payoffs = disc * np.maximum(sign * (terminal - strike), 0.0)

    samples = _pair_average(payoffs, config.antithetic)
    vr_factor: float | None = None
    beta: float | None = None
    if config.control_variate:
        control = _pair_average(disc * terminal, config.antithetic)
        control_mean = float(np.asarray(market.spot, dtype=float)) * np.exp(
            -market.div_yield * expiry
        )
        var_raw = samples.var(ddof=1)
        cov = np.cov(samples, control, ddof=1)
        beta = float(cov[0, 1] / cov[1, 1])
        samples = samples - beta * (control - control_mean)
        var_adj = samples.var(ddof=1)
        vr_factor = float(var_raw / var_adj) if var_adj > 0 else float("inf")

    price, se = _mean_se(samples)
    return MCResult(
        price=price,
        std_error=se,
        ci_low=price - _Z95 * se,
        ci_high=price + _Z95 * se,
        n_effective=samples.shape[0],
        vr_factor=vr_factor,
        control_beta=beta,
    )


def mc_greeks_pathwise(
    option: VanillaOption,
    market: Market,
    vol: float,
    config: MCConfig = _DEFAULT_CONFIG,
) -> PathwiseGreeks:
    """Pathwise-derivative estimates of delta and vega.

    Differentiating the discounted payoff along each path (justified by
    dominated convergence for Lipschitz payoffs)::

        d payoff / dS0    = 1{exercise} * sign * S_T / S0
        d payoff / dsigma = 1{exercise} * sign * S_T * (W_T - sigma * T)

    using ``dS_T/dS0 = S_T/S0`` and ``d log S_T / dsigma = W_T - sigma*T``.
    The indicator's own derivative contributes nothing here because the
    payoff is continuous at the kink -- for discontinuous payoffs
    (digitals) this argument breaks and pathwise estimators are biased.

    Returns
    -------
    PathwiseGreeks
        Delta and vega with standard errors (pair-based when antithetic).
    """
    terminal, w, strike, expiry = _terminal_state(option, market, vol, config)
    spot = float(np.asarray(market.spot, dtype=float))
    disc = np.exp(-market.rate * expiry)
    if option.is_call:
        active = (terminal > strike).astype(float)
    else:
        active = -(terminal < strike).astype(float)
    delta_samples = _pair_average(disc * active * terminal / spot, config.antithetic)
    vega_samples = _pair_average(
        disc * active * terminal * (w - vol * expiry), config.antithetic
    )
    delta, delta_se = _mean_se(delta_samples)
    vega, vega_se = _mean_se(vega_samples)
    return PathwiseGreeks(
        delta=MCEstimate(delta, delta_se), vega=MCEstimate(vega, vega_se)
    )


def _discounted_payoffs_from_w(
    option: VanillaOption,
    market: Market,
    vol: float,
    w_unit: NDArray[np.float64],
    *,
    spot: float,
    expiry: float,
) -> NDArray[np.float64]:
    """Per-path discounted payoffs from unit-variance draws (CRN kernel).

    ``w_unit`` is W_T / sqrt(T), invariant to bumps in spot, vol, rate and
    expiry -- bumped scenarios reuse exactly these draws.
    """
    strike = float(np.asarray(option.strike, dtype=float))
    w = np.sqrt(expiry) * w_unit
    drift = (market.rate - market.div_yield - 0.5 * vol * vol) * expiry
    terminal = spot * np.exp(drift + vol * w)
    sign = 1.0 if option.is_call else -1.0
    return np.exp(-market.rate * expiry) * np.maximum(sign * (terminal - strike), 0.0)


def mc_greeks_fd(
    option: VanillaOption,
    market: Market,
    vol: float,
    config: MCConfig = _DEFAULT_CONFIG,
    *,
    rel_spot_bump: float = 0.01,
    vol_bump: float = 0.01,
    rate_bump: float = 1e-4,
    expiry_bump: float = 1.0 / 365.0,
    common_random_numbers: bool = True,
) -> FDGreeks:
    """Central finite-difference Greeks (delta, gamma, vega, theta, rho).

    All bumped scenarios reuse the same normal draws (common random
    numbers), and the difference is taken *per path* before averaging, so
    each Greek carries an honest standard error. Set
    ``common_random_numbers=False`` to draw independent normals for every
    bumped scenario -- the estimates stay unbiased but their variance blows
    up by ~``Var(payoff) / bump^2`` (exposed for demonstration purposes).

    Theta is reported per year as the calendar-time derivative
    ``dV/dt = -dV/dT``.

    Returns
    -------
    FDGreeks
        Five Greeks with standard errors (pair-based when antithetic).
    """
    spot, _, expiry = _require_european_scalar(option, market, vol)
    w_unit = _total_brownian(_standard_normals(config), 1.0)

    def draws(scenario_offset: int) -> NDArray[np.float64]:
        if common_random_numbers:
            return w_unit
        alt = replace(config, seed=config.seed + scenario_offset)
        return _total_brownian(_standard_normals(alt), 1.0)

    def payoffs(
        w: NDArray[np.float64],
        *,
        spot_: float | None = None,
        vol_: float | None = None,
        rate_: float | None = None,
        expiry_: float | None = None,
    ) -> NDArray[np.float64]:
        mkt = market if rate_ is None else replace(market, rate=rate_)
        return _discounted_payoffs_from_w(
            option,
            mkt,
            vol if vol_ is None else vol_,
            w,
            spot=spot if spot_ is None else spot_,
            expiry=expiry if expiry_ is None else expiry_,
        )

    def estimate(diff: NDArray[np.float64]) -> MCEstimate:
        samples = _pair_average(diff, config.antithetic)
        value, se = _mean_se(samples)
        return MCEstimate(value, se)

    h_s = rel_spot_bump * spot
    base = payoffs(draws(0))
    up_s = payoffs(draws(1), spot_=spot + h_s)
    dn_s = payoffs(draws(2), spot_=spot - h_s)
    delta = estimate((up_s - dn_s) / (2.0 * h_s))
    gamma = estimate((up_s - 2.0 * base + dn_s) / (h_s * h_s))

    h_v = min(vol_bump, 0.5 * vol)
    vega = estimate(
        (payoffs(draws(3), vol_=vol + h_v) - payoffs(draws(4), vol_=vol - h_v)) / (2.0 * h_v)
    )
    rho = estimate(
        (
            payoffs(draws(5), rate_=market.rate + rate_bump)
            - payoffs(draws(6), rate_=market.rate - rate_bump)
        )
        / (2.0 * rate_bump)
    )
    h_t = min(expiry_bump, 0.5 * expiry)
    theta = estimate(
        -(
            payoffs(draws(7), expiry_=expiry + h_t)
            - payoffs(draws(8), expiry_=expiry - h_t)
        )
        / (2.0 * h_t)
    )
    return FDGreeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)
