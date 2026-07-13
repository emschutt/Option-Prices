"""Analytic Black-Scholes-Merton pricing and Greeks.

Implements the generalized Black-Scholes model with a continuous dividend
yield (Merton 1973). All functions are fully vectorized: ``strike``,
``expiry``, ``spot`` and ``vol`` may be NumPy arrays and are broadcast
together, so an entire option chain prices in a single call.

Conventions
-----------
- Time is a year fraction (ACT/365); rates and dividend yields are
  continuously compounded and annualized.
- ``vega`` is the price sensitivity per *unit* of volatility (i.e. per
  100 vol points); divide by 100 for the market "per vol point" quote.
- ``theta`` is the calendar-time derivative per *year*; use
  :func:`theta_per_day` for the per-calendar-day figure.
- ``rho`` is the sensitivity per unit of rate (per 100bp x 100).

Edge cases (documented, not silent)
-----------------------------------
- ``expiry == 0`` returns intrinsic value; ``vol == 0`` returns the
  discounted deterministic payoff ``exp(-r*T) * max(s*(F - K), 0)``.
- At those degenerate points the Greeks are the pointwise limits:
  delta becomes a discounted step function, gamma and vega are set to 0
  (the true limit at the kink ``F == K`` is +inf; 0 is a documented
  convention for a measure-zero point), theta and rho take their
  deterministic-payoff limits.
- Deep ITM/OTM inputs cannot overflow: ``d1/d2`` grow like ``log(S/K)``
  and ``scipy.stats.norm`` handles large ``|d|`` by saturating cleanly at
  0/1 in double precision, so no log-cdf tricks are required for pricing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from optpricer.instruments import EuropeanOption
from optpricer.market import Market

__all__ = ["Greeks", "bs_greeks", "bs_price", "bs_vega", "theta_per_day"]

FloatOrArray = float | NDArray[np.float64]


@dataclass(frozen=True)
class Greeks:
    """Analytic Black-Scholes Greeks.

    Attributes
    ----------
    delta : float or ndarray
        dV/dS. In ``[0, exp(-q*T)]`` for calls, ``[-exp(-q*T), 0]`` for puts.
    gamma : float or ndarray
        d2V/dS2, identical for calls and puts. Non-negative.
    vega : float or ndarray
        dV/dsigma per unit of vol. Non-negative, identical for calls/puts.
    theta : float or ndarray
        dV/dt per year (calendar-time decay; usually negative for
        long options, but can be positive for deep-ITM puts or
        high-dividend calls).
    rho : float or ndarray
        dV/dr per unit of rate.
    """

    delta: FloatOrArray
    gamma: FloatOrArray
    vega: FloatOrArray
    theta: FloatOrArray
    rho: FloatOrArray

    def as_dict(self) -> dict[str, FloatOrArray]:
        """Return the Greeks as a plain ``{name: value}`` dict."""
        return asdict(self)


def _validated_vol(vol: ArrayLike) -> NDArray[np.float64]:
    sigma = np.asarray(vol, dtype=float)
    if not np.all(np.isfinite(sigma)) or np.any(sigma < 0.0):
        raise ValueError(f"vol must be finite and non-negative, got {vol!r}")
    return sigma


def _maybe_scalar(x: NDArray[np.float64]) -> FloatOrArray:
    """Collapse 0-d arrays to Python floats so scalar-in gives scalar-out."""
    return float(x) if x.ndim == 0 else x


def _broadcast_inputs(
    option: EuropeanOption, market: Market, vol: ArrayLike
) -> tuple[NDArray[np.float64], ...]:
    """Broadcast (spot, strike, expiry, vol) to a common shape as float arrays."""
    if option.exercise != "european":
        raise TypeError(
            f"Black-Scholes prices European exercise only, got {option.exercise!r}; "
            "use optpricer.models.binomial for American options"
        )
    sigma = _validated_vol(vol)
    spot = np.asarray(market.spot, dtype=float)
    strike = np.asarray(option.strike, dtype=float)
    expiry = np.asarray(option.expiry, dtype=float)
    return tuple(np.broadcast_arrays(spot, strike, expiry, sigma))


def _d1_d2(
    spot: NDArray[np.float64],
    strike: NDArray[np.float64],
    expiry: NDArray[np.float64],
    rate: float,
    div_yield: float,
    vol: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Compute d1, d2 with degenerate points replaced by their limits.

    Where ``expiry <= 0`` or ``vol <= 0`` (the ``degenerate`` mask, returned
    as third element), d1 and d2 are set to ``+inf``/``-inf``/``0`` according
    to the sign of the forward moneyness ``F - K``, which makes ``N(d1)``,
    ``N(d2)`` evaluate to the correct deterministic limits.
    """
    degenerate = (expiry <= 0.0) | (vol <= 0.0)
    t_safe = np.where(degenerate, 1.0, expiry)
    sig_safe = np.where(degenerate, 1.0, vol)
    sqrt_t = np.sqrt(t_safe)
    d1 = (np.log(spot / strike) + (rate - div_yield + 0.5 * sig_safe**2) * t_safe) / (
        sig_safe * sqrt_t
    )
    d2 = d1 - sig_safe * sqrt_t
    # Sign of forward moneyness F - K decides the deterministic limit.
    fwd_log_moneyness = np.log(spot / strike) + (rate - div_yield) * expiry
    limit = np.where(
        fwd_log_moneyness > 0.0, np.inf, np.where(fwd_log_moneyness < 0.0, -np.inf, 0.0)
    )
    d1 = np.where(degenerate, limit, d1)
    d2 = np.where(degenerate, limit, d2)
    return d1, d2, degenerate


def bs_price(option: EuropeanOption, market: Market, vol: ArrayLike) -> FloatOrArray:
    """Black-Scholes-Merton price of a European option.

    Parameters
    ----------
    option : EuropeanOption
        Contract terms (strike, expiry in ACT/365 year fractions, kind).
    market : Market
        Market state (spot, continuously compounded rate and dividend yield).
    vol : array_like
        Annualized volatility (absolute, e.g. ``0.20`` for 20%). Must be
        finite and non-negative; broadcasts against strikes/expiries/spot.

    Returns
    -------
    float or ndarray
        Option price(s), matching the broadcast shape of the inputs
        (scalar in, scalar out).

    Notes
    -----
    Merton (1973) form with continuous dividend yield ``q``::

        call = S exp(-qT) N(d1) - K exp(-rT) N(d2)
        put  = K exp(-rT) N(-d2) - S exp(-qT) N(-d1)
        d1   = [ln(S/K) + (r - q + sigma^2/2) T] / (sigma sqrt(T))
        d2   = d1 - sigma sqrt(T)

    ``expiry == 0`` returns intrinsic value; ``vol == 0`` returns the
    discounted deterministic payoff.
    """
    spot, strike, expiry, sigma = _broadcast_inputs(option, market, vol)
    r, q = market.rate, market.div_yield
    d1, d2, degenerate = _d1_d2(spot, strike, expiry, r, q, sigma)
    disc_r = np.exp(-r * expiry)
    disc_q = np.exp(-q * expiry)
    if option.is_call:
        price = spot * disc_q * norm.cdf(d1) - strike * disc_r * norm.cdf(d2)
        deterministic = np.maximum(spot * disc_q - strike * disc_r, 0.0)
    else:
        price = strike * disc_r * norm.cdf(-d2) - spot * disc_q * norm.cdf(-d1)
        deterministic = np.maximum(strike * disc_r - spot * disc_q, 0.0)
    price = np.where(degenerate, deterministic, price)
    # Guard against float cancellation dipping microscopically below zero.
    price = np.maximum(price, 0.0)
    return _maybe_scalar(price)


def bs_greeks(option: EuropeanOption, market: Market, vol: ArrayLike) -> Greeks:
    """Analytic Black-Scholes-Merton Greeks (no finite differences).

    Parameters
    ----------
    option, market, vol
        Same as :func:`bs_price`.

    Returns
    -------
    Greeks
        Dataclass with ``delta, gamma, vega, theta, rho`` (scalars or
        broadcast arrays). See module docstring for unit conventions:
        theta per year, vega per unit vol, rho per unit rate.
    """
    spot, strike, expiry, sigma = _broadcast_inputs(option, market, vol)
    r, q = market.rate, market.div_yield
    d1, d2, degenerate = _d1_d2(spot, strike, expiry, r, q, sigma)
    disc_r = np.exp(-r * expiry)
    disc_q = np.exp(-q * expiry)
    t_safe = np.where(degenerate, 1.0, expiry)
    sig_safe = np.where(degenerate, 1.0, sigma)
    sqrt_t = np.sqrt(t_safe)
    # pdf(d1) with the degenerate limit phi -> 0 applied explicitly (at the
    # kink F == K the true gamma/vega limit is +inf; we document 0 instead).
    pdf_d1 = np.where(degenerate, 0.0, norm.pdf(d1))

    gamma = disc_q * pdf_d1 / (spot * sig_safe * sqrt_t)
    vega = spot * disc_q * pdf_d1 * sqrt_t
    theta_diffusion = -spot * disc_q * pdf_d1 * sig_safe / (2.0 * sqrt_t)

    if option.is_call:
        n_d1 = norm.cdf(d1)
        n_d2 = norm.cdf(d2)
        delta = disc_q * n_d1
        theta = theta_diffusion + q * spot * disc_q * n_d1 - r * strike * disc_r * n_d2
        rho = strike * expiry * disc_r * n_d2
    else:
        n_md1 = norm.cdf(-d1)
        n_md2 = norm.cdf(-d2)
        delta = -disc_q * n_md1
        theta = theta_diffusion - q * spot * disc_q * n_md1 + r * strike * disc_r * n_md2
        rho = -strike * expiry * disc_r * n_md2

    return Greeks(
        delta=_maybe_scalar(delta),
        gamma=_maybe_scalar(gamma),
        vega=_maybe_scalar(vega),
        theta=_maybe_scalar(theta),
        rho=_maybe_scalar(rho),
    )


def bs_vega(option: EuropeanOption, market: Market, vol: ArrayLike) -> FloatOrArray:
    """Analytic vega only (cheaper than :func:`bs_greeks` for solvers).

    Identical for calls and puts; per unit of volatility.
    """
    spot, strike, expiry, sigma = _broadcast_inputs(option, market, vol)
    r, q = market.rate, market.div_yield
    d1, _, degenerate = _d1_d2(spot, strike, expiry, r, q, sigma)
    pdf_d1 = np.where(degenerate, 0.0, norm.pdf(d1))
    sqrt_t = np.sqrt(np.where(degenerate, 1.0, expiry))
    vega = spot * np.exp(-q * expiry) * pdf_d1 * sqrt_t
    return _maybe_scalar(vega)


def theta_per_day(theta_per_year: Any) -> FloatOrArray:
    """Convert per-year theta to per-calendar-day (ACT/365) theta."""
    result = np.asarray(theta_per_year, dtype=float) / 365.0
    return _maybe_scalar(result)
