"""Cox-Ross-Rubinstein binomial tree with American exercise.

Prices European and American vanilla options on a recombining CRR lattice
with continuous dividend yield. Backward induction is vectorized: each time
slice is a NumPy array and the induction step is one fused array expression,
so there are no Python-level per-node loops.

Conventions match the analytic core (:mod:`optpricer.models.black_scholes`):
ACT/365 year fractions, continuously compounded rates, theta per year, vega
per unit vol, rho per unit rate.

CRR parameterization
--------------------
With ``dt = T / n``::

    u = exp(vol * sqrt(dt)),  d = 1/u,
    p = (exp((r - q) * dt) - d) / (u - d)

The tree requires strictly positive ``vol`` and ``expiry`` and scalar
contract terms (lattices do not broadcast over strikes; loop over a chain
instead). Inputs that put ``p`` outside (0, 1) -- extreme drift relative to
``vol * sqrt(dt)`` -- raise instead of silently producing garbage.

European tree prices converge to Black-Scholes at rate O(1/n) with the
classic even/odd oscillation; the ``richardson`` flag averages the n and
n + 1 step trees, which cancels the leading oscillatory term.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from optpricer.instruments import VanillaOption
from optpricer.market import Market
from optpricer.models.black_scholes import Greeks

__all__ = ["binomial_greeks", "binomial_price", "exercise_boundary"]


def _scalar_terms(option: VanillaOption, market: Market, vol: float) -> tuple[float, float, float]:
    """Validate and unpack (spot, strike, expiry) as scalars; vol > 0, T > 0."""
    spot = np.asarray(market.spot, dtype=float)
    strike = np.asarray(option.strike, dtype=float)
    expiry = np.asarray(option.expiry, dtype=float)
    if spot.ndim or strike.ndim or expiry.ndim:
        raise ValueError(
            "the binomial engine requires scalar spot/strike/expiry; "
            "loop over a chain (lattices do not broadcast)"
        )
    if not np.isfinite(vol) or vol <= 0.0:
        raise ValueError(f"binomial tree requires finite vol > 0, got {vol!r}")
    if float(expiry) <= 0.0:
        raise ValueError("binomial tree requires expiry > 0; price intrinsic value directly")
    return float(spot), float(strike), float(expiry)


def _validated_steps(n_steps: int) -> int:
    if not isinstance(n_steps, (int, np.integer)) or n_steps < 1:
        raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}")
    return int(n_steps)


def _crr_engine(
    option: VanillaOption,
    market: Market,
    vol: float,
    n_steps: int,
    *,
    want_boundary: bool = False,
) -> tuple[float, dict[str, NDArray[np.float64]], NDArray[np.float64]]:
    """Run one CRR backward induction.

    Returns
    -------
    price : float
    slices : dict
        ``"v1"`` and ``"v2"`` -- option values on the first two time slices
        (2 and 3 nodes), used for lattice Greeks. Empty when ``n_steps < 2``.
    boundary : ndarray
        Critical exercise spot per time step (NaN where no node exercises);
        filled only when ``want_boundary`` and the option is American.
    """
    spot, strike, expiry = _scalar_terms(option, market, vol)
    n = _validated_steps(n_steps)
    r, q = market.rate, market.div_yield
    american = option.exercise == "american"

    dt = expiry / n
    u = np.exp(vol * np.sqrt(dt))
    d = 1.0 / u
    growth = np.exp((r - q) * dt)
    p = (growth - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(
            f"CRR risk-neutral probability p={p:.6g} outside (0, 1): "
            "drift per step exceeds vol*sqrt(dt); increase n_steps or check inputs"
        )
    disc = np.exp(-r * dt)
    sign = 1.0 if option.is_call else -1.0

    # Terminal slice: node j has j up-moves, spot = S * u^(2j - n).
    j = np.arange(n + 1, dtype=float)
    node_spots = spot * u ** (2.0 * j - n)
    values = np.maximum(sign * (node_spots - strike), 0.0)

    boundary = np.full(n + 1, np.nan)
    if want_boundary and american:
        exercised = values > 0.0
        if exercised.any():
            ex_spots = node_spots[exercised]
            boundary[n] = ex_spots.min() if option.is_call else ex_spots.max()

    slices: dict[str, NDArray[np.float64]] = {}
    for step in range(n - 1, -1, -1):
        values = disc * (p * values[1:] + (1.0 - p) * values[:-1])
        if american:
            j = np.arange(step + 1, dtype=float)
            node_spots = spot * u ** (2.0 * j - step)
            intrinsic = np.maximum(sign * (node_spots - strike), 0.0)
            if want_boundary:
                exercised = (intrinsic >= values - 1e-12) & (intrinsic > 0.0)
                if exercised.any():
                    ex_spots = node_spots[exercised]
                    boundary[step] = ex_spots.min() if option.is_call else ex_spots.max()
            values = np.maximum(values, intrinsic)
        if step == 2:
            slices["v2"] = values.copy()
        elif step == 1:
            slices["v1"] = values.copy()

    return float(values[0]), slices, boundary


def binomial_price(
    option: VanillaOption,
    market: Market,
    vol: float,
    n_steps: int = 500,
    *,
    richardson: bool = False,
) -> float:
    """CRR binomial price of a European or American vanilla option.

    Parameters
    ----------
    option : VanillaOption
        European or American contract (scalar strike/expiry).
    market : Market
        Market state (scalar spot).
    vol : float
        Annualized volatility, strictly positive.
    n_steps : int, default 500
        Number of tree steps.
    richardson : bool, default False
        Average the ``n_steps`` and ``n_steps + 1`` trees to cancel the
        even/odd oscillation of the CRR scheme.

    Returns
    -------
    float
        Option price.
    """
    price, _, _ = _crr_engine(option, market, vol, n_steps)
    if not richardson:
        return price
    price_next, _, _ = _crr_engine(option, market, vol, n_steps + 1)
    return 0.5 * (price + price_next)


def binomial_greeks(
    option: VanillaOption,
    market: Market,
    vol: float,
    n_steps: int = 500,
) -> Greeks:
    """Tree Greeks: delta/gamma/theta read off the lattice, vega/rho by bump.

    Delta and gamma come from the first two time slices of the *same* tree
    (no repricing); theta compares the root with the middle node two steps
    ahead, where the spot returns to ``S`` (u*d = 1), so it is a pure
    calendar-time difference reported per year. Vega and rho are central
    bump-and-reprice differences (the lattice offers no direct read-off).

    Parameters
    ----------
    option, market, vol, n_steps
        As in :func:`binomial_price`; requires ``n_steps >= 2``.

    Returns
    -------
    Greeks
        Same dataclass and unit conventions as the analytic core.
    """
    n = _validated_steps(n_steps)
    if n < 2:
        raise ValueError("binomial_greeks requires n_steps >= 2 for lattice delta/gamma/theta")
    spot, _, expiry = _scalar_terms(option, market, vol)
    price, slices, _ = _crr_engine(option, market, vol, n)
    dt = expiry / n
    u = np.exp(vol * np.sqrt(dt))
    d = 1.0 / u
    v1, v2 = slices["v1"], slices["v2"]

    s_up, s_dn = spot * u, spot * d
    delta = (v1[1] - v1[0]) / (s_up - s_dn)

    s_uu, s_dd = spot * u * u, spot * d * d
    delta_up = (v2[2] - v2[1]) / (s_uu - spot)
    delta_dn = (v2[1] - v2[0]) / (spot - s_dd)
    gamma = (delta_up - delta_dn) / (0.5 * (s_uu - s_dd))

    # Node (2, 1) has spot S again (u*d = 1): value change over 2*dt is theta.
    theta = (v2[1] - price) / (2.0 * dt)

    h_vol = min(1e-3, 0.5 * vol)
    vega = (
        binomial_price(option, market, vol + h_vol, n)
        - binomial_price(option, market, vol - h_vol, n)
    ) / (2.0 * h_vol)
    h_r = 1e-4
    rho = (
        binomial_price(option, replace(market, rate=market.rate + h_r), vol, n)
        - binomial_price(option, replace(market, rate=market.rate - h_r), vol, n)
    ) / (2.0 * h_r)

    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


def exercise_boundary(
    option: VanillaOption,
    market: Market,
    vol: float,
    n_steps: int = 500,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Early-exercise boundary of an American option on the CRR lattice.

    At each time step, the critical spot separating the hold and exercise
    regions: the highest exercised node for a put, the lowest for a call.
    Steps where no node exercises hold NaN (e.g. every step of a call on a
    non-dividend stock, which is never exercised early).

    Parameters
    ----------
    option : VanillaOption
        Must be American.
    market, vol, n_steps
        As in :func:`binomial_price`.

    Returns
    -------
    (times, boundary) : tuple of ndarray
        ``times`` in year fractions from now (0 to expiry inclusive,
        ``n_steps + 1`` points) and the critical spot at each time.
    """
    if option.exercise != "american":
        raise TypeError("exercise_boundary is defined for American options only")
    _, _, expiry = _scalar_terms(option, market, vol)
    n = _validated_steps(n_steps)
    _, _, boundary = _crr_engine(option, market, vol, n, want_boundary=True)
    times = np.linspace(0.0, expiry, n + 1)
    return times, boundary
