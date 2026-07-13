"""Implied-volatility solver.

Inverts the Black-Scholes price for volatility with a three-stage scheme:

1. **Validate** the target price against model-free no-arbitrage bounds
   (:func:`optpricer.validation.no_arb_bounds`), raising
   :class:`~optpricer.validation.ArbitrageViolationError` if violated.
2. **Seed** with the Brenner-Subrahmanyam (1988) at-the-money approximation
   ``sigma0 = sqrt(2 pi / T) * price / (S exp(-qT))`` (adapted for carry via
   the dividend-discounted spot).
3. **Newton-Raphson** using analytic vega; on stall or divergence (vega
   below tolerance, iteration cap hit, or the iterate leaving the vol
   bracket) it falls back to **Brent** on ``[1e-6, 5.0]``.

Convergence is measured in price space (``tol``, default ``1e-10``), with an
additional Newton-step criterion in vol space so that tiny-vega (deep OTM)
solutions are refined by Brent rather than accepted at meaningless accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from optpricer.instruments import EuropeanOption
from optpricer.market import Market
from optpricer.models.black_scholes import bs_price, bs_vega
from optpricer.validation import ArbitrageViolationError, no_arb_bounds

__all__ = ["IVResult", "implied_vol", "implied_vol_vectorized"]

VOL_MIN = 1e-6
VOL_MAX = 5.0
_VEGA_FLOOR = 1e-12
_STEP_TOL = 1e-10


@dataclass
class IVResult:
    """Diagnostics from an implied-vol solve.

    Attributes
    ----------
    vol : float
        The implied volatility.
    method : {"newton", "brent"}
        Which stage produced the answer.
    n_iter : int
        Newton iterations used (before any Brent fallback).
    seed : float
        Brenner-Subrahmanyam starting vol.
    path : list of (float, float)
        ``(vol, price)`` pairs evaluated, in order (Newton iterates, then
        Brent function evaluations if the fallback triggered).
    """

    vol: float
    method: str
    n_iter: int
    seed: float
    path: list[tuple[float, float]] = field(default_factory=list)


def _bs_seed(target_price: float, option: EuropeanOption, market: Market) -> float:
    """Brenner-Subrahmanyam ATM approximation, clipped to the solver bracket."""
    expiry = float(np.asarray(option.expiry, dtype=float))
    spot_q = float(np.asarray(market.spot, dtype=float)) * float(
        np.exp(-market.div_yield * expiry)
    )
    seed = float(np.sqrt(2.0 * np.pi / expiry) * target_price / spot_q)
    return float(np.clip(seed, 1e-4, VOL_MAX))


def implied_vol(
    target_price: float,
    option: EuropeanOption,
    market: Market,
    *,
    tol: float = 1e-10,
    max_iter: int = 100,
    full_output: bool = False,
) -> float | IVResult:
    """Implied Black-Scholes volatility of a European option price.

    Parameters
    ----------
    target_price : float
        Observed option price. Must lie strictly inside the no-arbitrage
        bounds.
    option : EuropeanOption
        Contract terms (scalar strike/expiry; use
        :func:`implied_vol_vectorized` for arrays). ``expiry`` must be
        strictly positive.
    market : Market
        Market state (scalar spot).
    tol : float, default 1e-10
        Convergence tolerance in *price* space.
    max_iter : int, default 100
        Newton iteration cap before falling back to Brent.
    full_output : bool, default False
        If True, return an :class:`IVResult` with solver diagnostics
        instead of a bare float.

    Returns
    -------
    float or IVResult
        The implied volatility (annualized, absolute).

    Raises
    ------
    ArbitrageViolationError
        If ``target_price`` is outside the no-arbitrage bounds.
    ValueError
        If the implied vol lies outside the solver bracket
        ``[1e-6, 5.0]``, or inputs are not scalar.
    """
    price = float(target_price)
    expiry = np.asarray(option.expiry, dtype=float)
    strike = np.asarray(option.strike, dtype=float)
    spot = np.asarray(market.spot, dtype=float)
    if expiry.ndim or strike.ndim or spot.ndim:
        raise ValueError(
            "implied_vol expects scalar strike/expiry/spot; "
            "use implied_vol_vectorized for arrays"
        )
    if float(expiry) <= 0.0:
        raise ValueError("implied_vol requires strictly positive expiry")
    if not np.isfinite(price):
        raise ValueError(f"target_price must be finite, got {target_price!r}")

    lower, upper = no_arb_bounds(option, market)
    if not (lower <= price <= upper):
        raise ArbitrageViolationError(
            f"target_price {price:.10g} violates no-arbitrage bounds "
            f"[{lower:.10g}, {upper:.10g}] for this {option.kind} "
            f"(spot={float(spot):.10g}, strike={float(strike):.10g}, "
            f"expiry={float(expiry):.10g})"
        )

    seed = _bs_seed(price, option, market)
    path: list[tuple[float, float]] = []

    # --- Stage 1: Newton-Raphson with analytic vega -----------------------
    sigma = seed
    newton_iters = 0
    for _ in range(max_iter):
        newton_iters += 1
        model_price = float(bs_price(option, market, sigma))
        path.append((sigma, model_price))
        diff = model_price - price
        vega = float(bs_vega(option, market, sigma))
        if vega < _VEGA_FLOOR:
            break  # flat price function: Newton is hopeless here
        step = diff / vega
        sigma_new = sigma - step
        if not (VOL_MIN <= sigma_new <= VOL_MAX):
            break  # left the bracket: let Brent take over
        if abs(diff) < tol and abs(step) < _STEP_TOL:
            if full_output:
                return IVResult(sigma_new, "newton", newton_iters, seed, path)
            return sigma_new
        sigma = sigma_new

    # --- Stage 2: Brent on [VOL_MIN, VOL_MAX] ------------------------------
    def objective(s: float) -> float:
        p = float(bs_price(option, market, s))
        path.append((s, p))
        return p - price

    f_lo = objective(VOL_MIN)
    f_hi = objective(VOL_MAX)
    if f_lo > 0.0:
        raise ValueError(
            f"target_price {price:.10g} is below the price at vol={VOL_MIN:g}; "
            f"implied vol is smaller than the solver bracket [{VOL_MIN:g}, {VOL_MAX:g}]"
        )
    if f_hi < 0.0:
        raise ValueError(
            f"target_price {price:.10g} is above the price at vol={VOL_MAX:g}; "
            f"implied vol is larger than the solver bracket [{VOL_MIN:g}, {VOL_MAX:g}]"
        )
    root = float(brentq(objective, VOL_MIN, VOL_MAX, xtol=1e-14, rtol=1e-15, maxiter=200))
    if full_output:
        return IVResult(root, "brent", newton_iters, seed, path)
    return root


def implied_vol_vectorized(
    target_prices: ArrayLike,
    option: EuropeanOption,
    market: Market,
    *,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> NDArray[np.float64]:
    """Implied vols for arrays of prices/strikes/expiries.

    Broadcasts ``target_prices`` against ``option.strike`` and
    ``option.expiry`` (spot must be scalar) and solves element-wise.
    Fails loudly: any element that violates bounds or cannot be bracketed
    raises, with the offending index in the message.

    Returns
    -------
    ndarray
        Implied vols with the broadcast shape.
    """
    prices = np.asarray(target_prices, dtype=float)
    strike = np.asarray(option.strike, dtype=float)
    expiry = np.asarray(option.expiry, dtype=float)
    prices_b, strike_b, expiry_b = np.broadcast_arrays(prices, strike, expiry)
    out = np.empty(prices_b.shape, dtype=float)
    it = np.nditer(prices_b, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        element = EuropeanOption(
            strike=float(strike_b[idx]), expiry=float(expiry_b[idx]), kind=option.kind
        )
        try:
            vol = implied_vol(
                float(prices_b[idx]), element, market, tol=tol, max_iter=max_iter
            )
        except (ArbitrageViolationError, ValueError) as exc:
            raise type(exc)(f"element {idx}: {exc}") from exc
        assert isinstance(vol, float)
        out[idx] = vol
    return out
