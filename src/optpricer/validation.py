"""No-arbitrage validation helpers.

Model-free bounds and put-call parity for European options under continuous
dividend yield. These are used by the implied-vol solver to reject
unattainable prices loudly (rather than returning silent NaNs) and are
handy as sanity checks on market data.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from optpricer.instruments import EuropeanOption
from optpricer.market import Market

__all__ = ["ArbitrageViolationError", "no_arb_bounds", "parity_gap"]

FloatOrArray = float | NDArray[np.float64]


class ArbitrageViolationError(ValueError):
    """Raised when a price violates model-free no-arbitrage bounds."""


def _maybe_scalar(x: NDArray[np.float64]) -> FloatOrArray:
    return float(x) if x.ndim == 0 else x


def no_arb_bounds(option: EuropeanOption, market: Market) -> tuple[FloatOrArray, FloatOrArray]:
    """Model-free no-arbitrage price bounds for a European option.

    With continuous dividend yield ``q``::

        call: max(S e^{-qT} - K e^{-rT}, 0) <= C <= S e^{-qT}
        put:  max(K e^{-rT} - S e^{-qT}, 0) <= P <= K e^{-rT}

    Returns
    -------
    (lower, upper) : tuple of float or ndarray
        Bounds, broadcast over strikes/expiries/spot.
    """
    if option.exercise != "european":
        raise TypeError(
            "no_arb_bounds implements the European bounds; American bounds differ "
            "(e.g. an American put is bounded below by K - S)"
        )
    spot = np.asarray(market.spot, dtype=float)
    strike = np.asarray(option.strike, dtype=float)
    expiry = np.asarray(option.expiry, dtype=float)
    spot, strike, expiry = np.broadcast_arrays(spot, strike, expiry)
    fwd_leg = spot * np.exp(-market.div_yield * expiry)
    strike_leg = strike * np.exp(-market.rate * expiry)
    if option.is_call:
        lower = np.maximum(fwd_leg - strike_leg, 0.0)
        upper = fwd_leg
    else:
        lower = np.maximum(strike_leg - fwd_leg, 0.0)
        upper = strike_leg
    return _maybe_scalar(lower), _maybe_scalar(upper)


def parity_gap(
    call_price: ArrayLike,
    put_price: ArrayLike,
    option: EuropeanOption,
    market: Market,
) -> FloatOrArray:
    """Put-call parity residual ``C - P - (S e^{-qT} - K e^{-rT})``.

    Zero (to numerical precision) for consistent European prices; the sign
    of a violation tells you which side is rich/cheap.

    Notes
    -----
    The ``kind`` of ``option`` is irrelevant here -- only its strike and
    expiry are used.
    """
    spot = np.asarray(market.spot, dtype=float)
    strike = np.asarray(option.strike, dtype=float)
    expiry = np.asarray(option.expiry, dtype=float)
    call = np.asarray(call_price, dtype=float)
    put = np.asarray(put_price, dtype=float)
    forward_value = spot * np.exp(-market.div_yield * expiry) - strike * np.exp(
        -market.rate * expiry
    )
    gap = call - put - forward_value
    return _maybe_scalar(np.asarray(gap))
