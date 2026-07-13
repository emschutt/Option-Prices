"""Market state container.

Market state is everything the pricing model needs about the world *now*:
spot, risk-free rate, and dividend yield. It is deliberately separate from
instruments (contract terms) and models (dynamics assumptions).

Conventions
-----------
- ``rate`` and ``div_yield`` are continuously compounded, annualized.
- ``rate`` may be negative (e.g. EUR/JPY regimes); ``div_yield`` may also be
  negative to represent borrow costs or storage-style carries.
- ``spot`` may be a scalar or a NumPy array (e.g. for pricing over a spot
  grid); it must broadcast against instrument strikes/expiries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Market:
    """Market state for pricing.

    Parameters
    ----------
    spot : array_like
        Current underlying price(s). Must be strictly positive and finite.
    rate : float
        Continuously compounded annualized risk-free rate.
    div_yield : float, default 0.0
        Continuously compounded annualized dividend yield.

    Raises
    ------
    ValueError
        If spot is non-positive/non-finite, or rate/div_yield non-finite.
    """

    spot: ArrayLike
    rate: float
    div_yield: float = 0.0

    def __post_init__(self) -> None:
        spot = np.asarray(self.spot, dtype=float)
        if not np.all(np.isfinite(spot)) or np.any(spot <= 0.0):
            raise ValueError(f"spot must be finite and strictly positive, got {self.spot!r}")
        if not np.isfinite(self.rate):
            raise ValueError(f"rate must be finite, got {self.rate!r}")
        if not np.isfinite(self.div_yield):
            raise ValueError(f"div_yield must be finite, got {self.div_yield!r}")
