"""Option instrument definitions.

Instruments are immutable descriptions of contract terms. They carry no market
state (spot, rates, dividend yield) and no model assumptions -- those live in
:mod:`optpricer.market` and :mod:`optpricer.models` respectively, so the same
instrument can be priced under any model.

Conventions
-----------
- ``expiry`` is a year fraction until expiration (ACT/365 convention).
- ``strike`` and ``expiry`` may be scalars or NumPy arrays. Arrays must
  broadcast against each other (and against market/vol inputs), so a whole
  option chain can be represented by a single instrument.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

OptionKind = Literal["call", "put"]

_VALID_KINDS = ("call", "put")


@dataclass(frozen=True)
class EuropeanOption:
    """A European vanilla option.

    Parameters
    ----------
    strike : array_like
        Strike price(s). Must be strictly positive and finite.
    expiry : array_like
        Time to expiration in year fractions (ACT/365). Must be
        non-negative and finite; ``expiry == 0`` means the option is
        expiring now and prices at intrinsic value.
    kind : {"call", "put"}
        Option type.

    Raises
    ------
    ValueError
        If ``kind`` is not ``"call"``/``"put"``, or if strikes/expiries
        violate their bounds.
    """

    strike: ArrayLike
    expiry: ArrayLike
    kind: OptionKind

    def __post_init__(self) -> None:
        if self.kind not in _VALID_KINDS:
            raise ValueError(f"kind must be 'call' or 'put', got {self.kind!r}")
        strike = np.asarray(self.strike, dtype=float)
        expiry = np.asarray(self.expiry, dtype=float)
        if not np.all(np.isfinite(strike)) or np.any(strike <= 0.0):
            raise ValueError(f"strike must be finite and strictly positive, got {self.strike!r}")
        if not np.all(np.isfinite(expiry)) or np.any(expiry < 0.0):
            raise ValueError(f"expiry must be finite and non-negative, got {self.expiry!r}")

    @property
    def is_call(self) -> bool:
        """True if the option is a call."""
        return self.kind == "call"
