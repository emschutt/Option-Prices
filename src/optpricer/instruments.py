"""Option instrument definitions.

Instruments are immutable descriptions of contract terms. They carry no market
state (spot, rates, dividend yield) and no model assumptions -- those live in
:mod:`optpricer.market` and :mod:`optpricer.models` respectively, so the same
instrument can be priced under any model.

Exercise style is part of the *instrument*, not the model: a European and an
American option are different contracts. :class:`EuropeanOption` and
:class:`AmericanOption` share terms and validation through
:class:`VanillaOption`; models declare which styles they support and fail
loudly otherwise (e.g. Black-Scholes is European-only, the binomial tree
handles both).

Conventions
-----------
- ``expiry`` is a year fraction until expiration (ACT/365 convention).
- ``strike`` and ``expiry`` may be scalars or NumPy arrays. Arrays must
  broadcast against each other (and against market/vol inputs), so a whole
  option chain can be represented by a single instrument. (Lattice methods
  require scalar terms; see :mod:`optpricer.models.binomial`.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np
from numpy.typing import ArrayLike

OptionKind = Literal["call", "put"]
ExerciseStyle = Literal["european", "american"]

_VALID_KINDS = ("call", "put")


@dataclass(frozen=True)
class VanillaOption:
    """Shared terms and validation for vanilla options.

    Use the concrete subclasses :class:`EuropeanOption` and
    :class:`AmericanOption`; this base exists so pricing engines can accept
    either via one type annotation.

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

    #: Exercise style, fixed per subclass.
    exercise: ClassVar[ExerciseStyle]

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


class EuropeanOption(VanillaOption):
    """A European vanilla option: exercisable only at expiry."""

    exercise: ClassVar[ExerciseStyle] = "european"


class AmericanOption(VanillaOption):
    """An American vanilla option: exercisable at any time up to expiry."""

    exercise: ClassVar[ExerciseStyle] = "american"
