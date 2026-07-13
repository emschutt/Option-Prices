"""optpricer: analytic options pricing with a research-grade API.

Phase 1 ships the Black-Scholes-Merton analytic core: vectorized pricing,
analytic Greeks, no-arbitrage validation helpers, and a robust
implied-volatility solver (Newton with Brent fallback).

Quickstart
----------
>>> from optpricer import EuropeanOption, Market, bs_price
>>> option = EuropeanOption(strike=40.0, expiry=0.5, kind="call")
>>> market = Market(spot=42.0, rate=0.10)
>>> round(float(bs_price(option, market, vol=0.20)), 3)
4.759
"""

from optpricer.implied_vol import IVResult, implied_vol, implied_vol_vectorized
from optpricer.instruments import EuropeanOption
from optpricer.market import Market
from optpricer.models.black_scholes import Greeks, bs_greeks, bs_price, bs_vega, theta_per_day
from optpricer.validation import ArbitrageViolationError, no_arb_bounds, parity_gap

__version__ = "0.1.0"

__all__ = [
    "ArbitrageViolationError",
    "EuropeanOption",
    "Greeks",
    "IVResult",
    "Market",
    "__version__",
    "bs_greeks",
    "bs_price",
    "bs_vega",
    "implied_vol",
    "implied_vol_vectorized",
    "no_arb_bounds",
    "parity_gap",
    "theta_per_day",
]
