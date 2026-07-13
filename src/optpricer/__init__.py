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
from optpricer.instruments import AmericanOption, EuropeanOption, VanillaOption
from optpricer.market import Market
from optpricer.models.binomial import binomial_greeks, binomial_price, exercise_boundary
from optpricer.models.black_scholes import Greeks, bs_greeks, bs_price, bs_vega, theta_per_day
from optpricer.models.monte_carlo import (
    FDGreeks,
    MCConfig,
    MCEstimate,
    MCResult,
    PathwiseGreeks,
    mc_greeks_fd,
    mc_greeks_pathwise,
    mc_price,
    simulate_paths,
)
from optpricer.validation import ArbitrageViolationError, no_arb_bounds, parity_gap

__version__ = "0.2.0"

__all__ = [
    "AmericanOption",
    "ArbitrageViolationError",
    "EuropeanOption",
    "FDGreeks",
    "Greeks",
    "IVResult",
    "MCConfig",
    "MCEstimate",
    "MCResult",
    "Market",
    "PathwiseGreeks",
    "VanillaOption",
    "__version__",
    "binomial_greeks",
    "binomial_price",
    "bs_greeks",
    "bs_price",
    "bs_vega",
    "exercise_boundary",
    "implied_vol",
    "implied_vol_vectorized",
    "mc_greeks_fd",
    "mc_greeks_pathwise",
    "mc_price",
    "no_arb_bounds",
    "parity_gap",
    "simulate_paths",
    "theta_per_day",
]
