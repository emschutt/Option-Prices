"""Pricing models.

Each model consumes an instrument (contract terms) plus a market (state) and
returns prices/Greeks. Phase 1 shipped Black-Scholes-Merton (European
analytic); Phase 2 adds the CRR binomial lattice (American exercise) and a
Monte Carlo engine with variance reduction, all behind the same API.
"""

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

__all__ = [
    "FDGreeks",
    "Greeks",
    "MCConfig",
    "MCEstimate",
    "MCResult",
    "PathwiseGreeks",
    "binomial_greeks",
    "binomial_price",
    "bs_greeks",
    "bs_price",
    "bs_vega",
    "exercise_boundary",
    "mc_greeks_fd",
    "mc_greeks_pathwise",
    "mc_price",
    "simulate_paths",
    "theta_per_day",
]
