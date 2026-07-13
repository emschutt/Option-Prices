"""Pricing models.

Each model consumes an instrument (contract terms) plus a market (state) and
returns prices/Greeks. Phase 1 ships Black-Scholes-Merton; later phases add
lattice/Monte Carlo engines and stochastic-vol models behind the same API.
"""

from optpricer.models.black_scholes import Greeks, bs_greeks, bs_price, bs_vega, theta_per_day

__all__ = ["Greeks", "bs_greeks", "bs_price", "bs_vega", "theta_per_day"]
