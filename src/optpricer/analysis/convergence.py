"""Convergence studies and method-agreement reports as tidy DataFrames.

Every function here only *orchestrates* library pricers and packages results
for plotting -- no pricing math lives in this module. DataFrames are tidy
(one observation per row) so notebook and dashboard consume them directly.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from optpricer.instruments import EuropeanOption, VanillaOption
from optpricer.market import Market
from optpricer.models.binomial import binomial_price
from optpricer.models.black_scholes import bs_greeks, bs_price
from optpricer.models.monte_carlo import (
    MCConfig,
    mc_greeks_fd,
    mc_greeks_pathwise,
    mc_price,
)

__all__ = [
    "fit_convergence_slopes",
    "greeks_agreement",
    "mc_convergence",
    "tree_convergence",
    "variance_reduction_report",
]


def tree_convergence(
    option: VanillaOption,
    market: Market,
    vol: float,
    steps_grid: list[int] | np.ndarray,
) -> pd.DataFrame:
    """Binomial price vs step count, with Richardson-smoothed companion series.

    For European options the error reference is the Black-Scholes price;
    for American options (no closed form) it is a Richardson-extrapolated
    tree at four times the largest step count in the grid.

    Returns
    -------
    DataFrame
        Columns: ``n_steps, price, richardson_price, reference, error,
        richardson_error``.
    """
    if isinstance(option, EuropeanOption):
        reference = float(bs_price(option, market, vol))
    else:
        reference = binomial_price(
            option, market, vol, 4 * int(max(steps_grid)), richardson=True
        )
    rows = []
    for n in steps_grid:
        plain = binomial_price(option, market, vol, int(n))
        smoothed = binomial_price(option, market, vol, int(n), richardson=True)
        rows.append(
            {
                "n_steps": int(n),
                "price": plain,
                "richardson_price": smoothed,
                "reference": reference,
                "error": plain - reference,
                "richardson_error": smoothed - reference,
            }
        )
    return pd.DataFrame(rows)


_VARIANT_FLAGS: dict[str, dict[str, bool]] = {
    "plain": {},
    "antithetic": {"antithetic": True},
    "control variate": {"control_variate": True},
    "both": {"antithetic": True, "control_variate": True},
}


def mc_convergence(
    option: EuropeanOption,
    market: Market,
    vol: float,
    n_paths_grid: list[int] | np.ndarray,
    variants: list[str] | None = None,
    *,
    seed: int = 0,
) -> pd.DataFrame:
    """Monte Carlo standard error and absolute error vs path count.

    Parameters
    ----------
    variants : list of str, optional
        Subset of ``{"plain", "antithetic", "control variate", "both"}``;
        defaults to all four.

    Returns
    -------
    DataFrame
        Tidy columns: ``method, n_paths, price, std_error, abs_error,
        seconds`` (abs_error is vs. Black-Scholes; European only).
    """
    names = variants if variants is not None else list(_VARIANT_FLAGS)
    unknown = set(names) - set(_VARIANT_FLAGS)
    if unknown:
        raise ValueError(f"unknown variants {sorted(unknown)}; choose from {list(_VARIANT_FLAGS)}")
    reference = float(bs_price(option, market, vol))
    rows = []
    for name in names:
        flags = _VARIANT_FLAGS[name]
        for n in n_paths_grid:
            config = MCConfig(n_paths=int(n), seed=seed, **flags)
            start = time.perf_counter()
            result = mc_price(option, market, vol, config)
            elapsed = time.perf_counter() - start
            rows.append(
                {
                    "method": name,
                    "n_paths": int(n),
                    "price": result.price,
                    "std_error": result.std_error,
                    "abs_error": abs(result.price - reference),
                    "seconds": elapsed,
                }
            )
    return pd.DataFrame(rows)


def fit_convergence_slopes(df: pd.DataFrame) -> pd.DataFrame:
    """Fit log-log slopes of std_error vs n_paths per method.

    Monte Carlo theory says slope = -1/2; deviations flag bugs or
    insufficient grids.

    Returns
    -------
    DataFrame
        Columns: ``method, slope, intercept``.
    """
    rows = []
    for method, group in df.groupby("method", sort=False):
        slope, intercept = np.polyfit(np.log(group["n_paths"]), np.log(group["std_error"]), 1)
        rows.append({"method": method, "slope": slope, "intercept": intercept})
    return pd.DataFrame(rows)


def variance_reduction_report(
    option: EuropeanOption,
    market: Market,
    vol: float,
    *,
    n_paths: int = 100_000,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare variance-reduction variants at a fixed path budget.

    Efficiency follows Glasserman: (variance x time) -- lower is better,
    because halving variance is worthless if it costs 3x the work.

    Returns
    -------
    DataFrame
        Columns: ``method, price, std_error, vr_factor, seconds,
        efficiency`` where ``vr_factor = (SE_plain / SE_method)^2`` and
        ``efficiency = variance * seconds`` normalized so plain = 1.
    """
    rows = []
    for name, flags in _VARIANT_FLAGS.items():
        config = MCConfig(n_paths=n_paths, seed=seed, **flags)
        start = time.perf_counter()
        result = mc_price(option, market, vol, config)
        elapsed = time.perf_counter() - start
        rows.append(
            {
                "method": name,
                "price": result.price,
                "std_error": result.std_error,
                "seconds": elapsed,
            }
        )
    df = pd.DataFrame(rows)
    se_plain = df.loc[df["method"] == "plain", "std_error"].iloc[0]
    time_plain = df.loc[df["method"] == "plain", "seconds"].iloc[0]
    df["vr_factor"] = (se_plain / df["std_error"]) ** 2
    raw_efficiency = df["std_error"] ** 2 * df["seconds"]
    df["efficiency"] = raw_efficiency / (se_plain**2 * time_plain)
    return df


def greeks_agreement(
    option: EuropeanOption,
    market: Market,
    vol: float,
    config: MCConfig,
) -> pd.DataFrame:
    """Three-way Greek comparison: analytic BS vs pathwise MC vs FD-CRN MC.

    The agreement flag tests ``|estimate - analytic| <= 3*SE + bias_allow``
    where ``bias_allow = 1e-3 * |analytic| + 1e-4`` covers the O(h^2)
    finite-difference bias, which dominates once common random numbers
    shrink the statistical error to near zero (rho is the classic case).

    Returns
    -------
    DataFrame
        Tidy columns: ``greek, method, value, std_error, analytic, z,
        agrees`` with one row per (greek, estimator).
    """
    analytic = bs_greeks(option, market, vol)
    pathwise = mc_greeks_pathwise(option, market, vol, config)
    fd = mc_greeks_fd(option, market, vol, config)

    estimates = {
        ("delta", "pathwise"): pathwise.delta,
        ("vega", "pathwise"): pathwise.vega,
        **{(name, "fd_crn"): est for name, est in fd.as_dict().items()},
    }
    rows = []
    for (greek, method), estimate in estimates.items():
        target = float(getattr(analytic, greek))
        gap = abs(estimate.value - target)
        allow = 3.0 * estimate.std_error + 1e-3 * abs(target) + 1e-4
        rows.append(
            {
                "greek": greek,
                "method": method,
                "value": estimate.value,
                "std_error": estimate.std_error,
                "analytic": target,
                "z": gap / estimate.std_error if estimate.std_error > 0 else np.inf,
                "agrees": gap <= allow,
            }
        )
    order = {"delta": 0, "gamma": 1, "vega": 2, "theta": 3, "rho": 4}
    frame = pd.DataFrame(rows)
    return frame.sort_values(
        ["greek", "method"], key=lambda s: s.map(order) if s.name == "greek" else s
    ).reset_index(drop=True)
