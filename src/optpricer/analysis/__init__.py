"""Research analysis utilities: convergence studies and method comparisons.

These functions return tidy pandas DataFrames so the same outputs feed the
notebooks and the dashboard without either re-implementing any math.
"""

from optpricer.analysis.convergence import (
    fit_convergence_slopes,
    greeks_agreement,
    mc_convergence,
    tree_convergence,
    variance_reduction_report,
)

__all__ = [
    "fit_convergence_slopes",
    "greeks_agreement",
    "mc_convergence",
    "tree_convergence",
    "variance_reduction_report",
]
