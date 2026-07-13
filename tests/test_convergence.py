"""Tests for the analysis/convergence study functions."""

import numpy as np
import pytest

from optpricer import AmericanOption, EuropeanOption, Market, MCConfig, bs_price
from optpricer.analysis import (
    fit_convergence_slopes,
    greeks_agreement,
    mc_convergence,
    tree_convergence,
    variance_reduction_report,
)

CALL = EuropeanOption(strike=100.0, expiry=1.0, kind="call")
MKT = Market(spot=100.0, rate=0.03, div_yield=0.01)


def test_tree_convergence_european_errors_shrink():
    df = tree_convergence(CALL, MKT, 0.2, [10, 50, 250, 1000])
    assert list(df.columns) == [
        "n_steps", "price", "richardson_price", "reference", "error", "richardson_error",
    ]
    assert df["reference"].iloc[0] == pytest.approx(float(bs_price(CALL, MKT, 0.2)))
    assert abs(df["error"].iloc[-1]) < abs(df["error"].iloc[0])
    assert abs(df["error"].iloc[-1]) < 2e-3
    # Richardson beats plain at every grid point here
    assert (df["richardson_error"].abs() <= df["error"].abs() + 1e-12).all()


def test_tree_convergence_american_uses_fine_tree_reference():
    put = AmericanOption(strike=100.0, expiry=1.0, kind="put")
    df = tree_convergence(put, MKT, 0.2, [25, 100, 400])
    assert np.isfinite(df["reference"]).all()
    assert abs(df["error"].iloc[-1]) < abs(df["error"].iloc[0])


def test_mc_convergence_slope_is_minus_half():
    grid = [1000, 4000, 16000, 64000]
    df = mc_convergence(CALL, MKT, 0.2, grid, variants=["plain", "antithetic"], seed=5)
    assert set(df["method"]) == {"plain", "antithetic"}
    assert len(df) == 8
    slopes = fit_convergence_slopes(df)
    for slope in slopes["slope"]:
        assert slope == pytest.approx(-0.5, abs=0.1)


def test_mc_convergence_rejects_unknown_variant():
    with pytest.raises(ValueError, match="unknown variants"):
        mc_convergence(CALL, MKT, 0.2, [1000], variants=["quasi"])


def test_variance_reduction_report_structure():
    df = variance_reduction_report(CALL, MKT, 0.2, n_paths=20_000, seed=3)
    assert list(df["method"]) == ["plain", "antithetic", "control variate", "both"]
    plain = df[df["method"] == "plain"].iloc[0]
    assert plain["vr_factor"] == pytest.approx(1.0)
    assert plain["efficiency"] == pytest.approx(1.0)
    cv = df[df["method"] == "control variate"].iloc[0]
    assert cv["vr_factor"] > 1.5
    assert (df["std_error"] > 0).all() and (df["seconds"] > 0).all()


def test_greeks_agreement_all_agree_on_default_config():
    df = greeks_agreement(CALL, MKT, 0.2, MCConfig(n_paths=100_000, seed=7, antithetic=True))
    assert set(df["method"]) == {"pathwise", "fd_crn"}
    assert len(df) == 7  # 2 pathwise + 5 FD
    assert df["agrees"].all(), df[~df["agrees"]]
    assert (df["std_error"] >= 0).all()
