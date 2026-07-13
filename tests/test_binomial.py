"""CRR binomial tree tests: published anchors, convergence, boundary, Greeks.

Reference values:
- Hull, *Options, Futures and Other Derivatives* (9th ed.), ch. 21 running
  example: American put S=50, K=50, r=10%, vol=40%, T=5/12. The 5-step tree
  value is published as 4.49 and the converged value as "about 4.29".
- Tangman, Gopaul & Bhuruth (2008) continuous-exercise American put series
  (as tabulated with Leisen-Reimer 'exact' values in Luo & Shevchenko,
  arXiv:1408.6938 Table 2): K=100, T=3, vol=40%, r=7%, q=3%.
"""

import numpy as np
import pytest

from optpricer import (
    AmericanOption,
    EuropeanOption,
    Market,
    binomial_greeks,
    binomial_price,
    bs_greeks,
    bs_price,
    exercise_boundary,
    no_arb_bounds,
)

HULL_PUT = AmericanOption(strike=50.0, expiry=5.0 / 12.0, kind="put")
HULL_MKT = Market(spot=50.0, rate=0.10)


# ---------------------------------------------------------------------------
# Published references
# ---------------------------------------------------------------------------
def test_hull_five_step_tree():
    """The 5-step tree must reproduce Hull's textbook lattice to 2 dp."""
    assert binomial_price(HULL_PUT, HULL_MKT, 0.40, 5) == pytest.approx(4.49, abs=5e-3)


def test_hull_converged_value():
    price = binomial_price(HULL_PUT, HULL_MKT, 0.40, 2000, richardson=True)
    assert price == pytest.approx(4.29, abs=1e-2)


TANGMAN_CASES = [(80, 28.9044), (90, 24.4482), (100, 20.7932), (110, 17.7713), (120, 15.2560)]


@pytest.mark.parametrize(("spot", "expected"), TANGMAN_CASES)
def test_tangman_leisen_reimer_references(spot, expected):
    put = AmericanOption(strike=100.0, expiry=3.0, kind="put")
    market = Market(spot=float(spot), rate=0.07, div_yield=0.03)
    price = binomial_price(put, market, 0.40, 2000, richardson=True)
    assert price == pytest.approx(expected, abs=2e-3)


# ---------------------------------------------------------------------------
# Convergence to Black-Scholes (European)
# ---------------------------------------------------------------------------
EURO_CALL = EuropeanOption(strike=100.0, expiry=1.0, kind="call")
EURO_MKT = Market(spot=100.0, rate=0.03, div_yield=0.01)


def test_european_tree_converges_to_bs():
    bs = float(bs_price(EURO_CALL, EURO_MKT, 0.2))
    assert abs(binomial_price(EURO_CALL, EURO_MKT, 0.2, 2000) - bs) < 1e-3


def test_richardson_kills_oscillation():
    bs = float(bs_price(EURO_CALL, EURO_MKT, 0.2))
    plain = abs(binomial_price(EURO_CALL, EURO_MKT, 0.2, 500) - bs)
    smoothed = abs(binomial_price(EURO_CALL, EURO_MKT, 0.2, 500, richardson=True) - bs)
    assert smoothed < 1e-4
    assert smoothed < plain / 5.0


def test_european_put_tree_matches_bs():
    put = EuropeanOption(strike=110.0, expiry=0.75, kind="put")
    market = Market(spot=100.0, rate=0.02, div_yield=0.04)
    bs = float(bs_price(put, market, 0.3))
    assert binomial_price(put, market, 0.3, 1000, richardson=True) == pytest.approx(bs, abs=2e-3)


# ---------------------------------------------------------------------------
# American exercise structure
# ---------------------------------------------------------------------------
def test_american_call_no_dividends_equals_european():
    """Merton's classic result: never exercise a call on a non-dividend stock."""
    market = Market(spot=100.0, rate=0.05)
    american = binomial_price(AmericanOption(100.0, 1.0, "call"), market, 0.25, 1000)
    european = binomial_price(EuropeanOption(100.0, 1.0, "call"), market, 0.25, 1000)
    assert american == pytest.approx(european, abs=1e-12)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize(
    ("spot", "rate", "q", "vol", "expiry"),
    [(100.0, 0.05, 0.0, 0.2, 1.0), (90.0, 0.08, 0.04, 0.35, 2.0), (110.0, -0.01, 0.02, 0.15, 0.5)],
)
def test_american_worth_at_least_european_and_intrinsic(kind, spot, rate, q, vol, expiry):
    market = Market(spot=spot, rate=rate, div_yield=q)
    american = binomial_price(AmericanOption(100.0, expiry, kind), market, vol, 500)
    european = binomial_price(EuropeanOption(100.0, expiry, kind), market, vol, 500)
    sign = 1.0 if kind == "call" else -1.0
    intrinsic = max(sign * (spot - 100.0), 0.0)
    assert american >= european - 1e-12
    assert american >= intrinsic - 1e-12


def test_early_exercise_premium_positive_for_itm_put():
    market = Market(spot=40.0, rate=0.06)
    american = binomial_price(AmericanOption(50.0, 1.0, "put"), market, 0.2, 1000)
    european = binomial_price(EuropeanOption(50.0, 1.0, "put"), market, 0.2, 1000)
    assert american - european > 0.1  # deep ITM put carries a real premium


# ---------------------------------------------------------------------------
# Exercise boundary
# ---------------------------------------------------------------------------
def test_put_boundary_rises_toward_strike():
    times, boundary = exercise_boundary(HULL_PUT, HULL_MKT, 0.40, 1000)
    assert times.shape == boundary.shape == (1001,)
    defined = ~np.isnan(boundary)
    assert defined.sum() > 100
    values = boundary[defined]
    assert np.all(values <= 50.0 + 1e-9)  # a put is never exercised above K
    # near expiry the boundary approaches the strike
    assert values[-1] > 48.0
    # monotone up to one node-spacing of lattice noise
    assert np.all(np.diff(values) > -0.02 * 50.0)
    # early boundary is materially below the late boundary
    assert values[0] < values[-1] - 5.0


def test_boundary_empty_for_american_call_without_dividends():
    call = AmericanOption(strike=100.0, expiry=1.0, kind="call")
    _, boundary = exercise_boundary(call, Market(spot=100.0, rate=0.05), 0.2, 200)
    assert np.isnan(boundary[:-1]).all()  # interior: never optimal to exercise


def test_boundary_exists_for_dividend_paying_call():
    call = AmericanOption(strike=100.0, expiry=2.0, kind="call")
    _, boundary = exercise_boundary(call, Market(spot=100.0, rate=0.03, div_yield=0.07), 0.2, 500)
    defined = boundary[~np.isnan(boundary)]
    assert defined.size > 10
    assert np.all(defined >= 100.0)  # calls are exercised above the strike


def test_boundary_requires_american():
    with pytest.raises(TypeError, match="American"):
        exercise_boundary(EURO_CALL, EURO_MKT, 0.2, 100)


# ---------------------------------------------------------------------------
# Tree Greeks vs analytic (European)
# ---------------------------------------------------------------------------
def test_tree_greeks_match_analytic_european():
    tree = binomial_greeks(EURO_CALL, EURO_MKT, 0.2, 1000)
    analytic = bs_greeks(EURO_CALL, EURO_MKT, 0.2)
    assert tree.delta == pytest.approx(analytic.delta, abs=1e-3)
    assert tree.gamma == pytest.approx(analytic.gamma, abs=1e-3)
    assert tree.vega == pytest.approx(analytic.vega, abs=5e-2)
    assert tree.theta == pytest.approx(analytic.theta, abs=2e-2)
    assert tree.rho == pytest.approx(analytic.rho, abs=1e-2)


def test_american_put_greeks_sane():
    greeks = binomial_greeks(HULL_PUT, HULL_MKT, 0.40, 500)
    assert -1.0 <= greeks.delta <= 0.0
    assert greeks.gamma >= 0.0
    assert greeks.vega >= 0.0
    assert greeks.rho <= 0.0


def test_greeks_require_two_steps():
    with pytest.raises(ValueError, match="n_steps"):
        binomial_greeks(EURO_CALL, EURO_MKT, 0.2, 1)


# ---------------------------------------------------------------------------
# Loud validation
# ---------------------------------------------------------------------------
def test_array_terms_rejected():
    chain = EuropeanOption(strike=np.array([90.0, 100.0]), expiry=1.0, kind="call")
    with pytest.raises(ValueError, match="scalar"):
        binomial_price(chain, EURO_MKT, 0.2, 100)


@pytest.mark.parametrize("bad_vol", [0.0, -0.2, np.nan])
def test_nonpositive_vol_rejected(bad_vol):
    with pytest.raises(ValueError, match="vol"):
        binomial_price(EURO_CALL, EURO_MKT, bad_vol, 100)


def test_zero_expiry_and_bad_steps_rejected():
    expired = EuropeanOption(strike=100.0, expiry=0.0, kind="call")
    with pytest.raises(ValueError, match="expiry"):
        binomial_price(expired, EURO_MKT, 0.2, 100)
    with pytest.raises(ValueError, match="n_steps"):
        binomial_price(EURO_CALL, EURO_MKT, 0.2, 0)


def test_degenerate_probability_rejected():
    """Extreme drift vs. tiny vol pushes p outside (0,1): refuse loudly."""
    market = Market(spot=100.0, rate=1.5)
    with pytest.raises(ValueError, match="probability"):
        binomial_price(EuropeanOption(100.0, 1.0, "call"), market, 0.01, 2)


# ---------------------------------------------------------------------------
# European-only guards elsewhere in the library
# ---------------------------------------------------------------------------
def test_black_scholes_rejects_american():
    with pytest.raises(TypeError, match="European"):
        bs_price(AmericanOption(100.0, 1.0, "put"), EURO_MKT, 0.2)
    with pytest.raises(TypeError, match="European"):
        bs_greeks(AmericanOption(100.0, 1.0, "put"), EURO_MKT, 0.2)


def test_no_arb_bounds_rejects_american():
    with pytest.raises(TypeError, match="American"):
        no_arb_bounds(AmericanOption(100.0, 1.0, "put"), EURO_MKT)


def test_instrument_classes_are_distinct_but_share_terms():
    eu = EuropeanOption(strike=100.0, expiry=1.0, kind="put")
    am = AmericanOption(strike=100.0, expiry=1.0, kind="put")
    assert eu.exercise == "european" and am.exercise == "american"
    assert eu != am  # different contracts
    assert eu.is_call is False and am.is_call is False
