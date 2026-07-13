"""Property-based tests (hypothesis) over random parameter grids.

Parameter ranges follow the project spec: S, K in [1, 500], T in [1e-3, 5],
vol in [1e-3, 2], r in [-0.02, 0.15], plus dividend yield in [0, 0.08].
"""

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from optpricer import (
    AmericanOption,
    EuropeanOption,
    Market,
    binomial_price,
    bs_greeks,
    bs_price,
    bs_vega,
    implied_vol,
    no_arb_bounds,
    parity_gap,
)

finite = {"allow_nan": False, "allow_infinity": False}
spots = st.floats(1.0, 500.0, **finite)
strikes = st.floats(1.0, 500.0, **finite)
expiries = st.floats(1e-3, 5.0, **finite)
vols = st.floats(1e-3, 2.0, **finite)
rates = st.floats(-0.02, 0.15, **finite)
div_yields = st.floats(0.0, 0.08, **finite)

params = st.tuples(spots, strikes, expiries, vols, rates, div_yields)


@given(params)
def test_put_call_parity(p):
    s, k, t, vol, r, q = p
    market = Market(spot=s, rate=r, div_yield=q)
    call = bs_price(EuropeanOption(strike=k, expiry=t, kind="call"), market, vol)
    put = bs_price(EuropeanOption(strike=k, expiry=t, kind="put"), market, vol)
    option = EuropeanOption(strike=k, expiry=t, kind="call")
    assert abs(parity_gap(call, put, option, market)) < 1e-9


@given(params)
def test_price_within_no_arb_bounds(p):
    s, k, t, vol, r, q = p
    market = Market(spot=s, rate=r, div_yield=q)
    for kind in ("call", "put"):
        option = EuropeanOption(strike=k, expiry=t, kind=kind)
        lower, upper = no_arb_bounds(option, market)
        price = bs_price(option, market, vol)
        assert lower - 1e-9 <= price <= upper + 1e-9


@given(st.tuples(spots, expiries, vols, rates, div_yields))
def test_call_price_monotone_decreasing_and_convex_in_strike(p):
    s, t, vol, r, q = p
    market = Market(spot=s, rate=r, div_yield=q)
    strike_grid = np.linspace(1.0, 500.0, 100)
    option = EuropeanOption(strike=strike_grid, expiry=t, kind="call")
    prices = np.asarray(bs_price(option, market, vol))
    first_diff = np.diff(prices)
    assert np.all(first_diff <= 1e-9), "call price must be non-increasing in strike"
    second_diff = np.diff(prices, n=2)
    assert np.all(second_diff >= -1e-9), "call price must be convex in strike"


@given(params)
def test_greek_ranges(p):
    s, k, t, vol, r, q = p
    market = Market(spot=s, rate=r, div_yield=q)
    call = bs_greeks(EuropeanOption(strike=k, expiry=t, kind="call"), market, vol)
    put = bs_greeks(EuropeanOption(strike=k, expiry=t, kind="put"), market, vol)
    assert 0.0 <= call.delta <= 1.0
    assert -1.0 <= put.delta <= 0.0
    assert call.gamma >= 0.0
    assert call.vega >= 0.0
    # gamma and vega are call/put symmetric
    assert np.isclose(call.gamma, put.gamma, rtol=1e-12, atol=1e-15)
    assert np.isclose(call.vega, put.vega, rtol=1e-12, atol=1e-15)


@given(params)
def test_delta_relationship_to_discounted_unit(p):
    """Call minus put delta equals exp(-qT): the parity delta identity."""
    s, k, t, vol, r, q = p
    market = Market(spot=s, rate=r, div_yield=q)
    call = bs_greeks(EuropeanOption(strike=k, expiry=t, kind="call"), market, vol)
    put = bs_greeks(EuropeanOption(strike=k, expiry=t, kind="put"), market, vol)
    assert np.isclose(call.delta - put.delta, np.exp(-q * t), rtol=1e-13, atol=1e-13)


@settings(deadline=None)
@given(params, st.sampled_from(["call", "put"]))
def test_implied_vol_round_trip(p, kind):
    s, k, t, vol, r, q = p
    market = Market(spot=s, rate=r, div_yield=q)
    option = EuropeanOption(strike=k, expiry=t, kind=kind)
    price = bs_price(option, market, vol)
    lower, upper = no_arb_bounds(option, market)
    # Exclude prices numerically glued to a bound: no finite vol reproduces
    # them, and the solver (correctly) raises there instead.
    assume(price - lower > 1e-12 and upper - price > 1e-12)
    # Recovering vol to 1e-8 requires the inversion to be numerically
    # well-posed: the price is only resolved to ~eps*max(1, price) in double
    # precision, and that noise maps to vol error noise/vega.
    assume(bs_vega(option, market, vol) > 1e-5 * max(1.0, price))
    recovered = implied_vol(price, option, market)
    assert recovered == pytest.approx(vol, abs=1e-8)


# ---------------------------------------------------------------------------
# Numerical engines (cheap grids: 64-step trees)
# ---------------------------------------------------------------------------
tree_params = st.tuples(
    st.floats(10.0, 300.0, **finite),   # spot
    st.floats(10.0, 300.0, **finite),   # strike
    st.floats(0.05, 3.0, **finite),     # expiry
    st.floats(0.05, 1.0, **finite),     # vol
    st.floats(-0.02, 0.12, **finite),   # rate
    st.floats(0.0, 0.06, **finite),     # div yield
)


@settings(deadline=None, max_examples=25, derandomize=True)
@given(tree_params, st.sampled_from(["call", "put"]))
def test_american_worth_at_least_european(p, kind):
    s, k, t, vol, r, q = p
    market = Market(spot=s, rate=r, div_yield=q)
    american = binomial_price(AmericanOption(strike=k, expiry=t, kind=kind), market, vol, 64)
    european = binomial_price(EuropeanOption(strike=k, expiry=t, kind=kind), market, vol, 64)
    assert american >= european - 1e-10
    sign = 1.0 if kind == "call" else -1.0
    assert american >= max(sign * (s - k), 0.0) - 1e-10


@settings(deadline=None, max_examples=25, derandomize=True)
@given(tree_params, st.sampled_from(["call", "put"]))
def test_european_tree_price_within_no_arb_bounds(p, kind):
    s, k, t, vol, r, q = p
    market = Market(spot=s, rate=r, div_yield=q)
    option = EuropeanOption(strike=k, expiry=t, kind=kind)
    lower, upper = no_arb_bounds(option, market)
    price = binomial_price(option, market, vol, 64)
    assert lower - 1e-9 <= price <= upper + 1e-9
