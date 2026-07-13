"""Reference-value, vectorization, edge-case and unit-convention tests for the BSM core.

Reference prices are published textbook values, independently re-derived to
6 decimals before being hard-coded here:

- Hull, *Options, Futures and Other Derivatives* (9th ed.), Example 15.6
  and the ch. 19 Greeks example; Example 17.1 (index option, dividend yield).
- Haug, *The Complete Guide to Option Pricing Formulas* (2nd ed.): BSM call
  and generalized-BSM put with cost-of-carry b = 0.05 (q = r - b = 0.05).
- McDonald, *Derivatives Markets*, Example 12.1.
"""

import numpy as np
import pytest

from optpricer import (
    EuropeanOption,
    Greeks,
    Market,
    bs_greeks,
    bs_price,
    bs_vega,
    no_arb_bounds,
    parity_gap,
    theta_per_day,
)

# ---------------------------------------------------------------------------
# Published reference prices: (S, K, T, r, q, vol, kind, expected, tol)
# ---------------------------------------------------------------------------
REFERENCE_CASES = [
    pytest.param(42, 40, 0.5, 0.10, 0.0, 0.20, "call", 4.759, 5e-4, id="hull-15.6-call"),
    pytest.param(42, 40, 0.5, 0.10, 0.0, 0.20, "put", 0.808, 1e-3, id="hull-15.6-put"),
    pytest.param(930, 900, 2 / 12, 0.08, 0.03, 0.20, "call", 51.83, 5e-3, id="hull-17.1-index"),
    pytest.param(60, 65, 0.25, 0.08, 0.0, 0.30, "call", 2.1334, 5e-5, id="haug-bsm-call"),
    pytest.param(100, 95, 0.5, 0.10, 0.05, 0.20, "put", 2.4648, 5e-5, id="haug-gbsm-put"),
    pytest.param(41, 40, 0.25, 0.08, 0.0, 0.30, "call", 3.399, 5e-4, id="mcdonald-12.1-call"),
    pytest.param(41, 40, 0.25, 0.08, 0.0, 0.30, "put", 1.607, 5e-4, id="mcdonald-12.1-put"),
]


@pytest.mark.parametrize(
    ("s", "k", "t", "r", "q", "vol", "kind", "expected", "tol"), REFERENCE_CASES
)
def test_reference_prices(s, k, t, r, q, vol, kind, expected, tol):
    option = EuropeanOption(strike=k, expiry=t, kind=kind)
    market = Market(spot=s, rate=r, div_yield=q)
    assert bs_price(option, market, vol) == pytest.approx(expected, abs=tol)


def test_hull_ch19_greeks_reference():
    """Hull ch. 19 running example: S=49, K=50, r=5%, vol=20%, T=0.3846."""
    option = EuropeanOption(strike=50.0, expiry=0.3846, kind="call")
    market = Market(spot=49.0, rate=0.05)
    greeks = bs_greeks(option, market, 0.20)
    assert greeks.delta == pytest.approx(0.522, abs=5e-4)
    assert greeks.gamma == pytest.approx(0.066, abs=5e-4)
    assert greeks.vega == pytest.approx(12.1, abs=5e-2)
    assert greeks.theta == pytest.approx(-4.31, abs=1e-2)
    assert greeks.rho == pytest.approx(8.91, abs=5e-3)
    # per-day theta convention helper (Hull quotes -0.0118 per calendar day)
    assert theta_per_day(greeks.theta) == pytest.approx(-0.0118, abs=5e-5)


# ---------------------------------------------------------------------------
# Scalar/vector behaviour
# ---------------------------------------------------------------------------
def test_scalar_in_scalar_out():
    option = EuropeanOption(strike=100.0, expiry=1.0, kind="call")
    market = Market(spot=100.0, rate=0.02)
    price = bs_price(option, market, 0.2)
    assert isinstance(price, float)
    greeks = bs_greeks(option, market, 0.2)
    assert all(isinstance(v, float) for v in greeks.as_dict().values())


def test_vectorized_strikes_match_scalar_loop():
    strikes = np.linspace(50, 150, 21)
    option = EuropeanOption(strike=strikes, expiry=0.75, kind="put")
    market = Market(spot=100.0, rate=0.03, div_yield=0.01)
    vector_prices = bs_price(option, market, 0.25)
    assert isinstance(vector_prices, np.ndarray)
    assert vector_prices.shape == strikes.shape
    for i, k in enumerate(strikes):
        scalar = bs_price(EuropeanOption(strike=k, expiry=0.75, kind="put"), market, 0.25)
        assert vector_prices[i] == pytest.approx(scalar, rel=1e-14)


def test_broadcasting_strike_grid_against_expiry_grid():
    strikes = np.linspace(80, 120, 5).reshape(-1, 1)
    expiries = np.array([0.1, 0.5, 1.0, 2.0]).reshape(1, -1)
    option = EuropeanOption(strike=strikes, expiry=expiries, kind="call")
    market = Market(spot=100.0, rate=0.02)
    prices = bs_price(option, market, 0.2)
    assert prices.shape == (5, 4)
    greeks = bs_greeks(option, market, 0.2)
    assert greeks.vega.shape == (5, 4)


def test_vol_array_broadcasts():
    option = EuropeanOption(strike=100.0, expiry=1.0, kind="call")
    market = Market(spot=100.0, rate=0.0)
    vols = np.array([0.1, 0.2, 0.3])
    prices = bs_price(option, market, vols)
    assert prices.shape == (3,)
    assert np.all(np.diff(prices) > 0)  # price increasing in vol


# ---------------------------------------------------------------------------
# Edge cases: fail loudly or hit documented limits, never silent NaN
# ---------------------------------------------------------------------------
def test_zero_expiry_returns_intrinsic():
    market = Market(spot=105.0, rate=0.05, div_yield=0.02)
    call = EuropeanOption(strike=100.0, expiry=0.0, kind="call")
    put = EuropeanOption(strike=100.0, expiry=0.0, kind="put")
    assert bs_price(call, market, 0.2) == pytest.approx(5.0, abs=1e-12)
    assert bs_price(put, market, 0.2) == pytest.approx(0.0, abs=1e-12)


def test_tiny_expiry_approx_intrinsic():
    market = Market(spot=105.0, rate=0.05)
    call = EuropeanOption(strike=100.0, expiry=1e-8, kind="call")
    assert bs_price(call, market, 0.2) == pytest.approx(5.0, abs=1e-5)


def test_zero_vol_returns_discounted_forward_payoff():
    market = Market(spot=100.0, rate=0.05, div_yield=0.01)
    call = EuropeanOption(strike=95.0, expiry=2.0, kind="call")
    expected = 100.0 * np.exp(-0.02) - 95.0 * np.exp(-0.10)
    assert bs_price(call, market, 0.0) == pytest.approx(expected, rel=1e-14)
    # OTM-forward call is worthless at zero vol
    otm = EuropeanOption(strike=150.0, expiry=2.0, kind="call")
    assert bs_price(otm, market, 0.0) == 0.0


def test_tiny_vol_no_nan_or_inf():
    market = Market(spot=100.0, rate=0.05)
    strikes = np.array([50.0, 100.0, 150.0])
    option = EuropeanOption(strike=strikes, expiry=1.0, kind="call")
    price = bs_price(option, market, 1e-8)
    greeks = bs_greeks(option, market, 1e-8)
    for values in [price, *greeks.as_dict().values()]:
        assert np.all(np.isfinite(values))


def test_deep_itm_otm_no_overflow():
    market = Market(spot=500.0, rate=0.05)
    deep_itm = EuropeanOption(strike=1.0, expiry=0.01, kind="call")
    deep_otm = EuropeanOption(strike=1.0, expiry=0.01, kind="put")
    assert bs_price(deep_itm, market, 0.01) == pytest.approx(
        500.0 - np.exp(-0.05 * 0.01), abs=1e-8
    )
    assert bs_price(deep_otm, market, 0.01) == 0.0
    greeks = bs_greeks(deep_itm, market, 0.01)
    assert greeks.delta == pytest.approx(1.0, abs=1e-12)
    assert np.isfinite(greeks.theta)


def test_degenerate_greeks_are_limits():
    market = Market(spot=110.0, rate=0.05, div_yield=0.02)
    expired_itm = EuropeanOption(strike=100.0, expiry=0.0, kind="call")
    greeks = bs_greeks(expired_itm, market, 0.2)
    assert greeks.delta == pytest.approx(1.0)
    assert greeks.gamma == 0.0
    assert greeks.vega == 0.0
    assert greeks.rho == 0.0
    expired_otm_put = EuropeanOption(strike=100.0, expiry=0.0, kind="put")
    assert bs_greeks(expired_otm_put, market, 0.2).delta == 0.0


def test_zero_vol_itm_theta_matches_deterministic_slope():
    r, q, s, k, t = 0.05, 0.01, 100.0, 80.0, 1.5
    market = Market(spot=s, rate=r, div_yield=q)
    option = EuropeanOption(strike=k, expiry=t, kind="call")
    greeks = bs_greeks(option, market, 0.0)
    expected_theta = q * s * np.exp(-q * t) - r * k * np.exp(-r * t)
    assert greeks.theta == pytest.approx(expected_theta, rel=1e-12)


# ---------------------------------------------------------------------------
# Loud input validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_vol", [-0.1, np.nan, np.inf])
def test_invalid_vol_raises(bad_vol):
    option = EuropeanOption(strike=100.0, expiry=1.0, kind="call")
    market = Market(spot=100.0, rate=0.02)
    with pytest.raises(ValueError, match="vol"):
        bs_price(option, market, bad_vol)


@pytest.mark.parametrize("bad_strike", [0.0, -5.0, np.nan])
def test_invalid_strike_raises(bad_strike):
    with pytest.raises(ValueError, match="strike"):
        EuropeanOption(strike=bad_strike, expiry=1.0, kind="call")


def test_negative_expiry_and_bad_kind_raise():
    with pytest.raises(ValueError, match="expiry"):
        EuropeanOption(strike=100.0, expiry=-0.1, kind="call")
    with pytest.raises(ValueError, match="kind"):
        EuropeanOption(strike=100.0, expiry=1.0, kind="straddle")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_spot", [0.0, -1.0, np.inf])
def test_invalid_spot_raises(bad_spot):
    with pytest.raises(ValueError, match="spot"):
        Market(spot=bad_spot, rate=0.02)


def test_nonfinite_rate_and_div_yield_raise():
    with pytest.raises(ValueError, match="rate"):
        Market(spot=100.0, rate=np.nan)
    with pytest.raises(ValueError, match="div_yield"):
        Market(spot=100.0, rate=0.02, div_yield=np.inf)


# ---------------------------------------------------------------------------
# Validation helpers and conventions
# ---------------------------------------------------------------------------
def test_parity_gap_zero_for_model_prices():
    option = EuropeanOption(strike=95.0, expiry=1.25, kind="call")
    market = Market(spot=100.0, rate=0.04, div_yield=0.015)
    call = bs_price(option, market, 0.3)
    put = bs_price(EuropeanOption(strike=95.0, expiry=1.25, kind="put"), market, 0.3)
    assert parity_gap(call, put, option, market) == pytest.approx(0.0, abs=1e-12)


def test_no_arb_bounds_contain_model_price():
    market = Market(spot=100.0, rate=0.03, div_yield=0.02)
    for kind in ("call", "put"):
        option = EuropeanOption(strike=110.0, expiry=0.5, kind=kind)
        lower, upper = no_arb_bounds(option, market)
        price = bs_price(option, market, 0.35)
        assert lower <= price <= upper
        assert lower >= 0.0


def test_no_arb_bounds_vectorized():
    strikes = np.array([80.0, 100.0, 120.0])
    option = EuropeanOption(strike=strikes, expiry=1.0, kind="put")
    market = Market(spot=100.0, rate=0.02)
    lower, upper = no_arb_bounds(option, market)
    assert lower.shape == upper.shape == (3,)
    assert np.all(upper >= lower)


def test_vega_matches_greeks_and_is_put_call_symmetric():
    market = Market(spot=100.0, rate=0.03, div_yield=0.01)
    call = EuropeanOption(strike=105.0, expiry=0.8, kind="call")
    put = EuropeanOption(strike=105.0, expiry=0.8, kind="put")
    assert bs_vega(call, market, 0.22) == pytest.approx(
        bs_greeks(call, market, 0.22).vega, rel=1e-14
    )
    assert bs_vega(call, market, 0.22) == pytest.approx(bs_vega(put, market, 0.22), rel=1e-14)


def test_greeks_as_dict_roundtrip():
    market = Market(spot=100.0, rate=0.02)
    option = EuropeanOption(strike=100.0, expiry=1.0, kind="call")
    greeks = bs_greeks(option, market, 0.2)
    assert isinstance(greeks, Greeks)
    assert set(greeks.as_dict()) == {"delta", "gamma", "vega", "theta", "rho"}


def test_theta_per_day_convention():
    assert theta_per_day(-365.0) == pytest.approx(-1.0)
    result = theta_per_day(np.array([-365.0, 365.0]))
    np.testing.assert_allclose(result, [-1.0, 1.0])
