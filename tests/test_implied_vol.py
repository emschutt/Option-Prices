"""Round-trip, fallback, bounds-violation and diagnostics tests for the IV solver."""

import numpy as np
import pytest

from optpricer import (
    ArbitrageViolationError,
    EuropeanOption,
    IVResult,
    Market,
    bs_price,
    implied_vol,
    implied_vol_vectorized,
    no_arb_bounds,
)

# (S, K, T, r, q, true_vol, kind) covering ATM, ITM, OTM, short/long expiry,
# negative rates and dividend yield.
ROUND_TRIP_CASES = [
    pytest.param(100, 100, 1.0, 0.02, 0.00, 0.20, "call", id="atm-call"),
    pytest.param(100, 100, 1.0, 0.02, 0.00, 0.20, "put", id="atm-put"),
    pytest.param(100, 80, 0.5, 0.05, 0.02, 0.35, "call", id="itm-call-div"),
    pytest.param(100, 130, 0.5, 0.05, 0.02, 0.35, "put", id="itm-put-div"),
    pytest.param(50, 60, 2.0, -0.01, 0.00, 0.15, "call", id="otm-call-negrate"),
    pytest.param(500, 450, 0.05, 0.10, 0.03, 0.60, "put", id="short-expiry-put"),
    pytest.param(10, 10, 5.0, 0.00, 0.00, 1.50, "call", id="high-vol-long-expiry"),
    pytest.param(100, 100, 0.001, 0.02, 0.00, 0.05, "call", id="tiny-expiry-atm"),
]


@pytest.mark.parametrize(("s", "k", "t", "r", "q", "true_vol", "kind"), ROUND_TRIP_CASES)
def test_round_trip_recovers_vol(s, k, t, r, q, true_vol, kind):
    option = EuropeanOption(strike=k, expiry=t, kind=kind)
    market = Market(spot=s, rate=r, div_yield=q)
    price = bs_price(option, market, true_vol)
    recovered = implied_vol(price, option, market)
    assert recovered == pytest.approx(true_vol, abs=1e-8)


DEEP_OTM_CASES = [
    # |d2| is large; the model price is orders of magnitude below vega
    # resolution, so Newton must hand off to Brent.
    pytest.param(100, 180, 0.25, 0.02, 0.00, 0.15, "call", id="deep-otm-call"),
    pytest.param(100, 45, 0.25, 0.02, 0.00, 0.18, "put", id="deep-otm-put"),
    pytest.param(100, 300, 0.1, 0.00, 0.00, 0.40, "call", id="very-deep-otm-call"),
]


@pytest.mark.parametrize(("s", "k", "t", "r", "q", "true_vol", "kind"), DEEP_OTM_CASES)
def test_deep_otm_round_trip_forces_brent(s, k, t, r, q, true_vol, kind):
    option = EuropeanOption(strike=k, expiry=t, kind=kind)
    market = Market(spot=s, rate=r, div_yield=q)
    price = bs_price(option, market, true_vol)
    assert 0 < price < 1e-4  # sanity: this really is a deep-OTM case
    result = implied_vol(price, option, market, full_output=True)
    assert isinstance(result, IVResult)
    assert result.method == "brent"
    assert result.vol == pytest.approx(true_vol, abs=1e-8)


def test_full_output_newton_diagnostics():
    option = EuropeanOption(strike=100.0, expiry=1.0, kind="call")
    market = Market(spot=100.0, rate=0.02)
    price = bs_price(option, market, 0.25)
    result = implied_vol(price, option, market, full_output=True)
    assert isinstance(result, IVResult)
    assert result.method == "newton"
    assert result.n_iter >= 1
    assert result.seed > 0
    assert len(result.path) >= 1
    # path entries are (vol, price) evaluations converging on the target
    _final_vol, final_price = result.path[-1]
    assert final_price == pytest.approx(price, abs=1e-6)
    assert result.vol == pytest.approx(0.25, abs=1e-8)


def test_seed_is_brenner_subrahmanyam():
    """ATM-ish seed should land close to true vol, so Newton converges fast."""
    option = EuropeanOption(strike=100.0, expiry=1.0, kind="call")
    market = Market(spot=100.0, rate=0.0)
    price = bs_price(option, market, 0.20)
    result = implied_vol(price, option, market, full_output=True)
    assert result.seed == pytest.approx(np.sqrt(2 * np.pi) * price / 100.0, rel=1e-12)
    assert result.seed == pytest.approx(0.20, abs=0.01)
    assert result.n_iter <= 5


def test_max_iter_exhaustion_falls_back_to_brent():
    option = EuropeanOption(strike=100.0, expiry=1.0, kind="call")
    market = Market(spot=100.0, rate=0.02)
    price = bs_price(option, market, 0.8)  # far from the ATM seed
    result = implied_vol(price, option, market, max_iter=1, full_output=True)
    assert result.method == "brent"
    assert result.vol == pytest.approx(0.8, abs=1e-8)


def test_tol_kwarg_is_respected():
    option = EuropeanOption(strike=100.0, expiry=1.0, kind="call")
    market = Market(spot=100.0, rate=0.02)
    price = bs_price(option, market, 0.3)
    loose = implied_vol(price, option, market, tol=1e-4)
    tight = implied_vol(price, option, market, tol=1e-12)
    assert loose == pytest.approx(0.3, abs=1e-3)
    assert tight == pytest.approx(0.3, abs=1e-10)


# ---------------------------------------------------------------------------
# No-arbitrage rejection
# ---------------------------------------------------------------------------
def test_price_above_upper_bound_raises_with_bounds_in_message():
    option = EuropeanOption(strike=100.0, expiry=1.0, kind="call")
    market = Market(spot=100.0, rate=0.02)
    _, upper = no_arb_bounds(option, market)
    with pytest.raises(ArbitrageViolationError, match="bounds"):
        implied_vol(upper * 1.01, option, market)


def test_price_below_lower_bound_raises():
    option = EuropeanOption(strike=80.0, expiry=1.0, kind="call")  # ITM: lower > 0
    market = Market(spot=100.0, rate=0.05)
    lower, _ = no_arb_bounds(option, market)
    assert lower > 0
    with pytest.raises(ArbitrageViolationError):
        implied_vol(lower * 0.99, option, market)
    with pytest.raises(ArbitrageViolationError):
        implied_vol(-0.5, option, market)


def test_bounds_message_contains_numbers():
    option = EuropeanOption(strike=100.0, expiry=1.0, kind="put")
    market = Market(spot=100.0, rate=0.02)
    lower, upper = no_arb_bounds(option, market)
    with pytest.raises(ArbitrageViolationError) as excinfo:
        implied_vol(upper + 1.0, option, market)
    message = str(excinfo.value)
    assert f"{upper:.10g}" in message
    assert f"{lower:.10g}" in message


def test_vol_outside_bracket_raises_value_error():
    option = EuropeanOption(strike=100.0, expiry=1.0, kind="call")
    market = Market(spot=100.0, rate=0.02)
    price_above_5 = bs_price(option, market, 5.5)  # inside bounds, vol > bracket
    with pytest.raises(ValueError, match="bracket"):
        implied_vol(price_above_5, option, market)


def test_nonpositive_expiry_and_bad_inputs_raise():
    market = Market(spot=100.0, rate=0.02)
    with pytest.raises(ValueError, match="expiry"):
        implied_vol(5.0, EuropeanOption(strike=100.0, expiry=0.0, kind="call"), market)
    with pytest.raises(ValueError, match="finite"):
        implied_vol(np.nan, EuropeanOption(strike=100.0, expiry=1.0, kind="call"), market)
    with pytest.raises(ValueError, match="scalar"):
        implied_vol(
            5.0, EuropeanOption(strike=np.array([90.0, 100.0]), expiry=1.0, kind="call"), market
        )


# ---------------------------------------------------------------------------
# Vectorized wrapper
# ---------------------------------------------------------------------------
def test_vectorized_wrapper_matches_scalar():
    strikes = np.linspace(70, 130, 13)
    option = EuropeanOption(strike=strikes, expiry=0.5, kind="call")
    market = Market(spot=100.0, rate=0.03, div_yield=0.01)
    true_vols = 0.2 + 0.001 * (strikes - 100.0) ** 2 / 100.0  # gentle smile
    prices = bs_price(option, market, true_vols)
    recovered = implied_vol_vectorized(prices, option, market)
    assert recovered.shape == strikes.shape
    np.testing.assert_allclose(recovered, true_vols, atol=1e-8)


def test_vectorized_wrapper_reports_offending_index():
    strikes = np.array([90.0, 100.0, 110.0])
    option = EuropeanOption(strike=strikes, expiry=1.0, kind="call")
    market = Market(spot=100.0, rate=0.02)
    prices = np.array([15.0, 10.0, 200.0])  # last one violates upper bound
    with pytest.raises(ArbitrageViolationError, match=r"element \(2,\)"):
        implied_vol_vectorized(prices, option, market)


def test_vectorized_broadcasts_price_grid_over_expiries():
    expiries = np.array([0.25, 1.0])
    option = EuropeanOption(strike=100.0, expiry=expiries, kind="put")
    market = Market(spot=100.0, rate=0.02)
    prices = np.asarray(bs_price(option, market, 0.3))
    recovered = implied_vol_vectorized(prices, option, market)
    np.testing.assert_allclose(recovered, 0.3, atol=1e-8)
