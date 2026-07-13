"""Monte Carlo engine tests: correctness, variance reduction, Greeks, reproducibility."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from optpricer import (
    AmericanOption,
    EuropeanOption,
    Market,
    MCConfig,
    bs_greeks,
    bs_price,
    mc_greeks_fd,
    mc_greeks_pathwise,
    mc_price,
    simulate_paths,
)

ATM_CALL = EuropeanOption(strike=100.0, expiry=1.0, kind="call")
MKT = Market(spot=100.0, rate=0.03, div_yield=0.01)
VOL = 0.2


# ---------------------------------------------------------------------------
# Price correctness
# ---------------------------------------------------------------------------
def test_price_within_three_se_of_analytic():
    result = mc_price(ATM_CALL, MKT, VOL, MCConfig(n_paths=100_000, seed=42))
    bs = float(bs_price(ATM_CALL, MKT, VOL))
    assert abs(result.price - bs) < 3.0 * result.std_error
    assert result.ci_low < bs < result.ci_high


def test_put_price_within_three_se():
    put = EuropeanOption(strike=110.0, expiry=0.5, kind="put")
    result = mc_price(put, MKT, VOL, MCConfig(n_paths=100_000, seed=11))
    bs = float(bs_price(put, MKT, VOL))
    assert abs(result.price - bs) < 3.0 * result.std_error


finite = {"allow_nan": False, "allow_infinity": False}


@settings(deadline=None, max_examples=20, derandomize=True)
@given(
    st.tuples(
        st.floats(50.0, 150.0, **finite),   # spot
        st.floats(50.0, 150.0, **finite),   # strike
        st.floats(0.1, 2.0, **finite),      # expiry
        st.floats(0.1, 0.6, **finite),      # vol
        st.floats(-0.01, 0.08, **finite),   # rate
        st.floats(0.0, 0.05, **finite),     # div yield
    ),
    st.sampled_from(["call", "put"]),
)
def test_mc_agrees_with_bs_over_parameter_grid(params, kind):
    # 4 SE rather than 3: ~40 derandomized cases, so we budget for the
    # multiple-comparison tail while still asserting statistical agreement.
    s, k, t, vol, r, q = params
    option = EuropeanOption(strike=k, expiry=t, kind=kind)
    market = Market(spot=s, rate=r, div_yield=q)
    result = mc_price(option, market, vol, MCConfig(n_paths=20_000, seed=123))
    bs = float(bs_price(option, market, vol))
    assert abs(result.price - bs) <= 4.0 * max(result.std_error, 1e-12)


def test_multi_step_simulation_same_law_as_single_step():
    """n_steps only changes path resolution, not the terminal distribution."""
    one = mc_price(ATM_CALL, MKT, VOL, MCConfig(n_paths=100_000, seed=5, n_steps=1))
    many = mc_price(ATM_CALL, MKT, VOL, MCConfig(n_paths=100_000, seed=5, n_steps=12))
    joint_se = np.hypot(one.std_error, many.std_error)
    assert abs(one.price - many.price) < 3.0 * joint_se


# ---------------------------------------------------------------------------
# Variance reduction
# ---------------------------------------------------------------------------
def test_antithetic_reduces_standard_error():
    plain = mc_price(ATM_CALL, MKT, VOL, MCConfig(n_paths=100_000, seed=42))
    anti = mc_price(ATM_CALL, MKT, VOL, MCConfig(n_paths=100_000, seed=42, antithetic=True))
    assert anti.std_error < plain.std_error
    assert anti.n_effective == 50_000  # pairs, not paths


def test_control_variate_reduction_factor():
    cv = mc_price(ATM_CALL, MKT, VOL, MCConfig(n_paths=100_000, seed=42, control_variate=True))
    assert cv.vr_factor is not None and cv.vr_factor > 1.5
    assert cv.control_beta is not None and cv.control_beta > 0.0
    plain = mc_price(ATM_CALL, MKT, VOL, MCConfig(n_paths=100_000, seed=42))
    assert cv.std_error < plain.std_error / 1.5


def test_combined_variance_reduction_beats_either_alone():
    base = MCConfig(n_paths=100_000, seed=42)
    from dataclasses import replace

    plain = mc_price(ATM_CALL, MKT, VOL, base)
    both = mc_price(ATM_CALL, MKT, VOL, replace(base, antithetic=True, control_variate=True))
    assert both.std_error < plain.std_error / 3.0
    assert both.price == pytest.approx(float(bs_price(ATM_CALL, MKT, VOL)), abs=0.1)


def test_vr_fields_none_without_control():
    plain = mc_price(ATM_CALL, MKT, VOL, MCConfig(n_paths=10_000, seed=1))
    assert plain.vr_factor is None and plain.control_beta is None


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def test_same_seed_bit_identical():
    a = mc_price(ATM_CALL, MKT, VOL, MCConfig(n_paths=50_000, seed=99, antithetic=True))
    b = mc_price(ATM_CALL, MKT, VOL, MCConfig(n_paths=50_000, seed=99, antithetic=True))
    assert a.price == b.price and a.std_error == b.std_error


def test_different_seeds_agree_within_ci():
    a = mc_price(ATM_CALL, MKT, VOL, MCConfig(n_paths=100_000, seed=1))
    b = mc_price(ATM_CALL, MKT, VOL, MCConfig(n_paths=100_000, seed=2))
    assert a.price != b.price  # genuinely different randomness
    assert abs(a.price - b.price) < 4.0 * np.hypot(a.std_error, b.std_error)


# ---------------------------------------------------------------------------
# Path simulation
# ---------------------------------------------------------------------------
def test_simulate_paths_shape_and_start():
    paths = simulate_paths(MKT, VOL, 1.0, MCConfig(n_paths=1_000, n_steps=50, seed=3))
    assert paths.shape == (1_000, 51)
    assert np.all(paths[:, 0] == 100.0)
    assert np.all(paths > 0.0)


def test_simulate_paths_martingale_property():
    """Discounted (at r - q) terminal stock must average to the spot."""
    paths = simulate_paths(MKT, VOL, 2.0, MCConfig(n_paths=200_000, seed=8))
    terminal = paths[:, -1]
    discounted_mean = np.exp(-(MKT.rate - MKT.div_yield) * 2.0) * terminal.mean()
    se = np.exp(-(MKT.rate - MKT.div_yield) * 2.0) * terminal.std(ddof=1) / np.sqrt(len(terminal))
    assert abs(discounted_mean - 100.0) < 4.0 * se


def test_simulate_paths_antithetic_mirrors():
    config = MCConfig(n_paths=100, n_steps=10, seed=4, antithetic=True)
    paths = simulate_paths(MKT, VOL, 1.0, config)
    # log-returns of mirror rows are exact negations
    log_a = np.log(paths[:50, -1] / 100.0)
    log_b = np.log(paths[50:, -1] / 100.0)
    drift = (MKT.rate - MKT.div_yield - 0.5 * VOL * VOL) * 1.0
    np.testing.assert_allclose(log_a - drift, -(log_b - drift), atol=1e-12)


# ---------------------------------------------------------------------------
# Greeks: pathwise and FD vs analytic
# ---------------------------------------------------------------------------
def _tolerance(se: float, analytic: float) -> float:
    """3 SE statistical band plus a small allowance for O(h^2) FD bias."""
    return 3.0 * se + 1e-3 * abs(analytic) + 1e-4


@pytest.mark.parametrize("kind", ["call", "put"])
def test_pathwise_greeks_match_analytic(kind):
    option = EuropeanOption(strike=105.0, expiry=0.75, kind=kind)
    analytic = bs_greeks(option, MKT, 0.25)
    pw = mc_greeks_pathwise(option, MKT, 0.25, MCConfig(n_paths=200_000, seed=7, antithetic=True))
    assert abs(pw.delta.value - analytic.delta) < 3.0 * pw.delta.std_error
    assert abs(pw.vega.value - analytic.vega) < 3.0 * pw.vega.std_error
    assert pw.delta.ci_low < analytic.delta < pw.delta.ci_high


@pytest.mark.parametrize(
    ("kind", "strike", "vol"),
    [("call", 100.0, 0.2), ("put", 100.0, 0.2), ("call", 120.0, 0.35), ("put", 85.0, 0.15)],
)
def test_fd_crn_greeks_match_analytic(kind, strike, vol):
    option = EuropeanOption(strike=strike, expiry=1.0, kind=kind)
    analytic = bs_greeks(option, MKT, vol)
    fd = mc_greeks_fd(option, MKT, vol, MCConfig(n_paths=200_000, seed=7, antithetic=True))
    for name, estimate in fd.as_dict().items():
        target = getattr(analytic, name)
        assert abs(estimate.value - target) < _tolerance(estimate.std_error, target), (
            f"{name}: fd={estimate.value} analytic={target} se={estimate.std_error}"
        )


def test_crn_slashes_fd_variance():
    """The killer demo: independent seeds blow the FD delta SE up by >5x."""
    config = MCConfig(n_paths=50_000, seed=7)
    crn = mc_greeks_fd(ATM_CALL, MKT, VOL, config)
    indep = mc_greeks_fd(ATM_CALL, MKT, VOL, config, common_random_numbers=False)
    assert indep.delta.std_error > 5.0 * crn.delta.std_error


def test_pathwise_and_fd_agree_with_each_other():
    config = MCConfig(n_paths=200_000, seed=21, antithetic=True)
    pw = mc_greeks_pathwise(ATM_CALL, MKT, VOL, config)
    fd = mc_greeks_fd(ATM_CALL, MKT, VOL, config)
    joint = np.hypot(pw.delta.std_error, fd.delta.std_error)
    assert abs(pw.delta.value - fd.delta.value) < 3.0 * joint + 1e-4


# ---------------------------------------------------------------------------
# Loud validation
# ---------------------------------------------------------------------------
def test_american_rejected_with_guidance():
    with pytest.raises(TypeError, match="Longstaff"):
        mc_price(AmericanOption(100.0, 1.0, "put"), MKT, VOL, MCConfig(n_paths=100, seed=0))


def test_bad_config_rejected():
    with pytest.raises(ValueError, match="n_paths"):
        MCConfig(n_paths=1)
    with pytest.raises(ValueError, match="n_steps"):
        MCConfig(n_paths=100, n_steps=0)


def test_bad_market_inputs_rejected():
    with pytest.raises(ValueError, match="vol"):
        mc_price(ATM_CALL, MKT, -0.1, MCConfig(n_paths=100, seed=0))
    expired = EuropeanOption(strike=100.0, expiry=0.0, kind="call")
    with pytest.raises(ValueError, match="expiry"):
        mc_price(expired, MKT, VOL, MCConfig(n_paths=100, seed=0))
    chain = EuropeanOption(strike=np.array([90.0, 100.0]), expiry=1.0, kind="call")
    with pytest.raises(ValueError, match="scalar"):
        mc_price(chain, MKT, VOL, MCConfig(n_paths=100, seed=0))
