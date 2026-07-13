"""optpricer dashboard: interactive pricing, Greeks, IV, trees and Monte Carlo.

Run with:  streamlit run dashboard/app.py

Every displayed number comes from the ``optpricer`` library; this app only
handles layout, caching and controls.
"""

import numpy as np
import streamlit as st
from content import (
    AMERICAN_CALL_CLASSIC,
    ANTITHETIC_AND_CONTROL,
    BACKWARD_INDUCTION,
    BOUNDARY_MEANING,
    GREEK_THEORY,
    WHY_CRN,
    WHY_SQRT_N,
)
from plots import (
    GREEK_ORDER,
    exercise_boundary_figure,
    greek_surface_figure,
    greeks_grid_figure,
    iv_convergence_figure,
    mc_convergence_figure,
    mc_paths_figure,
    price_vs_spot_figure,
    tree_convergence_figure,
)

from optpricer import (
    AmericanOption,
    ArbitrageViolationError,
    EuropeanOption,
    Market,
    MCConfig,
    binomial_price,
    bs_greeks,
    bs_price,
    exercise_boundary,
    implied_vol,
    mc_greeks_fd,
    mc_price,
    no_arb_bounds,
    parity_gap,
    simulate_paths,
    theta_per_day,
)
from optpricer.analysis import (
    fit_convergence_slopes,
    greeks_agreement,
    mc_convergence,
    tree_convergence,
    variance_reduction_report,
)

st.set_page_config(page_title="optpricer — options pricing explorer", layout="wide")

# ---------------------------------------------------------------------------
# Sidebar: shared market & contract controls
# ---------------------------------------------------------------------------
st.sidebar.title("optpricer")
st.sidebar.caption("Phase 2 — analytic core + trees + Monte Carlo")

kind = st.sidebar.radio("Option type", ["call", "put"], horizontal=True)
spot = st.sidebar.slider("Spot S", 10.0, 300.0, 100.0, 1.0)
strike = st.sidebar.slider("Strike K", 10.0, 300.0, 100.0, 1.0)
expiry = st.sidebar.slider("Time to expiry T (years, ACT/365)", 0.01, 3.0, 1.0, 0.01)
vol_pct = st.sidebar.slider("Volatility σ (%)", 1.0, 150.0, 20.0, 0.5)
rate_pct = st.sidebar.slider("Risk-free rate r (%)", -2.0, 15.0, 3.0, 0.25)
div_pct = st.sidebar.slider("Dividend yield q (%)", 0.0, 8.0, 0.0, 0.25)

st.sidebar.divider()
st.sidebar.caption("Numerical engines")
n_steps = int(st.sidebar.slider("Tree steps n", 25, 1000, 300, 25))
n_paths = int(
    st.sidebar.select_slider(
        "MC paths N", options=[2_000, 5_000, 10_000, 20_000, 50_000, 100_000], value=20_000
    )
)
seed = int(st.sidebar.number_input("MC seed", min_value=0, max_value=10_000, value=0))

vol = vol_pct / 100.0
rate = rate_pct / 100.0
div_yield = div_pct / 100.0

option = EuropeanOption(strike=strike, expiry=expiry, kind=kind)
market = Market(spot=spot, rate=rate, div_yield=div_yield)
price_now = float(bs_price(option, market, vol))
greeks_now = bs_greeks(option, market, vol)

st.sidebar.divider()
st.sidebar.metric(f"{kind.capitalize()} price (BS)", f"{price_now:.4f}")
st.sidebar.caption(
    f"Δ {greeks_now.delta:.3f} | Γ {greeks_now.gamma:.4f} | vega {greeks_now.vega:.2f} | "
    f"θ/day {theta_per_day(greeks_now.theta):.4f} | ρ {greeks_now.rho:.2f}"
)


# ---------------------------------------------------------------------------
# Cached library calls (keyed on primitives, including the seed)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_tree_convergence(kind, spot, strike, expiry, rate, q, vol, max_steps):
    grid = np.unique(np.geomspace(10, max(max_steps, 100), 25).astype(int))
    return tree_convergence(
        EuropeanOption(strike=strike, expiry=expiry, kind=kind),
        Market(spot=spot, rate=rate, div_yield=q),
        vol,
        grid.tolist(),
    )


@st.cache_data(show_spinner=False)
def cached_binomial(exercise, kind, spot, strike, expiry, rate, q, vol, n):
    cls = AmericanOption if exercise == "american" else EuropeanOption
    return binomial_price(
        cls(strike=strike, expiry=expiry, kind=kind),
        Market(spot=spot, rate=rate, div_yield=q),
        vol,
        n,
        richardson=True,
    )


@st.cache_data(show_spinner=False)
def cached_boundary(kind, spot, strike, expiry, rate, q, vol, n):
    return exercise_boundary(
        AmericanOption(strike=strike, expiry=expiry, kind=kind),
        Market(spot=spot, rate=rate, div_yield=q),
        vol,
        n,
    )


@st.cache_data(show_spinner=False)
def cached_paths(spot, rate, q, vol, expiry, seed):
    return simulate_paths(
        Market(spot=spot, rate=rate, div_yield=q),
        vol,
        expiry,
        MCConfig(n_paths=300, n_steps=100, seed=seed),
    )


@st.cache_data(show_spinner=False)
def cached_mc_price(kind, spot, strike, expiry, rate, q, vol, n_paths, seed, anti, cv):
    return mc_price(
        EuropeanOption(strike=strike, expiry=expiry, kind=kind),
        Market(spot=spot, rate=rate, div_yield=q),
        vol,
        MCConfig(n_paths=n_paths, seed=seed, antithetic=anti, control_variate=cv),
    )


@st.cache_data(show_spinner=False)
def cached_mc_convergence(kind, spot, strike, expiry, rate, q, vol, max_paths, seed):
    grid = np.unique(np.geomspace(1_000, max(max_paths, 8_000), 6).astype(int))
    return mc_convergence(
        EuropeanOption(strike=strike, expiry=expiry, kind=kind),
        Market(spot=spot, rate=rate, div_yield=q),
        vol,
        grid.tolist(),
        seed=seed,
    )


@st.cache_data(show_spinner=False)
def cached_vr_report(kind, spot, strike, expiry, rate, q, vol, n_paths, seed):
    return variance_reduction_report(
        EuropeanOption(strike=strike, expiry=expiry, kind=kind),
        Market(spot=spot, rate=rate, div_yield=q),
        vol,
        n_paths=n_paths,
        seed=seed,
    )


@st.cache_data(show_spinner=False)
def cached_greeks_agreement(kind, spot, strike, expiry, rate, q, vol, n_paths, seed):
    return greeks_agreement(
        EuropeanOption(strike=strike, expiry=expiry, kind=kind),
        Market(spot=spot, rate=rate, div_yield=q),
        vol,
        MCConfig(n_paths=n_paths, seed=seed, antithetic=True),
    )


@st.cache_data(show_spinner=False)
def cached_fd_delta(kind, spot, strike, expiry, rate, q, vol, n_paths, seed, crn):
    fd = mc_greeks_fd(
        EuropeanOption(strike=strike, expiry=expiry, kind=kind),
        Market(spot=spot, rate=rate, div_yield=q),
        vol,
        MCConfig(n_paths=n_paths, seed=seed),
        common_random_numbers=crn,
    )
    return fd.delta.value, fd.delta.std_error


tabs = st.tabs(
    [
        "Pricing Explorer",
        "Greeks Lab",
        "Implied Vol",
        "Trees & American",
        "Monte Carlo Lab",
        "Theory / About",
    ]
)
tab_price, tab_greeks, tab_iv, tab_tree, tab_mc, tab_theory = tabs

# ---------------------------------------------------------------------------
# Tab 1: Pricing Explorer
# ---------------------------------------------------------------------------
with tab_price:
    st.subheader("Price vs spot, and how time value melts away")
    col_ctrl, col_plot = st.columns([1, 3])
    with col_ctrl:
        t_anim = st.slider(
            "Animate time to expiry (years)", 0.0, float(expiry), float(expiry), 0.01,
            help="Drag toward 0 to watch the price curve collapse onto the payoff.",
        )
        show_fan = st.checkbox("Show decay fan", value=True)
        remaining = bs_price(
            EuropeanOption(strike=strike, expiry=t_anim, kind=kind), market, vol
        ) if t_anim > 0 else bs_price(
            EuropeanOption(strike=strike, expiry=0.0, kind=kind), market, vol
        )
        intrinsic_now = float(
            bs_price(EuropeanOption(strike=strike, expiry=0.0, kind=kind), market, vol)
        )
        st.metric("Price at slider T", f"{float(remaining):.4f}")
        st.metric("Intrinsic value", f"{intrinsic_now:.4f}")
        st.metric("Time value", f"{float(remaining) - intrinsic_now:.4f}")
    with col_plot:
        fractions = (0.05, 0.25, 0.5, 0.75) if show_fan else ()
        st.plotly_chart(
            price_vs_spot_figure(kind, strike, t_anim, rate, div_yield, vol, spot,
                                 decay_fractions=fractions),
            use_container_width=True,
        )

    with st.expander("The Black-Scholes formula, term by term"):
        st.latex(
            r"C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2), \qquad "
            r"P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)"
        )
        st.latex(
            r"d_1 = \frac{\ln(S/K) + (r - q + \tfrac{1}{2}\sigma^2)\,T}{\sigma\sqrt{T}}, "
            r"\qquad d_2 = d_1 - \sigma\sqrt{T}"
        )
        st.markdown(
            """
- **$N(d_2)$** is the *risk-neutral probability the option finishes in the money*.
  The term $K e^{-rT} N(d_2)$ is the discounted expected strike payment: you pay
  $K$ at expiry, but only in the states where you exercise.
- **$N(d_1)$** is *not* a probability of exercise — it is the exercise probability
  under the *stock-numeraire* measure. $S e^{-qT} N(d_1)$ is the present value of
  receiving the stock upon exercise; it is also the option's delta (up to $e^{-qT}$).
- **Discounting**: both legs are discounted at $r$ because under the risk-neutral
  measure $\\mathbb{Q}$ every asset earns the risk-free rate on average; the
  dividend yield $q$ leaks value out of holding the option rather than the stock,
  hence the $e^{-qT}$ haircut on the stock leg.
- **Drift under $\\mathbb{Q}$**: the real-world expected return of the stock never
  appears — replication by continuous delta-hedging removes it. That is the deep
  content of the model: price = cost of the hedge, not a forecast.
            """
        )

# ---------------------------------------------------------------------------
# Tab 2: Greeks Lab
# ---------------------------------------------------------------------------
with tab_greeks:
    st.subheader("Greek curves vs spot")
    st.plotly_chart(
        greeks_grid_figure(kind, strike, expiry, rate, div_yield, vol, spot),
        use_container_width=True,
    )
    st.subheader("Greek surface over (spot, expiry)")
    surface_greek = st.selectbox("Greek", GREEK_ORDER, index=1)
    st.plotly_chart(
        greek_surface_figure(surface_greek, kind, strike, rate, div_yield, vol, spot),
        use_container_width=True,
    )
    st.subheader("Theory: one Greek at a time")
    for name, (formula, text) in GREEK_THEORY.items():
        with st.expander(name.capitalize()):
            st.latex(formula)
            st.markdown(text)

# ---------------------------------------------------------------------------
# Tab 3: Implied Vol
# ---------------------------------------------------------------------------
with tab_iv:
    st.subheader("Invert the model: from price back to volatility")
    col_in, col_out = st.columns([1, 3])
    with col_in:
        mode = st.radio("Price source", ["Synthetic chain", "Manual price"])
        if mode == "Synthetic chain":
            chain_strikes = [round(float(k), 1) for k in np.linspace(0.6 * spot, 1.4 * spot, 15)]
            chain_vol = st.slider('"True" chain vol (%)', 5.0, 100.0, vol_pct, 0.5) / 100.0
            pick = st.selectbox("Strike", chain_strikes, index=7)
            iv_option = EuropeanOption(strike=float(pick), expiry=expiry, kind=kind)
            target_price = float(bs_price(iv_option, market, chain_vol))
            st.metric("Chain price", f"{target_price:.6f}")
        else:
            iv_option = option
            lower_b, upper_b = no_arb_bounds(iv_option, market)
            target_price = st.number_input(
                "Market price", min_value=0.0, value=round(price_now * 1.1, 4),
                step=0.01, format="%.4f",
                help=f"No-arbitrage bounds: [{lower_b:.4f}, {upper_b:.4f}]",
            )
        lower_b, upper_b = no_arb_bounds(iv_option, market)
        st.caption(f"No-arbitrage bounds: [{lower_b:.4f}, {upper_b:.4f}]")

    with col_out:
        try:
            result = implied_vol(target_price, iv_option, market, full_output=True)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Implied vol", f"{result.vol * 100:.4f}%")
            m2.metric("Method", result.method)
            m3.metric("Newton iters", result.n_iter)
            m4.metric("B-S seed", f"{result.seed * 100:.2f}%")
            st.plotly_chart(
                iv_convergence_figure(result, target_price, iv_option, market),
                use_container_width=True,
            )
        except ArbitrageViolationError as exc:
            st.error(f"Arbitrage violation — {exc}")
        except ValueError as exc:
            st.error(f"Solver error — {exc}")

    with st.expander("Why implied vol is the market's language"):
        st.markdown(
            """
Quoting prices in dollars conflates moneyness, expiry, rates and dividends;
quoting in *implied vol* strips all of that out and leaves the one free
parameter of Black-Scholes. Traders quote, risk-manage and mark books in vol.

**The solver**: Newton-Raphson iterates
$\\sigma_{n+1} = \\sigma_n - (BS(\\sigma_n) - P_{mkt}) / \\text{vega}(\\sigma_n)$ —
vega *is* the Newton derivative. It is seeded with the Brenner-Subrahmanyam
approximation $\\sigma_0 \\approx \\sqrt{2\\pi/T}\\, P / S$, which is exact enough
ATM that convergence takes a handful of iterations.

**Why deep OTM is hard**: out in the wings vega decays like the Gaussian density,
so the price-vol function goes flat. Newton steps explode (dividing by a vanishing
vega) and double precision runs out of price resolution. The solver detects the
stall and switches to Brent's bracketing method on $[10^{-6}, 5]$, which trades
quadratic convergence for guaranteed progress in vol space.
            """
        )

# ---------------------------------------------------------------------------
# Tab 4: Trees & American Exercise
# ---------------------------------------------------------------------------
with tab_tree:
    st.subheader("CRR binomial tree: convergence and early exercise")
    eu_tree = cached_binomial("european", kind, spot, strike, expiry, rate, div_yield, vol,
                              n_steps)
    am_tree = cached_binomial("american", kind, spot, strike, expiry, rate, div_yield, vol,
                              n_steps)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("European (tree)", f"{eu_tree:.4f}")
    m2.metric("American (tree)", f"{am_tree:.4f}")
    m3.metric("Early-exercise premium", f"{am_tree - eu_tree:.4f}")
    m4.metric("BS analytic (European)", f"{price_now:.4f}")

    st.markdown("**Convergence to Black-Scholes** (European contract, current parameters)")
    conv_df = cached_tree_convergence(kind, spot, strike, expiry, rate, div_yield, vol, n_steps)
    st.plotly_chart(tree_convergence_figure(conv_df), use_container_width=True)
    st.caption(
        "The raw CRR series oscillates between even and odd step counts as the "
        "strike moves relative to the lattice nodes; averaging n and n+1 "
        "(Richardson) cancels the oscillating term."
    )

    st.markdown("**Early-exercise boundary** (American put, current parameters)")
    times, boundary = cached_boundary("put", spot, strike, expiry, rate, div_yield, vol, 500)
    if np.isnan(boundary).all():
        st.info("No early-exercise region for these parameters.")
    else:
        st.plotly_chart(
            exercise_boundary_figure(times, boundary, strike, "put"), use_container_width=True
        )

    with st.expander("Backward induction in plain language"):
        st.markdown(BACKWARD_INDUCTION)
    with st.expander("Why an American call on a non-dividend stock is never exercised early"):
        st.markdown(AMERICAN_CALL_CLASSIC)
    with st.expander("What the exercise boundary means for a holder"):
        st.markdown(BOUNDARY_MEANING)

# ---------------------------------------------------------------------------
# Tab 5: Monte Carlo Lab
# ---------------------------------------------------------------------------
with tab_mc:
    st.subheader("Monte Carlo: paths, convergence, and Greeks three ways")

    col_a, col_b = st.columns([1, 3])
    with col_a:
        use_anti = st.checkbox("Antithetic variates", value=True)
        use_cv = st.checkbox("Control variate", value=True)
        mc_result = cached_mc_price(kind, spot, strike, expiry, rate, div_yield, vol,
                                    n_paths, seed, use_anti, use_cv)
        st.metric("MC price", f"{mc_result.price:.4f}",
                  help="95% CI half-width shown below")
        st.metric("± 95% CI", f"{1.96 * mc_result.std_error:.4f}")
        st.metric("BS analytic", f"{price_now:.4f}")
        if mc_result.vr_factor is not None:
            st.metric("Control-variate VR factor", f"{mc_result.vr_factor:.1f}x")
    with col_b:
        paths = cached_paths(spot, rate, div_yield, vol, expiry, seed)
        st.plotly_chart(mc_paths_figure(paths, strike, expiry), use_container_width=True)

    st.markdown("**Standard error vs paths** (log-log; all methods share the -1/2 slope)")
    mc_conv = cached_mc_convergence(kind, spot, strike, expiry, rate, div_yield, vol,
                                    n_paths, seed)
    st.plotly_chart(mc_convergence_figure(mc_conv), use_container_width=True)
    slopes = fit_convergence_slopes(mc_conv)
    st.caption(
        "Fitted log-log slopes: "
        + ", ".join(f"{row.method} = {row.slope:.3f}" for row in slopes.itertuples())
        + " (theory: -0.500)"
    )

    st.markdown("**Greeks three ways**: analytic vs pathwise vs finite-difference (CRN)")
    agreement = cached_greeks_agreement(kind, spot, strike, expiry, rate, div_yield, vol,
                                        n_paths, seed)
    display = agreement.assign(
        ci95=("± " + (1.96 * agreement["std_error"]).map("{:.4f}".format)),
    )[["greek", "method", "analytic", "value", "ci95", "z", "agrees"]]
    styled = display.style.map(
        lambda ok: "background-color: #d3f9d8" if ok else "background-color: #ffe3e3",
        subset=["agrees"],
    ).format({"analytic": "{:.4f}", "value": "{:.4f}", "z": "{:.2f}"})
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.markdown("**Variance reduction: what does each trick buy?**")
    vr_df = cached_vr_report(kind, spot, strike, expiry, rate, div_yield, vol, n_paths, seed)
    st.dataframe(
        vr_df.style.format(
            {"price": "{:.4f}", "std_error": "{:.5f}", "vr_factor": "{:.1f}x",
             "seconds": "{:.3f}", "efficiency": "{:.3f}"}
        ),
        use_container_width=True, hide_index=True,
    )
    st.caption("efficiency = variance x time, normalized to plain = 1 (lower is better).")

    st.markdown("**Common random numbers: the live demo**")
    crn_on = st.toggle("Use common random numbers for FD Greeks", value=True)
    d_val, d_se = cached_fd_delta(kind, spot, strike, expiry, rate, div_yield, vol,
                                  min(n_paths, 50_000), seed, crn_on)
    c1, c2, c3 = st.columns(3)
    c1.metric("FD delta", f"{d_val:.4f}")
    c2.metric("FD delta SE", f"{d_se:.5f}")
    c3.metric("Analytic delta", f"{greeks_now.delta:.4f}")
    if not crn_on:
        _, se_crn = cached_fd_delta(kind, spot, strike, expiry, rate, div_yield, vol,
                                    min(n_paths, 50_000), seed, True)
        st.warning(
            f"Independent seeds inflate the FD delta standard error by "
            f"{d_se / se_crn:.0f}x at the same path budget."
        )

    with st.expander("Why MC error shrinks as 1/√N"):
        st.markdown(WHY_SQRT_N)
    with st.expander("How antithetic and control variates work"):
        st.markdown(ANTITHETIC_AND_CONTROL)
    with st.expander("Why common random numbers matter for FD Greeks"):
        st.markdown(WHY_CRN)

# ---------------------------------------------------------------------------
# Tab 6: Theory / About
# ---------------------------------------------------------------------------
with tab_theory:
    st.subheader("Model assumptions")
    st.markdown(
        """
Black-Scholes-Merton prices a European option under:

1. **Geometric Brownian motion**: $dS_t = (\\mu - q) S_t\\,dt + \\sigma S_t\\,dW_t$
   with *constant* volatility σ and continuous dividend yield $q$.
2. **Frictionless markets**: continuous trading, no transaction costs or market
   impact, unlimited shorting, borrow/lend at one constant rate $r$.
3. **No arbitrage**: the delta-hedged portfolio must earn $r$, which pins the
   price independent of anyone's return forecast $\\mu$.

The binomial tree and Monte Carlo engines (Phase 2) share these dynamics; they
relax the *solution method*, not the model. The tree adds American exercise via
backward induction; Monte Carlo adds a statistical error bar and scales to
payoffs with no closed form.
        """
    )
    st.subheader("Risk-neutral pricing in one paragraph")
    st.markdown(
        """
Hedging an option with $\\Delta$ shares removes the $dW$ risk; a riskless
portfolio must earn the riskless rate, which forces the option value to solve the
Black-Scholes PDE. Feynman-Kac turns that PDE into an expectation: the price is
the *discounted expected payoff under a measure* $\\mathbb{Q}$ *where the stock
drifts at* $r - q$. $\\mathbb{Q}$ is not a forecast — it is the bookkeeping of
replication cost.
        """
    )
    st.latex(r"V_0 = e^{-rT}\, \mathbb{E}^{\mathbb{Q}}\!\left[\,\text{payoff}(S_T)\,\right]")
    st.subheader("Known limitations")
    st.markdown(
        """
Constant vol is empirically false: inverting market prices across strikes yields a
**smile/skew**, i.e. the model disagrees with itself. Fat tails, stochastic vol,
jumps and discrete hedging all matter in practice. *Phase 3 of this project
calibrates Merton jump-diffusion and Heston to SPX options precisely to capture
the smile this model cannot.*
        """
    )
    st.subheader("Conventions used throughout")
    st.markdown(
        """
| Quantity | Convention |
|---|---|
| Time | year fractions, ACT/365 |
| Rates & dividend yield | continuously compounded, annualized |
| Theta | per **year** (sidebar shows per-day = /365) |
| Vega | per unit of σ (divide by 100 for per vol point) |
| Rho | per unit of r |
| Expiry = 0 | intrinsic value; vol = 0 → discounted forward payoff |
| MC results | always with standard error and 95% CI, never bare floats |
| Tree Greeks | delta/gamma/theta from the lattice, vega/rho by bump |
        """
    )
    st.subheader("References")
    st.markdown(
        """
- Black, F. & Scholes, M. (1973). *The Pricing of Options and Corporate
  Liabilities*. Journal of Political Economy 81(3).
- Merton, R. C. (1973). *Theory of Rational Option Pricing*. Bell Journal of
  Economics 4(1).
- Cox, J., Ross, S. & Rubinstein, M. (1979). *Option Pricing: A Simplified
  Approach*. Journal of Financial Economics 7(3).
- Glasserman, P. *Monte Carlo Methods in Financial Engineering*. Springer, 2004.
- Hull, J. C. *Options, Futures, and Other Derivatives* (9th ed.).
- Haug, E. G. *The Complete Guide to Option Pricing Formulas* (2nd ed.).
- Brenner, M. & Subrahmanyam, M. (1988). *A Simple Formula to Compute the
  Implied Standard Deviation*. Financial Analysts Journal 44(5).
- Longstaff, F. & Schwartz, E. (2001). *Valuing American Options by
  Simulation*. Review of Financial Studies 14(1). (Phase 4: LSMC.)
        """
    )
    call_leg = bs_price(EuropeanOption(strike=strike, expiry=expiry, kind="call"), market, vol)
    put_leg = bs_price(EuropeanOption(strike=strike, expiry=expiry, kind="put"), market, vol)
    gap = float(parity_gap(call_leg, put_leg, option, market))
    st.caption(
        f"Sanity check, live from the library: put-call parity gap at current inputs = {gap:.2e}"
    )
