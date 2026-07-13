"""optpricer dashboard: interactive Black-Scholes teaching & exploration app.

Run with:  streamlit run dashboard/app.py

Every displayed number comes from the ``optpricer`` library; this app only
handles layout and controls.
"""

import numpy as np
import streamlit as st
from plots import (
    GREEK_ORDER,
    greek_surface_figure,
    greeks_grid_figure,
    iv_convergence_figure,
    price_vs_spot_figure,
)

from optpricer import (
    ArbitrageViolationError,
    EuropeanOption,
    Market,
    bs_greeks,
    bs_price,
    implied_vol,
    no_arb_bounds,
    parity_gap,
    theta_per_day,
)

st.set_page_config(page_title="optpricer — Black-Scholes explorer", layout="wide")

# ---------------------------------------------------------------------------
# Sidebar: shared market & contract controls
# ---------------------------------------------------------------------------
st.sidebar.title("optpricer")
st.sidebar.caption("Phase 1 — analytic Black-Scholes-Merton")

kind = st.sidebar.radio("Option type", ["call", "put"], horizontal=True)
spot = st.sidebar.slider("Spot S", 10.0, 300.0, 100.0, 1.0)
strike = st.sidebar.slider("Strike K", 10.0, 300.0, 100.0, 1.0)
expiry = st.sidebar.slider("Time to expiry T (years, ACT/365)", 0.01, 3.0, 1.0, 0.01)
vol_pct = st.sidebar.slider("Volatility σ (%)", 1.0, 150.0, 20.0, 0.5)
rate_pct = st.sidebar.slider("Risk-free rate r (%)", -2.0, 15.0, 3.0, 0.25)
div_pct = st.sidebar.slider("Dividend yield q (%)", 0.0, 8.0, 0.0, 0.25)

vol = vol_pct / 100.0
rate = rate_pct / 100.0
div_yield = div_pct / 100.0

option = EuropeanOption(strike=strike, expiry=expiry, kind=kind)
market = Market(spot=spot, rate=rate, div_yield=div_yield)
price_now = float(bs_price(option, market, vol))
greeks_now = bs_greeks(option, market, vol)

st.sidebar.divider()
st.sidebar.metric(f"{kind.capitalize()} price", f"{price_now:.4f}")
st.sidebar.caption(
    f"Δ {greeks_now.delta:.3f} | Γ {greeks_now.gamma:.4f} | vega {greeks_now.vega:.2f} | "
    f"θ/day {theta_per_day(greeks_now.theta):.4f} | ρ {greeks_now.rho:.2f}"
)

tab_price, tab_greeks, tab_iv, tab_theory = st.tabs(
    ["Pricing Explorer", "Greeks Lab", "Implied Vol", "Theory / About"]
)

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
GREEK_THEORY = {
    "delta": (
        r"\Delta = \frac{\partial V}{\partial S} = e^{-qT} N(d_1) \ \text{(call)}, "
        r"\quad e^{-qT}(N(d_1) - 1) \ \text{(put)}",
        """
**Definition & hedge**: the number of shares that replicates the option locally.
A desk quoting a call hedges by shorting $\\Delta$ shares; the residual P&L is then
driven by gamma and vega. **Interview gotcha**: $N(d_1)$ alone is *not* the
probability of exercise ($N(d_2)$ is, under $\\mathbb{Q}$), and with a dividend
yield the call delta caps at $e^{-qT} < 1$, not 1.
        """,
    ),
    "gamma": (
        r"\Gamma = \frac{\partial^2 V}{\partial S^2} "
        r"= \frac{e^{-qT}\,\varphi(d_1)}{S\sigma\sqrt{T}}",
        """
**Definition & hedge**: convexity of the option value in spot — how fast delta moves.
Long options are long gamma: rebalancing the delta hedge systematically *buys low,
sells high*, which is exactly what theta pays for. **Gotcha**: gamma and vega peak
near the ATM strike and gamma explodes as $T \\to 0$ ATM, while vega *shrinks* —
short-dated risk is gamma risk, long-dated risk is vega risk.
        """,
    ),
    "vega": (
        r"\text{vega} = \frac{\partial V}{\partial \sigma} = S e^{-qT}\varphi(d_1)\sqrt{T}",
        """
**Definition & hedge**: sensitivity to implied vol, per unit of σ (divide by 100 for
per-vol-point). It is the Newton derivative when inverting for implied vol.
**Gotcha**: vega and gamma are tied — $\\text{vega} = \\Gamma S^2 \\sigma T$ —
so you cannot be long gamma and short vega at a single strike/expiry;
separating them takes a calendar spread.
        """,
    ),
    "theta": (
        r"\Theta = \frac{\partial V}{\partial t} = -\frac{S e^{-qT}\varphi(d_1)\sigma}{2\sqrt{T}}"
        r" + qSe^{-qT}N(d_1) - rKe^{-rT}N(d_2) \ \text{(call)}",
        """
**Definition**: calendar-time decay, quoted here *per year* (the sidebar shows
per-day = yearly/365). For a delta-hedged book,
$\\Theta \\approx -\\tfrac{1}{2}\\Gamma S^2 \\sigma^2$:
decay is the rent paid for gamma. **Gotcha**: theta is not always negative —
deep-ITM European puts (waiting to receive $K$) and high-dividend calls can have
positive theta. Sign conventions differ across desks: always ask "per day or per
year, and with which sign?"
        """,
    ),
    "rho": (
        r"\rho = \frac{\partial V}{\partial r} = KTe^{-rT}N(d_2) \ \text{(call)}, "
        r"\quad -KTe^{-rT}N(-d_2) \ \text{(put)}",
        """
**Definition**: sensitivity to the risk-free rate, per unit of $r$. Calls gain from
higher rates (the forward rises and the strike is discounted harder), puts lose.
**Gotcha**: for short-dated equity options rho is negligible, but for long-dated
options or in high-rate regimes it rivals vega; and with dividend yield there is a
separate "dividend rho" with the opposite sign on the stock leg.
        """,
    ),
}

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
# Tab 4: Theory / About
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
        """
    )
    st.subheader("References")
    st.markdown(
        """
- Black, F. & Scholes, M. (1973). *The Pricing of Options and Corporate
  Liabilities*. Journal of Political Economy 81(3).
- Merton, R. C. (1973). *Theory of Rational Option Pricing*. Bell Journal of
  Economics 4(1).
- Hull, J. C. *Options, Futures, and Other Derivatives* (9th ed.).
- Haug, E. G. *The Complete Guide to Option Pricing Formulas* (2nd ed.).
- Brenner, M. & Subrahmanyam, M. (1988). *A Simple Formula to Compute the
  Implied Standard Deviation*. Financial Analysts Journal 44(5).
        """
    )
    call_leg = bs_price(EuropeanOption(strike=strike, expiry=expiry, kind="call"), market, vol)
    put_leg = bs_price(EuropeanOption(strike=strike, expiry=expiry, kind="put"), market, vol)
    gap = float(parity_gap(call_leg, put_leg, option, market))
    st.caption(
        f"Sanity check, live from the library: put-call parity gap at current inputs = {gap:.2e}"
    )
