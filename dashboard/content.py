"""Theory text for the dashboard expanders (no math computed here)."""

# (latex, markdown) per Greek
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

BACKWARD_INDUCTION = """
Build a lattice of future spot prices (each step: up by $u$, down by $d = 1/u$),
then walk *backwards from expiry*. At the final slice the option is worth its
payoff. One step earlier, its continuation value is the discounted risk-neutral
average of the two successors,
$V = e^{-r\\Delta t}\\,[\\,p V_{up} + (1-p) V_{down}\\,]$. For an American option,
compare that continuation value with immediate exercise and keep the larger —
that single `max` is the entire difference between European and American pricing.
The risk-neutral probability $p$ is *not* a forecast: it is the unique weight that
makes the one-step tree arbitrage-free.
"""

AMERICAN_CALL_CLASSIC = """
**The interview classic**: an American call on a non-dividend stock is never
exercised early, so it equals the European call. Two ways to see it: (1) the
call's value strictly exceeds $S - K$ before expiry because
$C \\geq S - Ke^{-rT} > S - K$ (interest on the strike); exercising throws away
the remaining time value. (2) Selling the call always beats exercising it.
The moment a dividend yield appears, waiting has a cost — the stock leaks value
you only capture by holding shares — and early exercise (just before the leak
outweighs interest-on-strike plus optionality) becomes rational. Try it: set
$q > r$ in the sidebar and watch a boundary appear for the call.
"""

BOUNDARY_MEANING = """
The boundary is the *decision rule* the holder of an American option carries:
at each moment, if spot crosses it (below for a put, above for a
dividend-paying call), stop waiting and exercise now. For a put the boundary
rises toward the strike as expiry nears — with less optionality left to
protect, a smaller discount to the strike already justifies taking $K - S$
immediately. The premium of the American over the European option is exactly
the value of holding this stopping rule instead of being forced to wait.
"""

WHY_SQRT_N = """
A Monte Carlo price is a sample mean of i.i.d. discounted payoffs, so the
central limit theorem gives it a standard error of
$\\sigma_{payoff} / \\sqrt{N}$: **each extra digit of accuracy costs 100x the
paths**. That is why variance reduction matters — it attacks
$\\sigma_{payoff}$ instead of $N$. The log-log chart above should show all
methods marching down the same $-1/2$ slope, just with different intercepts;
a control variate that shifts the line down by 4x in SE is worth a 16x
increase in paths, for a few percent more compute.
"""

ANTITHETIC_AND_CONTROL = """
**Antithetic variates**: for every draw $W$, also evaluate $-W$. Payoff halves
that move oppositely partially cancel, so their *pair average* is less noisy
than two independent paths. The standard error must then be computed over pair
averages — the two legs are correlated, and pretending they are independent
would understate the error. **Control variate**: the discounted terminal stock
$e^{-rT}S_T$ has a *known* expectation ($S_0 e^{-qT}$: the martingale
property). Simulate it alongside the payoff, observe how far it lands from its
known mean, and subtract $\\beta$ times that error from the payoff estimate.
With the variance-optimal $\\beta = \\mathrm{Cov}(X,C)/\\mathrm{Var}(C)$, the
control absorbs the part of the noise correlated with the stock itself —
dramatic for ITM options whose payoff is nearly linear in $S_T$.
"""

WHY_CRN = """
A finite-difference Greek is the difference of two *estimates*. With
independent seeds, $\\mathrm{Var}(\\hat V_{up} - \\hat V_{dn}) =
\\mathrm{Var}(\\hat V_{up}) + \\mathrm{Var}(\\hat V_{dn})$, and dividing by the
tiny bump $2h$ multiplies the noise by $1/h$ — shrinking the bump to reduce
bias *explodes* the variance. With **common random numbers** the same paths
feed both scenarios; the difference is taken path by path, the shared noise
cancels, and only the effect of the bump itself remains. Flip the toggle above
to watch the standard error blow up with independent seeds — same estimator,
same path budget, orders of magnitude worse.
"""
