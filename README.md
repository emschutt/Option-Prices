# optpricer

[![CI](https://github.com/emschutt/Option-Prices/actions/workflows/ci.yml/badge.svg)](https://github.com/emschutt/Option-Prices/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Coverage](https://img.shields.io/badge/coverage-%3E90%25-brightgreen)

`optpricer` is a Python options-pricing library built as a quant-research
portfolio project, with production-adjacent engineering standards: a typed,
documented, fully vectorized API; loud input validation (no silent NaNs);
property-based testing against no-arbitrage invariants; and CI on every push.
The core design principle is a strict separation of **instrument** (contract
terms), **market** (spot, rates, dividend yield) and **model** (dynamics), so
that the models added in later phases price the same instruments through the
same API.

Phase 1 shipped the analytic Black-Scholes-Merton core: pricing and Greeks with
continuous dividend yield, no-arbitrage validation helpers, and a robust
implied-volatility solver (Brenner-Subrahmanyam seed, Newton-Raphson on
analytic vega, Brent fallback for the deep-OTM wings). Phase 2 adds the
numerical engines: a Cox-Ross-Rubinstein binomial tree with American exercise
(vectorized backward induction, Richardson smoothing, early-exercise boundary
extraction) and a Monte Carlo engine where the standard error is part of the
answer — antithetic and control variates, pathwise and finite-difference
Greeks under common random numbers, and convergence studies that verify the
theoretical rates. The three methods cross-validate: Greeks computed
analytically, pathwise, and by FD must agree within statistical error, and
that comparison is both a test and a live dashboard table. The Streamlit
dashboard doubles as a teaching tool: every chart is computed by the library,
and every concept gets its formula, hedging interpretation, and a classic
interview gotcha.

## Install

```bash
git clone https://github.com/emschutt/Option-Prices.git
cd Option-Prices
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dashboard,dev]"
```

Extras: `dashboard` (streamlit, plotly), `dev` (pytest, hypothesis, ruff, mypy),
`notebook` (matplotlib, jupyter).

## Quickstart

```python
import numpy as np
from optpricer import EuropeanOption, Market, bs_price, bs_greeks, implied_vol

# Hull's classic example: S=42, K=40, r=10%, sigma=20%, T=0.5
option = EuropeanOption(strike=40.0, expiry=0.5, kind="call")
market = Market(spot=42.0, rate=0.10)
bs_price(option, market, vol=0.20)          # 4.7594...
bs_greeks(option, market, vol=0.20).delta   # 0.7791...

# Vectorized: price a whole chain in one call
chain = EuropeanOption(strike=np.linspace(30, 55, 26), expiry=0.5, kind="call")
prices = bs_price(chain, market, vol=0.20)  # shape (26,)

# Invert a market price back to implied vol
implied_vol(4.7594, option, market)         # 0.2000...

# American put on a CRR tree (Hull ch. 21: converged value ~4.29)
from optpricer import AmericanOption, MCConfig, binomial_price, mc_price
am_put = AmericanOption(strike=50.0, expiry=5 / 12, kind="put")
binomial_price(am_put, Market(spot=50.0, rate=0.10), vol=0.40,
               n_steps=2000, richardson=True)   # 4.2844

# Monte Carlo price arrives with its confidence interval, never bare
result = mc_price(option, market, vol=0.20,
                  config=MCConfig(n_paths=100_000, seed=42,
                                  antithetic=True, control_variate=True))
result.price, result.ci_low, result.ci_high    # 4.7596 in [4.7570, 4.7622]
```

Conventions: time in ACT/365 year fractions; rates and dividend yields
continuously compounded; theta per year (`theta_per_day` helper); vega per unit
of vol. Prices outside no-arbitrage bounds raise `ArbitrageViolationError`.

## Dashboard

```bash
streamlit run dashboard/app.py
```

Six tabs: **Pricing Explorer** (price vs spot with time-decay animation),
**Greeks Lab** (all Greeks vs spot plus a 3D surface over spot × expiry),
**Implied Vol** (watch the Newton iterations converge, with the
Brenner-Subrahmanyam seed annotated), **Trees & American** (convergence with
the even/odd oscillation and Richardson smoothing, early-exercise premium and
boundary), **Monte Carlo Lab** (simulated paths, log-log convergence with
fitted slopes, three-way Greeks agreement with green/red cells, variance
reduction efficiency, and a live common-random-numbers demo), and
**Theory / About**.

![dashboard screenshot placeholder](docs/dashboard_screenshot.png)

The app is a single self-contained module and deploys free on
[Streamlit Community Cloud](https://streamlit.io/cloud) — point it at
`dashboard/app.py`.

## Tests

```bash
pytest            # 131 tests, coverage gate at 90% (currently ~99%)
ruff check src tests dashboard
mypy src/
```

The suite anchors prices to published references (Hull, Haug, McDonald for
Black-Scholes; Hull ch. 21 and the Tangman et al. 2008 / Leisen-Reimer series
for American puts), property-tests no-arbitrage invariants (put-call parity,
convexity in strike, Greek ranges, American >= European) with hypothesis,
round-trips implied vol to 1e-8 including deep-OTM cases that force the Brent
fallback, and requires the three Greek estimators (analytic, pathwise MC,
FD-CRN MC) to agree within statistical error. Monte Carlo results are
bit-reproducible by seed.

## Roadmap

- **Phase 1 (done)** — analytic BSM core, IV solver, dashboard.
- **Phase 2 (this release)** — CRR binomial tree with American exercise and
  exercise-boundary extraction; Monte Carlo with antithetic/control variates,
  pathwise + FD-CRN Greeks, convergence analysis module.
- **Phase 3** — Merton jump-diffusion and Heston; calibration to SPX option
  chains; the vol smile this model can't produce.
- **Phase 4** — exotics (barriers, Asians, lookbacks) priced on the Phase 2/3
  engines.

## References

- Black, F. & Scholes, M. (1973), *The Pricing of Options and Corporate Liabilities*, JPE 81(3).
- Merton, R. C. (1973), *Theory of Rational Option Pricing*, Bell J. Econ. 4(1).
- Cox, J., Ross, S. & Rubinstein, M. (1979), *Option Pricing: A Simplified Approach*, JFE 7(3).
- Glasserman, P., *Monte Carlo Methods in Financial Engineering*, Springer 2004.
- Hull, J. C., *Options, Futures, and Other Derivatives*, 9th ed.
- Haug, E. G., *The Complete Guide to Option Pricing Formulas*, 2nd ed.
- Brenner, M. & Subrahmanyam, M. (1988), *A Simple Formula to Compute the Implied Standard Deviation*, FAJ 44(5).
- Tangman, D., Gopaul, A. & Bhuruth, M. (2008), *A Fast High-Order Finite Difference Algorithm for Pricing American Options*, J. Comput. Appl. Math. 222(1) — American put benchmarks.
