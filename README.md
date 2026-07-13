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

Phase 1 ships the analytic Black-Scholes-Merton core: pricing and Greeks with
continuous dividend yield, no-arbitrage validation helpers, and a robust
implied-volatility solver (Brenner-Subrahmanyam seed, Newton-Raphson on
analytic vega, Brent fallback for the deep-OTM wings). It comes with an
interactive Streamlit dashboard that doubles as a teaching tool: every chart is
computed by the library, and every Greek gets its formula, hedging
interpretation, and a classic interview gotcha.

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
```

Conventions: time in ACT/365 year fractions; rates and dividend yields
continuously compounded; theta per year (`theta_per_day` helper); vega per unit
of vol. Prices outside no-arbitrage bounds raise `ArbitrageViolationError`.

## Dashboard

```bash
streamlit run dashboard/app.py
```

Four tabs: **Pricing Explorer** (price vs spot with time-decay animation),
**Greeks Lab** (all Greeks vs spot plus a 3D surface over spot × expiry),
**Implied Vol** (watch the Newton iterations converge, with the
Brenner-Subrahmanyam seed annotated), and **Theory / About**.

![dashboard screenshot placeholder](docs/dashboard_screenshot.png)

The app is a single self-contained module and deploys free on
[Streamlit Community Cloud](https://streamlit.io/cloud) — point it at
`dashboard/app.py`.

## Tests

```bash
pytest            # 65 tests, coverage gate at 90% (currently ~99%)
ruff check src tests dashboard
mypy src/
```

The suite anchors prices to published references (Hull, Haug, McDonald),
property-tests no-arbitrage invariants (put-call parity, convexity in strike,
Greek ranges) with hypothesis, and round-trips implied vol to 1e-8 including
deep-OTM cases that force the Brent fallback.

## Roadmap

- **Phase 1 (this release)** — analytic BSM core, IV solver, dashboard.
- **Phase 2** — binomial/trinomial trees and Monte Carlo engines (American
  exercise, variance reduction), same instrument/market/model API.
- **Phase 3** — Merton jump-diffusion and Heston; calibration to SPX option
  chains; the vol smile this model can't produce.
- **Phase 4** — exotics (barriers, Asians, lookbacks) priced on the Phase 2/3
  engines.

## References

- Black, F. & Scholes, M. (1973), *The Pricing of Options and Corporate Liabilities*, JPE 81(3).
- Merton, R. C. (1973), *Theory of Rational Option Pricing*, Bell J. Econ. 4(1).
- Hull, J. C., *Options, Futures, and Other Derivatives*, 9th ed.
- Haug, E. G., *The Complete Guide to Option Pricing Formulas*, 2nd ed.
- Brenner, M. & Subrahmanyam, M. (1988), *A Simple Formula to Compute the Implied Standard Deviation*, FAJ 44(5).
