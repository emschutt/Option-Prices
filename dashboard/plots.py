"""Plotly figure builders for the optpricer dashboard.

Every number plotted here comes from the ``optpricer`` library -- these
helpers only arrange library outputs into figures, they never re-implement
pricing math.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from optpricer import EuropeanOption, IVResult, Market, bs_greeks, bs_price, no_arb_bounds

TEMPLATE = "plotly_white"
ACCENT = "#636efa"
PAYOFF_COLOR = "#00cc96"
MARKER_COLOR = "#ef553b"

GREEK_ORDER = ["delta", "gamma", "vega", "theta", "rho"]


def spot_grid_around(strike: float, spot: float, n: int = 201) -> np.ndarray:
    """Spot grid spanning comfortably around both strike and current spot."""
    center = max(strike, spot)
    lo = 0.4 * min(strike, spot)
    hi = 1.6 * center
    return np.linspace(lo, hi, n)


def price_vs_spot_figure(
    kind: str,
    strike: float,
    expiry: float,
    rate: float,
    div_yield: float,
    vol: float,
    spot: float,
    decay_fractions: tuple[float, ...] = (),
) -> go.Figure:
    """Price vs spot, overlaid with intrinsic value / payoff at expiry.

    ``decay_fractions`` adds faded curves at ``f * expiry`` to visualize
    time-value decay (a "fan" toward the payoff).
    """
    grid = spot_grid_around(strike, spot)
    market_grid = Market(spot=grid, rate=rate, div_yield=div_yield)

    fig = go.Figure()
    # Payoff at expiry == intrinsic value, straight from the library (T=0).
    intrinsic = bs_price(EuropeanOption(strike=strike, expiry=0.0, kind=kind), market_grid, vol)
    fig.add_trace(
        go.Scatter(
            x=grid, y=intrinsic, name="Payoff at expiry (intrinsic)",
            line={"color": PAYOFF_COLOR, "dash": "dash"},
        )
    )
    for frac in decay_fractions:
        t = frac * expiry
        if t <= 0:
            continue
        prices = bs_price(EuropeanOption(strike=strike, expiry=t, kind=kind), market_grid, vol)
        fig.add_trace(
            go.Scatter(
                x=grid, y=prices, name=f"T = {t:.2f}y",
                line={"color": ACCENT, "width": 1}, opacity=0.25 + 0.4 * frac,
                showlegend=False, hoverinfo="skip",
            )
        )
    if expiry > 0:
        option = EuropeanOption(strike=strike, expiry=expiry, kind=kind)
        prices = bs_price(option, market_grid, vol)
        fig.add_trace(
            go.Scatter(x=grid, y=prices, name=f"BS price (T = {expiry:.2f}y)",
                       line={"color": ACCENT, "width": 3})
        )
        current = bs_price(option, Market(spot=spot, rate=rate, div_yield=div_yield), vol)
        fig.add_trace(
            go.Scatter(
                x=[spot], y=[current], mode="markers", name="Current",
                marker={"color": MARKER_COLOR, "size": 11, "symbol": "diamond"},
            )
        )
    fig.update_layout(
        template=TEMPLATE, height=480,
        xaxis_title="Spot", yaxis_title="Option value",
        legend={"orientation": "h", "y": 1.08},
        margin={"t": 40, "b": 40},
    )
    return fig


def greeks_grid_figure(
    kind: str, strike: float, expiry: float, rate: float, div_yield: float, vol: float, spot: float
) -> go.Figure:
    """2x3 grid: five Greeks plus price, vs spot, with the current point marked."""
    grid = spot_grid_around(strike, spot)
    market_grid = Market(spot=grid, rate=rate, div_yield=div_yield)
    market_now = Market(spot=spot, rate=rate, div_yield=div_yield)
    option = EuropeanOption(strike=strike, expiry=expiry, kind=kind)

    curves = dict(bs_greeks(option, market_grid, vol).as_dict())
    curves["price"] = bs_price(option, market_grid, vol)
    points = dict(bs_greeks(option, market_now, vol).as_dict())
    points["price"] = bs_price(option, market_now, vol)

    names = [*GREEK_ORDER, "price"]
    fig = make_subplots(rows=2, cols=3, subplot_titles=[n.capitalize() for n in names])
    for i, name in enumerate(names):
        row, col = divmod(i, 3)
        fig.add_trace(
            go.Scatter(x=grid, y=np.asarray(curves[name]), name=name,
                       line={"color": ACCENT}, showlegend=False),
            row=row + 1, col=col + 1,
        )
        fig.add_trace(
            go.Scatter(x=[spot], y=[float(points[name])], mode="markers",
                       marker={"color": MARKER_COLOR, "size": 9, "symbol": "diamond"},
                       showlegend=False, hovertemplate=f"{name}: %{{y:.4f}}<extra></extra>"),
            row=row + 1, col=col + 1,
        )
    fig.update_layout(template=TEMPLATE, height=620, margin={"t": 50, "b": 30})
    return fig


def greek_surface_figure(
    greek: str, kind: str, strike: float, rate: float, div_yield: float, vol: float, spot: float
) -> go.Figure:
    """3D surface of one Greek over (spot, time-to-expiry)."""
    spots = spot_grid_around(strike, spot, n=60)
    expiries = np.linspace(0.02, 2.0, 60)
    spot_mesh = spots.reshape(1, -1)
    expiry_mesh = expiries.reshape(-1, 1)
    option = EuropeanOption(strike=strike, expiry=expiry_mesh, kind=kind)
    market = Market(spot=spot_mesh, rate=rate, div_yield=div_yield)
    surface = np.asarray(bs_greeks(option, market, vol).as_dict()[greek])
    fig = go.Figure(
        go.Surface(x=spots, y=expiries, z=surface, colorscale="Viridis",
                   colorbar={"title": greek.capitalize()})
    )
    fig.update_layout(
        template=TEMPLATE, height=560,
        scene={
            "xaxis_title": "Spot",
            "yaxis_title": "Time to expiry (y)",
            "zaxis_title": greek.capitalize(),
        },
        margin={"t": 30, "b": 30},
    )
    return fig


def tree_convergence_figure(df: pd.DataFrame) -> go.Figure:
    """Tree price vs n_steps: raw oscillation, Richardson series, reference line."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=df["n_steps"], y=df["price"], name="CRR price",
                   mode="lines+markers", line={"color": ACCENT, "width": 1.5},
                   marker={"size": 5})
    )
    fig.add_trace(
        go.Scatter(x=df["n_steps"], y=df["richardson_price"], name="Richardson (n, n+1 avg)",
                   mode="lines+markers", line={"color": PAYOFF_COLOR, "width": 1.5},
                   marker={"size": 5})
    )
    fig.add_hline(y=float(df["reference"].iloc[0]), line={"color": "gray", "dash": "dot"},
                  annotation_text="reference")
    fig.update_layout(
        template=TEMPLATE, height=440,
        xaxis_title="Tree steps n", yaxis_title="Price",
        legend={"orientation": "h", "y": 1.1}, margin={"t": 40, "b": 40},
    )
    return fig


def exercise_boundary_figure(
    times: np.ndarray, boundary: np.ndarray, strike: float, kind: str
) -> go.Figure:
    """Early-exercise boundary over calendar time, with hold/exercise shading."""
    fig = go.Figure()
    defined = ~np.isnan(boundary)
    fig.add_trace(
        go.Scatter(x=times[defined], y=boundary[defined], name="exercise boundary",
                   mode="lines", line={"color": MARKER_COLOR, "width": 2.5})
    )
    fig.add_hline(y=strike, line={"color": "gray", "dash": "dot"}, annotation_text="strike K")
    region = "below the line: exercise" if kind == "put" else "above the line: exercise"
    fig.update_layout(
        template=TEMPLATE, height=440,
        xaxis_title="Time from today (years)", yaxis_title="Critical spot",
        title=f"American {kind}: {region}, other side: hold",
        legend={"orientation": "h", "y": 1.1}, margin={"t": 60, "b": 40},
    )
    return fig


def mc_paths_figure(paths: np.ndarray, strike: float, expiry: float) -> go.Figure:
    """A fan of simulated GBM paths with the terminal distribution on the margin."""
    n_show = min(100, paths.shape[0])
    times = np.linspace(0.0, expiry, paths.shape[1])
    fig = make_subplots(
        rows=1, cols=2, column_widths=[0.78, 0.22], shared_yaxes=True,
        horizontal_spacing=0.02,
    )
    for i in range(n_show):
        fig.add_trace(
            go.Scatter(x=times, y=paths[i], mode="lines",
                       line={"color": ACCENT, "width": 0.7}, opacity=0.25,
                       showlegend=False, hoverinfo="skip"),
            row=1, col=1,
        )
    fig.add_trace(
        go.Histogram(y=paths[:, -1], nbinsy=60, marker={"color": ACCENT},
                     opacity=0.75, showlegend=False, name="terminal"),
        row=1, col=2,
    )
    fig.add_hline(y=strike, line={"color": MARKER_COLOR, "dash": "dash"},
                  annotation_text="strike K", row=1, col=1)
    fig.add_hline(y=strike, line={"color": MARKER_COLOR, "dash": "dash"}, row=1, col=2)
    fig.update_xaxes(title_text="Time (years)", row=1, col=1)
    fig.update_xaxes(title_text="count", row=1, col=2)
    fig.update_yaxes(title_text="Spot", row=1, col=1)
    fig.update_layout(template=TEMPLATE, height=460, margin={"t": 30, "b": 40})
    return fig


def mc_convergence_figure(df: pd.DataFrame) -> go.Figure:
    """Log-log standard error vs paths per method, with the -1/2 slope guide."""
    fig = go.Figure()
    colors = {"plain": ACCENT, "antithetic": "#ab63fa",
              "control variate": PAYOFF_COLOR, "both": MARKER_COLOR}
    for method, group in df.groupby("method", sort=False):
        fig.add_trace(
            go.Scatter(x=group["n_paths"], y=group["std_error"], name=method,
                       mode="lines+markers",
                       line={"color": colors.get(str(method), "gray")})
        )
    # theoretical N^{-1/2} guide anchored on the first plain point
    plain = df[df["method"] == "plain"]
    anchor = plain if len(plain) else df
    n0 = float(anchor["n_paths"].iloc[0])
    se0 = float(anchor["std_error"].iloc[0])
    ns = np.array(sorted(df["n_paths"].unique()), dtype=float)
    fig.add_trace(
        go.Scatter(x=ns, y=se0 * np.sqrt(n0 / ns), name="slope -1/2 guide",
                   mode="lines", line={"color": "gray", "dash": "dot"})
    )
    fig.update_layout(
        template=TEMPLATE, height=460,
        xaxis={"type": "log", "title": "Paths N"},
        yaxis={"type": "log", "title": "Standard error"},
        legend={"orientation": "h", "y": 1.12}, margin={"t": 40, "b": 40},
    )
    return fig


def iv_convergence_figure(
    result: IVResult, target_price: float, option: EuropeanOption, market: Market
) -> go.Figure:
    """Price-vs-vol curve with the solver's evaluation path annotated."""
    path_vols = [v for v, _ in result.path]
    vol_hi = max(result.vol * 2.5, max(path_vols) * 1.1, 0.5)
    vol_axis = np.linspace(1e-4, min(vol_hi, 5.0), 300)
    curve = [float(bs_price(option, market, v)) for v in vol_axis]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=vol_axis, y=curve, name="BS price(σ)", line={"color": ACCENT, "width": 2})
    )
    fig.add_hline(y=target_price, line={"color": "gray", "dash": "dot"},
                  annotation_text="target price")
    # Newton/Brent evaluation path
    fig.add_trace(
        go.Scatter(
            x=[v for v, _ in result.path],
            y=[p for _, p in result.path],
            mode="markers+lines", name=f"solver path ({result.method})",
            line={"color": MARKER_COLOR, "width": 1, "dash": "dot"},
            marker={"size": 8, "symbol": "circle-open", "color": MARKER_COLOR},
            text=[f"iter {i}" for i in range(len(result.path))],
        )
    )
    seed_price = float(bs_price(option, market, result.seed))
    fig.add_trace(
        go.Scatter(x=[result.seed], y=[seed_price], mode="markers+text", name="B-S seed",
                   text=["seed"], textposition="top center",
                   marker={"size": 12, "symbol": "star", "color": "#ab63fa"})
    )
    fig.add_trace(
        go.Scatter(x=[result.vol], y=[target_price], mode="markers", name="solution",
                   marker={"size": 13, "symbol": "diamond", "color": PAYOFF_COLOR})
    )
    lower, upper = no_arb_bounds(option, market)
    fig.update_layout(
        template=TEMPLATE, height=500,
        xaxis_title="Volatility σ", yaxis_title="Option price",
        legend={"orientation": "h", "y": 1.1},
        title=f"no-arbitrage bounds on price: [{lower:.4f}, {upper:.4f}]",
        margin={"t": 60, "b": 40},
    )
    return fig
