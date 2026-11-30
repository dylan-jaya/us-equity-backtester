"""Self-contained HTML tearsheet for a backtest (plotly, works offline)."""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from . import metrics
from .engine import Result

# Palette: categorical slot 1 (blue) for the strategy, slot 2 (orange) for the
# walk-forward result, muted gray for the benchmark reference line.
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#898781"
RED = "#e34948"
INK_MUTED = "#898781"
GRID = "rgba(137,135,129,0.22)"
# Diverging blue <-> red with a neutral gray midpoint (swapped for dark mode in JS).
DIVERGING = [[0, "#c43a3a"], [0.5, "#f0efec"], [1, "#1c5cab"]]
SEQUENTIAL = [[0, "#f0efec"], [0.25, "#cde2fb"], [0.6, "#5598e7"], [1, "#104281"]]


def _layout(fig: go.Figure, title: str, height: int = 380, **kw) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15)),
        height=height,
        margin=dict(l=56, r=16, t=48, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', color=INK_MUTED, size=12),
        legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom", bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font=dict(family="system-ui, sans-serif")),
        **kw,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def _split_line(fig, split_date):
    if split_date is not None:
        fig.add_vline(x=pd.Timestamp(split_date), line=dict(color=INK_MUTED, width=1, dash="dot"))
        fig.add_annotation(x=pd.Timestamp(split_date), y=1, yref="paper", text=" out-of-sample →",
                           showarrow=False, xanchor="left", yanchor="top", font=dict(size=11))


def equity_chart(results: list[tuple[Result, str]], split_date=None) -> go.Figure:
    fig = go.Figure()
    base = results[0][0].equity
    lo, hi = np.inf, 0.0
    for res, color in results:
        eq = res.equity
        if color == ORANGE:
            # A later-starting line begins at the strategy's level on its first
            # day, so the two curves can be compared from there on.
            eq = eq * base.asof(eq.index[0])
        lo, hi = min(lo, eq.min()), max(hi, eq.max())
        fig.add_trace(go.Scatter(
            x=eq.index, y=eq.values, name=res.name, mode="lines",
            line=dict(color=color, width=2 if color != GRAY else 1.5),
            hovertemplate="%{y:.2f}×<extra>" + html.escape(res.name) + "</extra>",
        ))
    _split_line(fig, split_date)
    ticks = [t for t in [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 30, 50, 100] if lo * 0.9 <= t <= hi * 1.1]
    fig.update_yaxes(type="log", title="Growth of $1 (log scale)", tickvals=ticks,
                     ticktext=[f"${t:g}" for t in ticks])
    return _layout(fig, "Equity curve", 420, hovermode="x unified")


def drawdown_chart(results: list[tuple[Result, str]]) -> go.Figure:
    fig = go.Figure()
    for res, color in results:
        dd = metrics.drawdown(res.returns)
        fig.add_trace(go.Scatter(
            x=dd.index, y=dd.values, name=res.name, mode="lines",
            line=dict(color=color, width=1.5),
            fill="tozeroy" if color == BLUE else None,
            fillcolor="rgba(42,120,214,0.15)",
            hovertemplate="%{y:.1%}<extra>" + html.escape(res.name) + "</extra>",
        ))
    fig.update_yaxes(tickformat=".0%", title="Below previous peak")
    return _layout(fig, "Drawdown", 300, hovermode="x unified")


def rolling_sharpe_chart(results: list[tuple[Result, str]], window: int = 252) -> go.Figure:
    fig = go.Figure()
    for res, color in results:
        r = res.returns
        rs = (r.rolling(window).mean() / r.rolling(window).std()) * np.sqrt(252)
        fig.add_trace(go.Scatter(
            x=rs.index, y=rs.values, name=res.name, mode="lines",
            line=dict(color=color, width=1.5),
            hovertemplate="%{y:.2f}<extra>" + html.escape(res.name) + "</extra>",
        ))
    fig.add_hline(y=0, line=dict(color=INK_MUTED, width=1))
    fig.update_yaxes(title="Sharpe, trailing 12 months")
    return _layout(fig, "Rolling 12-month Sharpe ratio", 300, hovermode="x unified")


def monthly_heatmap(res: Result) -> go.Figure:
    monthly = (1 + res.returns).groupby([res.returns.index.year, res.returns.index.month]).prod() - 1
    table = monthly.unstack()
    table.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][: table.shape[1]]
    yearly = (1 + res.returns).groupby(res.returns.index.year).prod() - 1
    lim = float(np.nanpercentile(np.abs(table.values), 95)) or 0.05
    text = table.map(lambda v: "" if pd.isna(v) else f"{v:.1%}")
    fig = go.Figure(go.Heatmap(
        z=table.values, x=list(table.columns), y=[str(y) for y in table.index],
        colorscale=DIVERGING, zmid=0, zmin=-lim, zmax=lim,
        text=text.values, texttemplate="%{text}", textfont=dict(size=10),
        xgap=2, ygap=2, colorbar=dict(tickformat=".0%", thickness=10),
        hovertemplate="%{y} %{x}: %{z:.2%}<extra></extra>",
    ))
    fig.add_trace(go.Heatmap(
        z=yearly.values[:, None], x=["Year"], y=[str(y) for y in yearly.index],
        colorscale=DIVERGING, zmid=0, zmin=-3 * lim, zmax=3 * lim, showscale=False,
        text=[[f"{v:.1%}"] for v in yearly.values], texttemplate="%{text}",
        textfont=dict(size=10), xgap=2, ygap=2,
        hovertemplate="%{y}: %{z:.2%}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", type="category", showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    height = max(260, 22 * len(table) + 80)
    return _layout(fig, "Monthly returns", height)


def positions_heatmap(res: Result) -> go.Figure:
    pos = res.positions.loc[:, (res.positions != 0).any()]
    if pos.empty:
        pos = res.positions
    monthly = pos.resample("ME").mean()
    has_short = (monthly < 0).any().any()
    lim = float(np.abs(monthly.values).max()) or 1.0
    fig = go.Figure(go.Heatmap(
        z=monthly.T.values, x=monthly.index, y=list(monthly.columns),
        colorscale=DIVERGING if has_short else SEQUENTIAL,
        zmid=0 if has_short else None, zmin=-lim if has_short else 0, zmax=lim,
        ygap=2, colorbar=dict(tickformat=".0%", thickness=10),
        hovertemplate="%{y} %{x|%b %Y}: %{z:.0%}<extra></extra>",
    ))
    fig.update_yaxes(showgrid=False, autorange="reversed")
    fig.update_xaxes(showgrid=False)
    return _layout(fig, "Holdings (average weight each month)", max(220, 26 * len(monthly.columns) + 90))


def sensitivity_heatmap(table: pd.DataFrame, metric: str = "Sharpe") -> go.Figure:
    z = table.values.astype(float)
    text = [["" if np.isnan(v) else f"{v:.2f}" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(c) for c in table.columns], y=[str(i) for i in table.index],
        colorscale=SEQUENTIAL, text=text, texttemplate="%{text}", xgap=2, ygap=2,
        colorbar=dict(thickness=10),
        hovertemplate=f"{table.index.name}=%{{y}}, {table.columns.name}=%{{x}}: %{{z:.2f}}<extra></extra>",
    ))
    fig.update_xaxes(title=table.columns.name, type="category", showgrid=False)
    fig.update_yaxes(title=table.index.name, type="category", showgrid=False)
    return _layout(fig, f"Parameter sensitivity: {metric} for each setting (in-sample period)", 360)


def _metrics_table(columns: dict[str, dict]) -> str:
    names = list(next(iter(columns.values())).keys())
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    rows = []
    for n in names:
        cells = "".join(f"<td>{metrics.format_metric(n, col[n])}</td>" for col in columns.values())
        rows.append(f"<tr><th scope='row'>{html.escape(n)}</th>{cells}</tr>")
    return f"<table class='metrics'><thead><tr><th></th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _df_table(df: pd.DataFrame) -> str:
    def fmt(v):
        if isinstance(v, float):
            return f"{v:.2f}"
        return html.escape(str(v))
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in row) + "</tr>" for row in df.itertuples(index=False))
    return f"<table class='plain'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


CSS = """
:root { color-scheme: light; --bg:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e;
  --muted:#898781; --line:#e1e0d9; --ring:rgba(11,11,11,0.10); --accent:#2a78d6; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  color-scheme: dark; --bg:#0d0d0d; --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7;
  --muted:#898781; --line:#2c2c2a; --ring:rgba(255,255,255,0.10); --accent:#3987e5; } }
:root[data-theme="dark"] { color-scheme: dark; --bg:#0d0d0d; --surface:#1a1a19; --ink:#f0efec;
  --ink2:#c3c2b7; --muted:#898781; --line:#2c2c2a; --ring:rgba(255,255,255,0.10); --accent:#3987e5; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1080px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 17px; margin: 32px 0 10px; }
.sub { color: var(--ink2); margin: 0 0 20px; max-width: 72ch; }
.card { background: var(--surface); border: 1px solid var(--ring); border-radius: 10px;
  padding: 12px 14px; margin: 14px 0; overflow-x: auto; }
.tiles { display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 18px 0; }
.tile { background: var(--surface); border:1px solid var(--ring); border-radius:10px; padding: 12px 14px; }
.tile .k { color: var(--ink2); font-size: 13px; }
.tile .v { font-size: 24px; font-weight: 600; font-variant-numeric: tabular-nums; }
.tile .b { color: var(--muted); font-size: 12px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 14px; }
th, td { padding: 6px 10px; text-align: right; border-bottom: 1px solid var(--line); white-space: nowrap; }
thead th { color: var(--ink2); font-weight: 600; font-size: 13px; }
tbody th { text-align: left; font-weight: 500; color: var(--ink2); }
table.plain td:first-child, table.plain td:nth-child(2), table.plain th:first-child, table.plain th:nth-child(2) { text-align:left; }
.notes { color: var(--ink2); font-size: 14px; }
.notes li { margin: 4px 0; }
code { font-size: 13px; }
"""

# Re-theme plotly figures for dark mode (plotly can't read CSS variables).
THEME_JS = """
<script>
(function(){
  function dark(){ var t=document.documentElement.dataset.theme;
    if(t==='dark') return true; if(t==='light') return false;
    return window.matchMedia('(prefers-color-scheme: dark)').matches; }
  function apply(){
    var d=dark(), mid=d?'#383835':'#f0efec', lo=d?'#2c2c2a':'#f0efec';
    document.querySelectorAll('.plotly-graph-div').forEach(function(g){
      (g.data||[]).forEach(function(tr,i){
        if(tr.type!=='heatmap') return;
        var cs=tr.colorscale; if(!Array.isArray(cs)) return;
        var n=cs.map(function(s){return [s[0],s[1]];});
        if(n.length===3) n[1][1]=mid; else n[0][1]=lo;
        Plotly.restyle(g,{colorscale:[n]},[i]);
      });
    });
  }
  window.addEventListener('load', apply);
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', apply);
})();
</script>
"""


def build_report(
    result: Result,
    benchmark: Result,
    title: str,
    description: str,
    out_path: str | Path,
    split_date=None,
    walk_forward: tuple[Result, pd.DataFrame] | None = None,
    sensitivity: pd.DataFrame | None = None,
    notes: list[str] | None = None,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Compare over the same dates.
    bench = benchmark.slice(result.returns.index[0], result.returns.index[-1])
    columns = {"Strategy": metrics.summary(result), "Benchmark": metrics.summary(bench)}
    if split_date is not None:
        sd = pd.Timestamp(split_date)
        columns["Strategy, in-sample"] = metrics.summary(result.slice(None, sd - pd.Timedelta(days=1)))
        columns["Strategy, out-of-sample"] = metrics.summary(result.slice(sd, None))
        columns["Benchmark, out-of-sample"] = metrics.summary(bench.slice(sd, None))
    if walk_forward is not None:
        wf = walk_forward[0]
        columns["Walk-forward (OOS)"] = metrics.summary(wf)
        columns["Benchmark, same period"] = metrics.summary(
            benchmark.slice(wf.returns.index[0], wf.returns.index[-1]))

    s, b = columns["Strategy"], columns["Benchmark"]
    tiles = [("CAGR", "CAGR"), ("Sharpe", "Sharpe"), ("Max drawdown", "Max drawdown"), ("Volatility", "Volatility")]
    tiles_html = "".join(
        f"<div class='tile'><div class='k'>{k}</div><div class='v'>{metrics.format_metric(m, s[m])}</div>"
        f"<div class='b'>benchmark {metrics.format_metric(m, b[m])}</div></div>" for k, m in tiles)

    lines = [(result, BLUE), (bench, GRAY)]
    if walk_forward is not None:
        lines.insert(1, (walk_forward[0], ORANGE))

    figs = [equity_chart(lines, split_date), drawdown_chart(lines),
            rolling_sharpe_chart([(result, BLUE), (bench, GRAY)]),
            monthly_heatmap(result), positions_heatmap(result)]
    if sensitivity is not None:
        figs.append(sensitivity_heatmap(sensitivity))

    config = {"displayModeBar": False, "responsive": True}  # drag to zoom, double-click to reset
    chart_html = []
    for i, f in enumerate(figs):
        chart_html.append("<div class='card'>" + pio.to_html(
            f, full_html=False, include_plotlyjs=(i == 0), config=config) + "</div>")

    period = f"{result.returns.index[0]:%b %Y} – {result.returns.index[-1]:%b %Y}"
    parts = [
        f"<h1>{html.escape(title)}</h1>",
        f"<p class='sub'>{html.escape(description)}<br><span style='color:var(--muted)'>{period} · "
        f"benchmark: {html.escape(benchmark.name)}</span></p>",
        f"<div class='tiles'>{tiles_html}</div>",
        chart_html[0],
        "<h2>Performance</h2>",
        f"<div class='card'>{_metrics_table(columns)}</div>",
        *chart_html[1:],
    ]
    if walk_forward is not None:
        parts += ["<h2>Walk-forward: parameters chosen in each window</h2>",
                  "<p class='sub'>Each row: the best setting on the training window, then its result on the "
                  "following test window, which it never saw. If test scores are far below train scores, "
                  "the in-sample results were mostly luck.</p>",
                  f"<div class='card'>{_df_table(walk_forward[1])}</div>"]
    all_notes = (notes or []) + [
        "Trades happen at the close of the day the signal is computed; positions earn returns from the next day.",
        "Costs are charged on every trade (commission + slippage, in basis points of the amount traded).",
        "Uninvested capital earns 0%, and Sharpe uses a 0% risk-free rate.",
        "Past performance in a backtest is not a forecast. Treat this as research, not investment advice.",
    ]
    parts += ["<h2>Notes</h2>", "<ul class='notes'>" + "".join(f"<li>{html.escape(n)}</li>" for n in all_notes) + "</ul>"]

    doc = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{html.escape(title)}</title><style>{CSS}</style></head>"
        f"<body><main>{''.join(parts)}</main>{THEME_JS}</body></html>"
    )
    out_path.write_text(doc, encoding="utf-8")
    return out_path
