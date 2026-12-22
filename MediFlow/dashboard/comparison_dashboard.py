"""Normal vs AI-assisted comparison views (business impact)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.alerts import fmt_clock
from dashboard.hospital_layout import BG, PANEL, SHORT
from dashboard.prediction_dashboard import GRID, TXT, _layout

COL = {"normal": "#94a3b8", "ai": "#22d3ee", "reactive": "#f59e0b"}
LABEL = {"normal": "Mode A · Normal", "ai": "Mode B · AI-assisted (GNN)", "reactive": "Control · reactive rule"}


def _mean_ci(series):
    x = np.asarray(series, float)
    if len(x) < 2:
        return float(x.mean()), 0.0
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def kpi_cards_html(summary: pd.DataFrame, scenario: str, comparison="normal_vs_ai", policy=None):
    s = summary[(summary.scenario == scenario) & (summary.comparison == comparison)]
    if policy is not None:
        s = s[s.policy == policy]
    cards = []
    order = ["avg_wait_per_visit_min", "avg_queue_per_dept", "utilization", "throughput_per_hour",
             "congestion_incidents", "critical_dept_minutes"]
    for m in order:
        r = s[s.metric == m]
        if r.empty:
            continue
        r = r.iloc[0]
        ch = r.change_pct
        if np.isnan(ch):
            txt, cls = "n/a", "neu"
        else:
            if m == "utilization":
                txt, cls = f"{ch:+.1f} pp", "neu"
            else:
                good = ch > 0 if m not in ("throughput_per_hour",) else ch > 0
                txt = f"{ch:+.1f}%"
                cls = "good" if good and abs(ch) > 0.05 else ("bad" if (not good) and abs(ch) > 0.05 else "neu")
            if m in ("avg_wait_per_visit_min", "avg_queue_per_dept", "congestion_incidents", "critical_dept_minutes"):
                txt = f"{ch:+.1f}% " + ("reduction" if ch >= 0 else "increase")
        fmt = (lambda v: f"{v:.1%}") if m == "utilization" else (lambda v: f"{v:,.2f}")
        cards.append(f"<div class='mf-kpi {cls}'><div class='l'>{r.label}</div>"
                     f"<div class='v'>{txt}</div><div class='s'>{fmt(r.baseline_mean)} → {fmt(r.treatment_mean)}"
                     f"<br>95% CI {r.ci_low:+.1f} to {r.ci_high:+.1f} · better in {r.wins}/{r.n_seeds}</div></div>")
    return "<div class='mf-kpis'>" + "".join(cards) + "</div>"


def metric_bar(runs, scenario, metric, title, modes=("normal", "ai", "reactive"), fmt=",.2f", scale=1.0):
    g = runs[runs.scenario == scenario]
    fig = go.Figure()
    for m in modes:
        v, e = _mean_ci(g[g["mode"] == m][metric] * scale)
        fig.add_trace(go.Bar(x=[LABEL[m]], y=[v], error_y=dict(type="data", array=[e], color="#e2e8f0"),
                             marker_color=COL[m], text=[format(v, fmt)], textposition="outside",
                             name=LABEL[m], showlegend=False))
    fig.update_yaxes(rangemode="tozero")
    return _layout(fig, title + "  (mean ± 95% CI over seeds)", 300)


def dept_bar(dept, scenario, value, title, modes=("normal", "ai"), scale=1.0, fmt=".2f"):
    g = dept[dept.scenario == scenario]
    fig = go.Figure()
    for m in modes:
        a = g[g["mode"] == m].groupby("department")[value].mean() * scale
        fig.add_trace(go.Bar(x=[SHORT.get(i, i) for i in a.index], y=a.values, name=LABEL[m], marker_color=COL[m]))
    fig.update_layout(barmode="group")
    return _layout(fig, title, 320)


def timeseries_compare(histories: dict, title="Total queue length over the day"):
    fig = go.Figure()
    for m, h in histories.items():
        fig.add_trace(go.Scatter(x=[fmt_clock(x["t"]) for x in h], y=[sum(x["queue"]) for x in h],
                                 mode="lines", name=LABEL[m], line=dict(color=COL[m], width=2)))
    fig.update_yaxes(title="patients waiting (all departments)")
    return _layout(fig, title, 300)


def staffing_timeline(history, names, title="Staff per department over time (AI-assisted)"):
    fig = go.Figure()
    palette = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#f472b6", "#fb7185", "#22d3ee"]
    x = [fmt_clock(h["t"]) for h in history]
    for i, n in enumerate(names):
        fig.add_trace(go.Scatter(x=x, y=[h["staff"][i] for h in history], name=SHORT.get(n, n), mode="lines",
                                 line=dict(shape="hv", width=2, color=palette[i % len(palette)])))
    fig.update_yaxes(title="staff at desk", dtick=1)
    return _layout(fig, title, 300)


def summary_table(summary: pd.DataFrame, scenario, comparison, policy=None) -> pd.DataFrame:
    s = summary[(summary.scenario == scenario) & (summary.comparison == comparison)]
    if policy is not None:
        s = s[s.policy == policy]
    rows = []
    for _, r in s.iterrows():
        rows.append({"Metric": r.label, "Normal (A)": round(r.baseline_mean, 3), "Treatment (B)": round(r.treatment_mean, 3),
                     "Change": f"{r.change_pct:+.1f} {r.unit}", "95% CI": f"{r.ci_low:+.1f} to {r.ci_high:+.1f}",
                     "B better / worse (seeds)": f"{r.wins} / {r.losses}"})
    return pd.DataFrame(rows)
