"""GNN prediction views.

Only quantities the trained model really produces are shown: a per-department congestion score,
the frozen decision threshold and the resulting class for the fixed 15-minute horizon.  Current
(observed) queue/utilisation are shown next to it, clearly labelled as observed - they are *not*
forecasts.  The model has no queue-length / utilisation / patient-load output and no confidence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import config as C
from dashboard.alerts import fmt_clock
from dashboard.hospital_layout import BG, PANEL, SHORT

GRID = "rgba(148,163,184,0.15)"
TXT = "#cbd5e1"


def risk_label(score, threshold, warn=C.WARN_SCORE):
    if score >= threshold:
        return "Congestion predicted", "#ef4444"
    if score >= warn:
        return "Elevated risk", "#f97316"
    return "Low risk", "#22c55e"


def _layout(fig, title=None, height=330):
    fig.update_layout(title=dict(text=title, font=dict(size=14, color="#e6edf7")) if title else None,
                      height=height, paper_bgcolor=BG, plot_bgcolor=PANEL, font=dict(color=TXT, size=12),
                      margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                      xaxis=dict(gridcolor=GRID), yaxis=dict(gridcolor=GRID),
                      legend=dict(orientation="h", y=1.12, font=dict(size=11)))
    return fig


def score_bar_figure(pred, names, warn=C.WARN_SCORE):
    labels = [SHORT.get(n, n) for n in names]
    cols = [risk_label(s, pred.threshold, warn)[1] for s in pred.scores]
    fig = go.Figure(go.Bar(x=labels, y=pred.scores, marker_color=cols,
                           text=[f"{s:.2f}" for s in pred.scores], textposition="outside"))
    fig.add_hline(y=pred.threshold, line_dash="dash", line_color="#ef4444",
                  annotation_text=f"decision threshold {pred.threshold:.2f}", annotation_font_color="#ef4444")
    fig.add_hline(y=warn, line_dash="dot", line_color="#f97316",
                  annotation_text=f"early-warning {warn:.2f}", annotation_position="bottom right",
                  annotation_font_color="#f97316")
    fig.update_yaxes(range=[0, 1.12], title="GNN congestion score")
    return _layout(fig, f"GNN congestion score - queue >= {C.CONGESTION_QUEUE} in {pred.horizon_min} min "
                        f"(forecast for {fmt_clock(pred.time_min + pred.horizon_min)})")


def score_history_figure(history, names, threshold):
    t = [h["t"] for h in history]
    fig = go.Figure()
    palette = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#f472b6", "#fb7185", "#22d3ee"]
    for i, n in enumerate(names):
        y = [h["score"][i] for h in history]
        fig.add_trace(go.Scatter(x=[fmt_clock(x) for x in t], y=y, mode="lines", name=SHORT.get(n, n),
                                 line=dict(width=1.6, color=palette[i % len(palette)])))
    fig.add_hline(y=threshold, line_dash="dash", line_color="#ef4444")
    fig.update_yaxes(range=[0, 1.02], title="score")
    return _layout(fig, "GNN score over the simulated day", 300)


def prediction_table(run):
    """Observed state now + GNN output for each department."""
    pred, sim = run.prediction, run.sim
    rows = []
    for v in sim.department_view():
        i = v["index"]
        row = {"Department": SHORT.get(v["name"], v["name"]), "Queue now": v["queue"],
               "Utilisation now": f"{v['utilization']:.0%}", "Staff now": v["staff"]}
        if pred is not None:
            lab, _ = risk_label(pred.scores[i], pred.threshold)
            row.update({"GNN score": round(float(pred.scores[i]), 3),
                        f"Congested in {pred.horizon_min} min?": "YES" if pred.flags[i] else "no",
                        "Assessment": lab})
        rows.append(row)
    return pd.DataFrame(rows)


def audit_table(run):
    names = run.defn.names
    a = run.audit
    rows = []
    for i, n in enumerate(names):
        tp, fp, fn, tn = a[i]
        rows.append({"Department": SHORT.get(n, n), "Correct alarms (TP)": int(tp), "False alarms (FP)": int(fp),
                     "Missed (FN)": int(fn), "Correct clear (TN)": int(tn)})
    tp, fp, fn, tn = a.sum(axis=0)
    rows.append({"Department": "ALL", "Correct alarms (TP)": int(tp), "False alarms (FP)": int(fp),
                 "Missed (FN)": int(fn), "Correct clear (TN)": int(tn)})
    return pd.DataFrame(rows)


def adjacency_figure(bundle):
    labels = [SHORT.get(n, n) for n in bundle.node_order]
    fig = go.Figure(go.Heatmap(z=bundle.adjacency, x=labels, y=labels, colorscale="Blues",
                               text=np.round(bundle.adjacency, 2), texttemplate="%{text}", showscale=False))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, "Graph used by the GNN (normalised adjacency incl. self-loops)", 330)


def model_card_html(bundle):
    d = bundle.describe()
    rows = [("Framework", d["framework"]), ("Architecture", d["architecture"] + f" (hidden {d['hidden']}, {d['parameters']:,} parameters)"),
            ("Weights", f"{d['weights']} (frozen, validation-AP {d['validation_AP']:.4f})"),
            ("Input", f"{len(d['input_features'])} features x {len(d['nodes'])} departments"),
            ("Target", d["target"]), ("Output", d["output"]),
            ("Decision threshold", f"{d['threshold']:.4f} (max validation F1)"),
            ("Horizon", f"{bundle.forecast_minutes} min - fixed by training; not adjustable")]
    body = "".join(f"<tr><td class='k'>{k}</td><td>{v}</td></tr>" for k, v in rows)
    return f"<table class='mf-table'>{body}</table>"
