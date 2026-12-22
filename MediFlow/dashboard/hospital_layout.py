"""Top-down 2D hospital layout (Plotly).

Seven department nodes (names from the dataset), directed arrows for the patient-flow graph
(arrow width ~ observed transitions, label = routing probability), and patient dots:

* amber dots under a node  = patients waiting in the queue,
* blue dots inside a node  = patients being served,
* cyan dots on an arrow    = patients walking between departments,
* white dots on exit stubs = patients who just finished their journey.

Node colour = congestion status (queue-based; Critical == dataset definition queue >= 5).
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

import config as C
from simulation.department import status_color, status_name

BG = "#0b1220"
PANEL = "#111c30"
BOX_W, BOX_H = 3.1, 1.9

# Top-down floor plan (x, y) of each department centre.  Positions are keyed by the dataset's
# department names; any department not listed is placed on a fallback grid.
POSITIONS = {
    "CheckPatientType": (3.6, 4.6),
    "Triage": (8.2, 4.6),
    "MedicalRecord4": (8.2, 7.9),
    "MedicalRecord3": (8.2, 1.3),
    "Fill_Information": (12.4, 4.6),
    "MedicalRecord1": (15.6, 7.4),
    "MedicalRecord2": (15.6, 1.8),
}
SHORT = {"CheckPatientType": "Check Patient Type", "Fill_Information": "Fill Information",
         "MedicalRecord1": "Medical Record 1", "MedicalRecord2": "Medical Record 2",
         "MedicalRecord3": "Medical Record 3", "MedicalRecord4": "Medical Record 4", "Triage": "Triage"}


def _centres(defn):
    out = {}
    for i, name in enumerate(defn.names):
        out[i] = POSITIONS.get(name, (2.5 + 3.5 * (i % 5), 1.5 + 3 * (i // 5)))
    return out


def _clip(c1, c2, pad=0.08):
    """Point where the segment c1->c2 leaves the box centred at c1."""
    dx, dy = c2[0] - c1[0], c2[1] - c1[1]
    if dx == 0 and dy == 0:
        return c1
    sx = (BOX_W / 2 + pad) / abs(dx) if dx else np.inf
    sy = (BOX_H / 2 + pad) / abs(dy) if dy else np.inf
    s = min(sx, sy)
    return (c1[0] + dx * s, c1[1] + dy * s)


def _rounded_rect(x0, y0, x1, y1, r=0.25):
    return (f"M {x0 + r},{y0} L {x1 - r},{y0} Q {x1},{y0} {x1},{y0 + r} L {x1},{y1 - r} "
            f"Q {x1},{y1} {x1 - r},{y1} L {x0 + r},{y1} Q {x0},{y1} {x0},{y1 - r} "
            f"L {x0},{y0 + r} Q {x0},{y0} {x0 + r},{y0} Z")


def _jitter(pid, scale=0.12):
    r = np.random.default_rng(pid * 7919 + 13)
    return (r.uniform(-scale, scale), r.uniform(-scale, scale))


def build_hospital_figure(run, height=610):
    sim, defn = run.sim, run.defn
    view = sim.department_view()
    cen = _centres(defn)
    fig = go.Figure()
    shapes, annos = [], []

    # ---------------- arrows between departments ----------------
    edge_geo = {}
    max_cnt = max([e[2] for e in defn.edges()] or [1])
    for (i, j, cnt, p) in defn.edges():
        a, b = _clip(cen[i], cen[j]), _clip(cen[j], cen[i])
        edge_geo[(i, j)] = (a, b)
        annos.append(dict(x=b[0], y=b[1], ax=a[0], ay=a[1], xref="x", yref="y", axref="x", ayref="y",
                          showarrow=True, arrowhead=3, arrowsize=1.1, arrowwidth=1.2 + 3.2 * cnt / max_cnt,
                          arrowcolor="rgba(125,160,210,0.55)", text=""))
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        annos.append(dict(x=mx, y=my, text=f"{p:.0%}", showarrow=False, font=dict(size=10, color="#9fb3d1"),
                          bgcolor="rgba(11,18,32,0.85)", borderpad=1))

    # arrivals stub and exit stubs
    entry = defn.entry_index
    ex, ey = cen[entry]
    a_start, a_end = (ex - BOX_W / 2 - 2.0, ey), (ex - BOX_W / 2 - 0.08, ey)
    annos.append(dict(x=a_end[0], y=a_end[1], ax=a_start[0], ay=a_start[1], xref="x", yref="y", axref="x",
                      ayref="y", showarrow=True, arrowhead=3, arrowwidth=3, arrowcolor="rgba(34,197,94,0.7)", text=""))
    annos.append(dict(x=a_start[0] + 0.1, y=a_start[1] + 0.45, text="<b>ARRIVALS</b>", showarrow=False,
                      font=dict(size=10, color="#22c55e")))
    exit_geo = {}
    for i in range(defn.n):
        if defn.exit_prob[i] > 0.05:
            cx, cy = cen[i]
            s = (cx + BOX_W / 2 + 0.08, cy)
            e = (cx + BOX_W / 2 + 1.0, cy)
            exit_geo[i] = (s, e)
            annos.append(dict(x=e[0], y=e[1], ax=s[0], ay=s[1], xref="x", yref="y", axref="x", ayref="y",
                              showarrow=True, arrowhead=3, arrowwidth=1.5, arrowcolor="rgba(148,163,184,0.45)", text=""))
            annos.append(dict(x=e[0] + 0.05, y=e[1] + 0.32, text="exit", showarrow=False,
                              font=dict(size=9, color="#64748b")))

    # ---------------- department boxes ----------------
    qx, qy, qtxt = [], [], []
    sx, sy = [], []
    for v in view:
        d = v["index"]
        cx, cy = cen[d]
        col = status_color(v["status"])
        x0, y0, x1, y1 = cx - BOX_W / 2, cy - BOX_H / 2, cx + BOX_W / 2, cy + BOX_H / 2
        shapes.append(dict(type="path", path=_rounded_rect(x0, y0, x1, y1), fillcolor=PANEL,
                           line=dict(color=col, width=3.2), layer="below"))
        shapes.append(dict(type="rect", x0=x0 + 0.02, x1=x1 - 0.02, y0=y1 - 0.13, y1=y1 - 0.02,
                           fillcolor=col, line=dict(width=0), layer="below"))
        lvl = status_name(v["status"])
        inb = f" · +{v['inbound']} inbound" if v["inbound"] else ""
        util = f"{v['utilization']:.0%}"
        txt = (f"<b>{SHORT.get(v['name'], v['name'])}</b><br>"
               f"<span style='color:#9fb3d1'>Patients {v['patients']} · Queue {v['queue']}</span><br>"
               f"<span style='color:#9fb3d1'>Staff {v['staff']}/{v['max_staff']} max · idle {v['idle_staff']}{inb}</span><br>"
               f"<span style='color:#9fb3d1'>Util {util} · Cap {v['staff']} concurrent</span><br>"
               f"<b style='color:{col}'>● {lvl.upper()}</b>")
        annos.append(dict(x=cx, y=cy + 0.1, text=txt, showarrow=False, font=dict(size=12, color="#e6edf7"),
                          align="center"))
        # patients in service: blue dots along the bottom strip inside the box
        for k in range(v["in_service"]):
            sx.append(x0 + 0.35 + 0.3 * k)
            sy.append(y0 + 0.2)
        # waiting patients: grid under the box
        shown = min(v["queue"], 24)
        for k in range(shown):
            qx.append(x0 + 0.3 + 0.27 * (k % 11))
            qy.append(y0 - 0.3 - 0.27 * (k // 11))
        if v["queue"] > shown:
            annos.append(dict(x=x1 - 0.2, y=y0 - 0.3, text=f"+{v['queue'] - shown}", showarrow=False,
                              font=dict(size=10, color="#f59e0b")))

    fig.add_trace(go.Scatter(x=qx, y=qy, mode="markers", name="Waiting",
                             marker=dict(size=9, color="#f59e0b", line=dict(width=0.5, color="#0b1220")),
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=sx, y=sy, mode="markers", name="In service",
                             marker=dict(size=10, color="#38bdf8", symbol="diamond",
                                         line=dict(width=0.5, color="#0b1220")), hoverinfo="skip"))

    # ---------------- moving patients ----------------
    tx, ty = [], []
    for pid, s, d, f in sim.transit_view():
        if (s, d) in edge_geo:
            (ax, ay), (bx, by) = edge_geo[(s, d)]
            jx, jy = _jitter(pid)
            tx.append(ax + (bx - ax) * f + jx)
            ty.append(ay + (by - ay) * f + jy)
    fig.add_trace(go.Scatter(x=tx, y=ty, mode="markers", name="Walking between desks",
                             marker=dict(size=9, color="#22d3ee", line=dict(width=0.6, color="#ffffff")),
                             hoverinfo="skip"))
    ox, oy = [], []
    for pid, d, f in sim.departure_view():
        if d in exit_geo:
            (ax, ay), (bx, by) = exit_geo[d]
            ox.append(ax + (bx - ax) * f)
            oy.append(ay + _jitter(pid, 0.08)[1])
    # new arrivals walking in
    for k, ta in enumerate(sim.recent_arrival_times(entry, 1.5)):
        f = min(max((sim.clock - ta) / 1.5, 0), 1)
        ox.append(a_start[0] + (a_end[0] - a_start[0]) * f)
        oy.append(a_start[1] + _jitter(k + int(ta), 0.08)[1])
    fig.add_trace(go.Scatter(x=ox, y=oy, mode="markers", name="Arriving / leaving",
                             marker=dict(size=8, color="#f8fafc", line=dict(width=0.5, color="#22c55e")),
                             hoverinfo="skip"))

    fig.update_layout(
        shapes=shapes, annotations=annos, height=height, margin=dict(l=4, r=4, t=4, b=4),
        paper_bgcolor=BG, plot_bgcolor=BG, showlegend=True,
        legend=dict(orientation="h", y=-0.02, x=0.5, xanchor="center", font=dict(color="#9fb3d1", size=11)),
        xaxis=dict(range=[-1.6, 18.4], visible=False, fixedrange=True),
        yaxis=dict(range=[-1.7, 9.4], visible=False, fixedrange=True, scaleanchor="x", scaleratio=1),
        uirevision="hospital", transition=dict(duration=0))
    return fig


def status_legend_html():
    chips = "".join(f"<span class='mf-chip' style='border-color:{c};color:{c}'>● {n} "
                    f"<small>{'queue ' + (str(q) if k == len(C.STATUS_LEVELS) - 1 else str(q) + '+')}</small></span>"
                    for k, (n, q, c) in enumerate(C.STATUS_LEVELS))
    return f"<div class='mf-legend'>{chips}</div>"
