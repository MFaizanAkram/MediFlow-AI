"""Predictive congestion alerts.

Every alert is computed from (a) the live simulation state or (b) the trained GNN's
output - never randomly.  Alert kinds:

==================== ============ =========================================================
kind                 severity     trigger
==================== ============ =========================================================
GNN_PREDICTED        CRITICAL     GNN score >= frozen decision threshold (queue >= 5 in 15 min)
GNN_EARLY_WARNING    WARNING      warn-score <= GNN score < threshold
CURRENT_CRITICAL     CRITICAL     queue >= 5 right now (dataset definition of congestion)
NEAR_CAPACITY        WARNING      all staff busy, patients waiting, utilisation >= threshold
QUEUE_GROWTH         WARNING      queue grew by >= N patients within the last 15 minutes
DOWNSTREAM_RISK      WARNING      congested upstream department routes >= p of its patients here
                                  and this department is already busy / elevated risk
==================== ============ =========================================================

Without the GNN (Normal mode) only the observed-state alerts are produced.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import config as C


@dataclass
class AlertConfig:
    warn_score: float = C.WARN_SCORE
    utilization_threshold: float = C.UTILISATION_ALERT
    queue_growth: int = C.QUEUE_GROWTH_ALERT
    downstream_min_prob: float = 0.20
    downstream_util: float = 0.70
    use_predictions: bool = True


@dataclass
class Alert:
    kind: str
    severity: str
    dept: str
    message: str
    action: str
    t_first: float
    t_last: float
    values: dict = field(default_factory=dict)
    active: bool = True

    @property
    def key(self):
        return (self.kind, self.dept)


_SEV_ORDER = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}


def fmt_clock(t: float) -> str:
    t = int(round(t))
    return f"{(t // 60) % 24:02d}:{t % 60:02d}"


class AlertEngine:
    def __init__(self, defn, cfg: AlertConfig | None = None, history_limit: int = 300):
        self.defn = defn
        self.cfg = cfg or AlertConfig()
        self.active: dict = {}
        self.history: list = []          # resolved alerts (newest last)
        self.history_limit = history_limit
        self.total_raised = 0

    def evaluate(self, t, dept_view, prediction=None, queue_prev=None):
        """Update active alerts for time ``t`` and return the active list sorted by severity."""
        cfg, defn = self.cfg, self.defn
        names = defn.names
        pred = prediction if (prediction is not None and cfg.use_predictions) else None
        found = {}

        def raise_(kind, sev, dept, msg, action, values):
            found[(kind, dept)] = (sev, msg, action, values)

        for v in dept_view:
            d, name, q = v["index"], v["name"], v["queue"]
            util = v["utilization"]
            if pred is not None:
                s = float(pred.scores[d])
                if pred.flags[d]:
                    raise_("GNN_PREDICTED", "CRITICAL", name,
                           f"Congestion predicted within {pred.horizon_min} min (GNN risk score "
                           f"{s:.2f} >= cut-off {pred.threshold:.2f}). Now: queue {q}, "
                           f"utilisation {util:.0%}, staff {v['staff']}.",
                           "Reallocate available staff/resources to this department.",
                           {"score": s, "queue": q, "utilization": util})
                elif s >= cfg.warn_score:
                    raise_("GNN_EARLY_WARNING", "WARNING", name,
                           f"Elevated congestion risk (GNN score {s:.2f}, cut-off {pred.threshold:.2f}). "
                           f"Now: queue {q}, utilisation {util:.0%}.",
                           "Monitor closely; prepare to move a staff member here.",
                           {"score": s, "queue": q, "utilization": util})
            if q >= C.CONGESTION_QUEUE:
                raise_("CURRENT_CRITICAL", "CRITICAL", name,
                       f"Critical congestion now: {q} patients waiting (>= {C.CONGESTION_QUEUE}), "
                       f"utilisation {util:.0%}, staff {v['staff']}.",
                       "Add staff to this department or divert non-urgent flow.",
                       {"queue": q, "utilization": util})
            if q >= 1 and v["staff"] > 0 and util >= cfg.utilization_threshold:
                raise_("NEAR_CAPACITY", "WARNING", name,
                       f"At capacity: utilisation {util:.0%} with {q} waiting "
                       f"(threshold {cfg.utilization_threshold:.0%}).",
                       "Check whether idle staff elsewhere can be reassigned.",
                       {"queue": q, "utilization": util})
            if queue_prev is not None and q - queue_prev[d] >= cfg.queue_growth:
                raise_("QUEUE_GROWTH", "WARNING", name,
                       f"Queue grew from {queue_prev[d]} to {q} in the last {C.WINDOW_MIN} min.",
                       "Investigate inflow; consider pre-emptive staffing.",
                       {"queue_before": queue_prev[d], "queue": q})

        # --- downstream propagation along the directed patient-flow graph ---
        by_idx = {v["index"]: v for v in dept_view}
        for u in range(defn.n):
            up_bad = by_idx[u]["queue"] >= C.CONGESTION_QUEUE or (pred is not None and bool(pred.flags[u]))
            if not up_bad:
                continue
            for dn, p in defn.downstream(u, cfg.downstream_min_prob):
                vd = by_idx[dn]
                elevated = (vd["utilization"] >= cfg.downstream_util and vd["staff"] > 0) or \
                           (pred is not None and pred.scores[dn] >= cfg.warn_score)
                if elevated and (("DOWNSTREAM_RISK", names[dn]) not in found):
                    raise_("DOWNSTREAM_RISK", "WARNING", names[dn],
                           f"Upstream {names[u]} is congested and routes {p:.0%} of its patients here; "
                           f"{names[dn]} is already at {vd['utilization']:.0%} utilisation.",
                           f"Pre-position staff at {names[dn]} before the surge arrives.",
                           {"upstream": names[u], "route_prob": p})

        # --- reconcile with previously active alerts ---
        for key in list(self.active):
            if key not in found:
                a = self.active.pop(key)
                a.active = False
                a.t_last = t
                self.history.append(a)
        for key, (sev, msg, action, values) in found.items():
            if key in self.active:
                a = self.active[key]
                a.message, a.action, a.values, a.t_last, a.severity = msg, action, values, t, sev
            else:
                self.active[key] = Alert(key[0], sev, key[1], msg, action, t, t, values)
                self.total_raised += 1
        if len(self.history) > self.history_limit:
            self.history = self.history[-self.history_limit:]
        return self.sorted_active()

    def sorted_active(self):
        return sorted(self.active.values(), key=lambda a: (_SEV_ORDER[a.severity], a.dept))


# --------------------------------------------------------------------------- #
# Streamlit rendering (kept here so the logic above stays UI-free and testable)
# --------------------------------------------------------------------------- #
def render_alert_panel(st, alerts, history=None, max_items=12):
    """Render alert cards.  ``st`` is the streamlit module."""
    if not alerts:
        st.markdown("<div class='mf-ok'>✔ No active alerts - all departments within normal operating range.</div>",
                    unsafe_allow_html=True)
    for a in alerts[:max_items]:
        cls = "crit" if a.severity == "CRITICAL" else "warn"
        label = "CRITICAL ALERT" if a.severity == "CRITICAL" else "WARNING"
        src = "GNN" if a.kind.startswith("GNN") else "Observed"
        st.markdown(
            f"<div class='mf-alert {cls}'><div class='mf-alert-h'>{label} "
            f"<span class='mf-tag'>{src}</span><span class='mf-time'>since {fmt_clock(a.t_first)}</span></div>"
            f"<div class='mf-alert-d'>{a.dept}</div>"
            f"<div class='mf-alert-m'>{a.message}</div>"
            f"<div class='mf-alert-a'>Recommended action: {a.action}</div></div>",
            unsafe_allow_html=True)
    if len(alerts) > max_items:
        st.caption(f"... and {len(alerts) - max_items} more active alerts")
