"""MediFlow - GNN-powered hospital patient-flow simulation and congestion management.

Run with:   streamlit run app.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import config as C
from dashboard import comparison_dashboard as cmpd
from dashboard import prediction_dashboard as pdash
from dashboard.alerts import AlertConfig, fmt_clock, render_alert_panel
from dashboard.hospital_layout import SHORT, build_hospital_figure, status_legend_html
from dashboard.theme import CSS
from models.gnn_inference import GNNPredictor
from simulation.department import load_hospital_definition, low_volume_departments, status_color, status_name
from simulation.experiment import METRIC_INFO, paired_summary, run_experiment, verdict
from simulation.patient_flow import build_routing
from simulation.resource_allocator import AllocatorConfig, ResourceAllocator
from simulation.runner import MODE_LABEL, MediFlowRun, RunConfig

st.set_page_config(page_title="MediFlow · Hospital Command Center", page_icon="🏥", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)

TICK_SECONDS = 0.7
SECTIONS = ["A · Hospital Simulation", "B · AI Prediction", "C · Alerts & Recommendations",
            "D · Resource Management", "E · Business Impact"]
MODE_OPTIONS = {"Mode B · AI-assisted (GNN)": "ai", "Mode A · Normal operations": "normal",
                "Control · reactive queue rule (no GNN)": "reactive"}


# --------------------------------------------------------------------------- #
# cached resources
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading hospital definition ...")
def get_defn():
    return load_hospital_definition()


@st.cache_resource(show_spinner="Loading trained GNN ...")
def get_predictor(guard: bool = True):
    return GNNPredictor(support_guard=guard)


@st.cache_data(show_spinner="Running paired simulations ...")
def cached_experiment(scenarios, n_seeds, first_seed, policy, guard):
    runs, dept = run_experiment(get_defn(), get_predictor(guard), list(scenarios),
                                list(range(first_seed, first_seed + n_seeds)), policy=policy)
    return runs, dept


@st.cache_data(show_spinner="Running Mode A and Mode B ...")
def cached_pair(scenario, seed, policy, duration, load, slowdown, guard):
    out = {}
    for mode in ("normal", "ai", "reactive"):
        r = MediFlowRun(get_defn(), get_predictor(guard), RunConfig(
            scenario=scenario, seed=seed, mode=mode, staffing_policy=policy, duration_hours=duration,
            load=load, slowdown=slowdown, scenario_draw="midpoint")).run_to_end()
        out[mode] = (r.history, r.metrics())
    return out


@st.cache_data
def load_saved(tag=""):
    f = C.RESULTS_DIR / f"summary{tag}.csv"
    if not f.exists():
        return None, None, None, None
    meta = C.RESULTS_DIR / f"experiment_meta{tag}.json"
    import json
    return (pd.read_csv(f), pd.read_csv(C.RESULTS_DIR / f"runs{tag}.csv"),
            pd.read_csv(C.RESULTS_DIR / f"department_results{tag}.csv"),
            json.loads(meta.read_text()) if meta.exists() else {})


defn = get_defn()
names = defn.names
lowvol = low_volume_departments(defn)

# --------------------------------------------------------------------------- #
# sidebar - F. Simulation controls
# --------------------------------------------------------------------------- #
ss = st.session_state
ss.setdefault("running", False)
ss.setdefault("last_wall", None)
ss.setdefault("run", None)
ss.setdefault("sig", None)

with st.sidebar:
    st.markdown("### ⚙ Simulation controls")
    mode_label = st.selectbox("Operating mode", list(MODE_OPTIONS), index=0,
                              help="Mode A: fixed staffing. Mode B: GNN predictions drive staff re-allocation. "
                                   "Control: same allocator driven by a plain queue rule (no GNN).")
    mode = MODE_OPTIONS[mode_label]
    scenario = st.selectbox("Demand scenario", list(C.SCENARIOS), index=2,
                            help="Dataset scenario presets (load & slowdown ranges from the data generator).")
    s_load = float(np.mean(C.SCENARIOS[scenario]["load"]))
    s_slow = float(np.mean(C.SCENARIOS[scenario]["slowdown"]))
    use_manual = st.toggle("Manual arrival rate / slowdown", value=False)
    if use_manual:
        load = st.slider("Patient arrival rate (x base volume)", 0.5, 2.0, round(s_load, 2), 0.05,
                         help=f"1.0 = {defn.base_patients} patients/day, the volume in the source data")
        slow = st.slider("Service slowdown (Triage & MedicalRecord4)", 1.0, 3.0, round(s_slow, 2), 0.05)
    else:
        load, slow = None, None
        st.caption(f"Preset: arrival ×{s_load:.2f} (~{defn.base_patients * s_load:.0f} patients), slowdown ×{s_slow:.2f}")
    duration = st.slider("Simulation duration (hours from 05:00)", 4, 13, 13)
    seed = st.number_input("Random seed", 0, 10_000, 42, help="Same seed = identical patients in every mode")
    speed = st.slider("Simulation speed (sim-min per second)", 1, 60, 8)

    start = st.button("▶ Start simulation", width="stretch", type="primary")
    c2, c3 = st.columns(2)
    pause = c2.button("⏸ Pause", width="stretch")
    reset = c3.button("↺ Reset", width="stretch")

    with st.expander("Staffing & capacity", expanded=False):
        policy = st.selectbox("Staffing policy", ["flexible", "strict"], help=(
            "strict: every desk always keeps >=1 person.  flexible: the low-volume desks "
            f"({', '.join(SHORT.get(n, n) for n in lowvol)}) may be emptied (cross-trained float staff, "
            "recalled when patients are expected)."))
        base_df = pd.DataFrame({
            "Department": names, "Staff": defn.baseline_staff,
            "Min": [0 if (policy == "flexible" and n in lowvol) else C.DEFAULT_MIN_STAFF for n in names],
            "Max": [max(C.DEFAULT_MAX_STAFF, s) for s in defn.baseline_staff]})
        ed = st.data_editor(base_df, hide_index=True, disabled=["Department"], key=f"staff_{policy}",
                            width="stretch")
        st.caption(f"Total workforce: **{int(ed['Staff'].sum())}** (dataset: {sum(defn.baseline_staff)}) - "
                   "fixed in both modes. 'Capacity' = concurrently serving staff (the dataset has no bed counts).")
        st.caption("⚠ The GNN was trained with 1–2 staff per desk; other values are outside its training range "
                   "(a guard clamps the staffing inputs, see README).")
        guard = st.toggle("GNN input-support guard", value=True)

    with st.expander("Patient routing probabilities", expanded=False):
        overrides, changed = {}, False
        for i, nm in enumerate(names):
            outs = [j for j in range(defn.n) if defn.edge_counts[i, j] > 0]
            if len(outs) >= 2:
                st.markdown(f"**{SHORT.get(nm, nm)} →**")
                w = {}
                for j in outs:
                    base = float(defn.routing[i, j]) * 100
                    w[names[j]] = st.slider(f"{SHORT.get(names[j], names[j])}", 0, 100, int(round(base)), 1,
                                            key=f"route_{i}_{j}")
                    changed |= abs(w[names[j]] - base) > 0.6
                overrides[nm] = w
        routing_overrides = overrides if changed else None
        st.caption("Weights are renormalised; only existing graph connections can be re-weighted.")

    with st.expander("Alerts & AI allocation settings", expanded=False):
        warn = st.slider("GNN early-warning score", 0.2, 0.79, C.WARN_SCORE, 0.01)
        util_thr = st.slider("Utilisation alert threshold", 0.5, 1.0, C.UTILISATION_ALERT, 0.05)
        interval = st.select_slider("Prediction / decision interval (min)", [3, 5, 15], value=C.DEFAULT_DECISION_INTERVAL_MIN)
        delay = st.slider("Staff transfer time (min)", 1, 15, int(C.DEFAULT_TRANSFER_DELAY_MIN))
        cooldown = st.slider("Donor cooldown (min)", 5, 90, int(C.DEFAULT_COOLDOWN_MIN), 5)
        max_moves = st.slider("Max transfers per decision", 1, 3, C.DEFAULT_MAX_MOVES_PER_CYCLE)
        st.text_input("Prediction horizon", "15 min (fixed by the trained model)", disabled=True,
                      help="The trained GCN forecasts exactly 15 minutes ahead; other horizons need a new model.")

settings = dict(mode=mode, scenario=scenario, load=load, slow=slow, duration=duration, seed=int(seed),
                policy=policy, staff=ed.to_dict("list"), routing=routing_overrides, warn=warn, util=util_thr,
                interval=interval, delay=delay, cooldown=cooldown, moves=max_moves, guard=guard)
sig = repr(settings)


def make_run():
    staff = dict(zip(ed["Department"], ed["Staff"]))
    mn = dict(zip(ed["Department"], ed["Min"]))
    mx = dict(zip(ed["Department"], ed["Max"]))
    cfg = RunConfig(scenario=scenario, load=load, slowdown=slow, seed=int(seed), mode=mode,
                    duration_hours=duration, routing_overrides=routing_overrides, staff=staff,
                    min_staff=mn, max_staff=mx, decision_interval=interval, transfer_delay=delay,
                    cooldown=cooldown, max_moves=max_moves, staffing_policy=policy, scenario_draw="midpoint",
                    alert_cfg=AlertConfig(warn_score=warn, utilization_threshold=util_thr))
    return MediFlowRun(defn, get_predictor(guard), cfg)


if ss.run is None or reset:
    ss.run, ss.sig, ss.running, ss.last_wall = make_run(), sig, False, None
if start:
    ss.running, ss.last_wall = True, time.time()
if pause:
    ss.running = False
run: MediFlowRun = ss.run
settings_stale = sig != ss.sig

# --------------------------------------------------------------------------- #
# header
# --------------------------------------------------------------------------- #
def header_html(run):
    live = "<span class='mf-badge live'>● LIVE</span>" if ss.running else (
        "<span class='mf-badge'>■ FINISHED</span>" if run.finished else "<span class='mf-badge paused'>⏸ PAUSED</span>")
    m = run.cfg.mode
    mb = f"<span class='mf-badge {'ai' if m == 'ai' else ''}'>{MODE_LABEL[m]}</span>"
    return (f"<div class='mf-top'><div class='mf-brand'><div class='mf-logo'>M</div><div>"
            f"<div class='mf-title'>MediFlow · Hospital Command Center</div>"
            f"<div class='mf-sub'>GNN-powered patient-flow simulation · 7 services · {run.cfg.scenario.replace('_', ' ')} "
            f"· seed {run.cfg.seed} · policy {run.cfg.staffing_policy}</div></div></div>"
            f"<div class='mf-badges'>{mb}{live}<div class='mf-clock'>{fmt_clock(run.sim.clock)}</div></div></div>")


def advance(run):
    if not ss.running or run.finished:
        return
    now = time.time()
    dt = min(now - (ss.last_wall or now), 3.0)
    ss.last_wall = now
    run.step_to(run.sim.clock + max(dt, 0.05) * speed)


def advisory(run):
    """What the GNN-driven allocator would do right now (nothing is executed)."""
    pred = run.prediction
    if pred is None:
        return []
    a = ResourceAllocator(defn, AllocatorConfig(donor_max_score=pred.threshold, observed_trigger=C.AI_OBSERVED_TRIGGER,
                                                max_moves_per_cycle=3, cooldown_min=run.cfg.cooldown))
    a.last_donated, a.last_received = dict(run.allocator.last_donated), dict(run.allocator.last_received)
    return a.recommend(run.sim.clock, run.sim, pred.scores, pred.flags, "gnn", pred.threshold, apply=False)


# --------------------------------------------------------------------------- #
# sections
# --------------------------------------------------------------------------- #
def kpi_strip(run):
    m = run.sim.metrics()
    view = run.sim.department_view()
    crit = sum(1 for v in view if v["status"] == 3)
    q = sum(v["queue"] for v in view)
    items = [("Arrived", f"{m['patients_arrived']}", ""), ("Served", f"{m['patients_served']}", "green"),
             ("In queues", f"{q}", "amber" if q else ""), ("Critical depts", f"{crit}", "red" if crit else "green"),
             ("Avg wait / visit", f"{m['avg_wait_per_visit_min']:.1f} min", ""),
             ("Utilisation", f"{m['utilization']:.0%}", ""), ("Incidents", f"{m['congestion_incidents']}", ""),
             ("Staff moves", f"{m['staff_transfers']}", "")]
    st.markdown("<div class='mf-strip'>" + "".join(
        f"<div class='mf-stat'><div class='l'>{l}</div><div class='v {c}'>{v}</div></div>" for l, v, c in items) +
        "</div>", unsafe_allow_html=True)


def section_a(run):
    kpi_strip(run)
    st.plotly_chart(build_hospital_figure(run), width="stretch", config={"displayModeBar": False},
                    key="hospital_fig")
    st.markdown(status_legend_html(), unsafe_allow_html=True)
    st.caption("Node colour = congestion status (queue-based; Critical = queue ≥ 5, the dataset's definition). "
               "Amber dots: waiting · blue diamonds: in service · cyan: walking between desks · white: arriving / leaving. "
               "Arrow labels: routing probability from the patient journeys; arrow width: observed transitions.")
    df = pd.DataFrame([{"Department": SHORT.get(v["name"], v["name"]), "Patients": v["patients"], "Queue": v["queue"],
                        "In service": v["in_service"], "Staff": v["staff"], "Idle": v["idle_staff"],
                        "Max staff": v["max_staff"], "Utilisation": f"{v['utilization']:.0%}",
                        "Status": status_name(v["status"]), "Max queue today": v["max_queue"]}
                       for v in run.sim.department_view()])
    st.dataframe(df, hide_index=True, width="stretch")


def section_b(run):
    pred = run.prediction
    bundle = run.predictor.bundle
    left, right = st.columns([3, 2])
    with left:
        if pred is None:
            st.info("No prediction yet - press ▶ Start (the GNN runs every decision interval).")
        else:
            if run.cfg.mode != "ai":
                st.markdown("<div class='mf-note'><b>Shadow mode.</b> The GNN is running for monitoring only - in "
                            f"<b>{MODE_LABEL[run.cfg.mode]}</b> its output triggers no alerts or actions.</div>",
                            unsafe_allow_html=True)
            st.plotly_chart(pdash.score_bar_figure(pred, names, run.cfg.alert_cfg.warn_score),
                            width="stretch", config={"displayModeBar": False}, key="score_bar")
            st.dataframe(pdash.prediction_table(run), hide_index=True, width="stretch")
            if pred.ood:
                st.caption(f"⚠ {len(pred.ood)} staffing-dependent input value(s) lie outside the GNN's training range "
                           f"(capacity is {sorted({int(round(o[2])) for o in pred.ood if o[1] == 'server_capacity'})}); "
                           f"{'clamped by the support guard' if run.predictor.support_guard else 'guard is OFF'}.")
        if len(run.history) > 2 and not np.isnan(run.history[-1]["score"][0]):
            st.plotly_chart(pdash.score_history_figure(run.history, names, bundle.threshold),
                            width="stretch", config={"displayModeBar": False}, key="score_hist")
    with right:
        st.markdown("<div class='mf-card'><h4>Trained model in use</h4>" + pdash.model_card_html(bundle) + "</div>",
                    unsafe_allow_html=True)
        st.markdown("<div class='mf-note'><b>What the GNN does not predict.</b> It outputs a congestion <i>score</i> per "
                    "department for a fixed 15-minute horizon. It has no output for patient load, queue length or "
                    "utilisation, and the score is an uncalibrated ranking score - not a probability or confidence - "
                    "so MediFlow shows none of those as forecasts. 'Now' columns are observed values.</div>",
                    unsafe_allow_html=True)
        st.text_input("Prediction horizon", "15 min (fixed by the trained model)", disabled=True, key="horizon_b")
        a = run.audit.sum(axis=0)
        if a.sum() > 0:
            prec = a[0] / (a[0] + a[1]) if a[0] + a[1] else float("nan")
            rec = a[0] / (a[0] + a[2]) if a[0] + a[2] else float("nan")
            st.markdown(f"**Live forecast audit** (each forecast checked 15 min later): precision "
                        f"{prec:.2f} · recall {rec:.2f} · TP {a[0]} FP {a[1]} FN {a[2]}")
            if run.cfg.mode == "ai":
                st.caption("In Mode B some 'false alarms' are *averted* congestion - the alert triggered a staff move that "
                           "prevented it. Mode A (shadow) gives the un-confounded forecast quality.")
            with st.expander("Per-department audit"):
                st.dataframe(pdash.audit_table(run), hide_index=True, width="stretch")
        st.plotly_chart(pdash.adjacency_figure(bundle), width="stretch",
                        config={"displayModeBar": False}, key="adj")


def section_c(run):
    pred = run.prediction
    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### 🚨 Live alerts")
        render_alert_panel(st, run.alerts.sorted_active())
        st.caption(f"{run.alerts.total_raised} alerts raised so far · "
                   + ("GNN-predictive + observed-state alerts" if run.cfg.mode == "ai"
                      else "observed-state alerts only (predictive alerts need Mode B)"))
        with st.expander("Resolved alerts (history)"):
            hist = run.alerts.history[-15:][::-1]
            if hist:
                st.dataframe(pd.DataFrame([{"From": fmt_clock(a.t_first), "To": fmt_clock(a.t_last), "Dept": a.dept,
                                            "Kind": a.kind, "Severity": a.severity} for a in hist]),
                             hide_index=True, width="stretch")
            else:
                st.write("None yet.")
    with right:
        st.markdown("#### 🎯 Bottlenecks")
        rows = []
        for v in run.sim.department_view():
            sc = float(pred.scores[v["index"]]) if pred is not None else float("nan")
            rows.append({"Department": SHORT.get(v["name"], v["name"]), "Queue": v["queue"],
                         "Utilisation": f"{v['utilization']:.0%}", "GNN score": None if np.isnan(sc) else round(sc, 2),
                         "Status": status_name(v["status"]), "_k": (v["queue"], 0 if np.isnan(sc) else sc)})
        bt = pd.DataFrame(rows).sort_values("_k", ascending=False).drop(columns="_k")
        st.dataframe(bt, hide_index=True, width="stretch")
        st.markdown("#### 🧭 Recommended resource actions" + ("" if run.cfg.mode == "ai" else " (advisory only)"))
        recs = advisory(run)
        if not recs:
            st.markdown("<div class='mf-ok'>No re-allocation recommended right now.</div>", unsafe_allow_html=True)
        for d in recs:
            cls = "blocked" if d.kind == "blocked" else ""
            st.markdown(f"<div class='mf-dec {cls}'><b>{d.summary}</b> <span class='t'>({d.kind})</span><br>"
                        f"{d.explanation}</div>", unsafe_allow_html=True)
        if run.cfg.mode != "ai":
            st.caption("Not executed - switch to Mode B to let the allocator apply such moves.")


def section_d(run):
    sim = run.sim
    view = sim.department_view()
    import plotly.graph_objects as go
    left, right = st.columns([3, 2])
    base = defn.baseline_staff
    cur = [v["staff"] for v in view]
    inb = [v["inbound"] for v in view]
    recs = [d for d in advisory(run) if d.kind != "blocked"] if run.cfg.mode != "reactive" else []
    rec = [sim.effective_staff(i) for i in range(sim.n)]
    for d in recs:
        rec[d.src] -= 1
        rec[d.dst] += 1
    with left:
        fig = go.Figure()
        lab = [SHORT.get(n, n) for n in names]
        fig.add_trace(go.Bar(x=lab, y=base, name="Baseline (before)", marker_color="#64748b"))
        fig.add_trace(go.Bar(x=lab, y=cur, name="Current (at desk)", marker_color="#22d3ee"))
        fig.add_trace(go.Bar(x=lab, y=rec, name="AI-recommended (if applied now)", marker_color="#a78bfa"))
        fig.add_trace(go.Scatter(x=lab, y=[v["max_staff"] for v in view], mode="markers", name="Operational max",
                                 marker=dict(symbol="line-ew", size=26, line=dict(width=3, color="#ef4444"))))
        fig.update_layout(barmode="group")
        st.plotly_chart(cmpd._layout(fig, "Staff distribution - before / now / recommended", 340),
                        width="stretch", config={"displayModeBar": False}, key="staff_bar")
        if len(run.history) > 2:
            st.plotly_chart(cmpd.staffing_timeline(run.history, names, "Staff at each desk over time"),
                            width="stretch", config={"displayModeBar": False}, key="staff_tl")
    with right:
        from simulation.resource_allocator import check_constraints
        viol = check_constraints(sim)
        total = sum(sim.staff) + sum(sim.inbound)
        st.markdown(f"<div class='mf-card'><h4>Workforce</h4>Total workforce <b>{sim.total_workforce}</b> · at desks "
                    f"<b>{sum(sim.staff)}</b> · in transit <b>{sum(sim.inbound)}</b> · idle at desks "
                    f"<b>{sum(v['idle_staff'] for v in view)}</b><br>"
                    f"Constraint check: {'✅ all satisfied' if not viol else '❌ ' + '; '.join(viol)}"
                    f"<br><small style='color:#8aa0c4'>Total conserved · min ≤ staff ≤ max · only idle staff move · "
                    f"{run.cfg.transfer_delay:.0f}-min transit.</small></div>", unsafe_allow_html=True)
        st.markdown("#### Allocation decisions & reasons")
        decs = [d for d in run.decisions if d.kind != "blocked"][-8:][::-1]
        blocked = [d for d in run.decisions if d.kind == "blocked"][-2:][::-1]
        if not (decs or blocked):
            st.caption("No decisions yet" + ("." if run.cfg.mode != "normal" else " - Mode A never re-allocates."))
        for d in decs + blocked:
            cls = "blocked" if d.kind == "blocked" else ""
            st.markdown(f"<div class='mf-dec {cls}'><span class='t'>{fmt_clock(d.time)}</span> <b>{d.summary}</b> "
                        f"({d.kind})<br>{d.explanation}</div>", unsafe_allow_html=True)


def section_e():
    st.markdown("#### Normal vs AI-assisted hospital operations")
    src = st.radio("Results source", ["Saved 100-seed evaluation (held-out seeds 101-200)",
                                      "Run a new experiment now"], horizontal=True)
    c1, c2, c3 = st.columns(3)
    pol = c1.selectbox("Staffing policy", ["flexible", "strict"], key="e_pol")
    scen = c2.selectbox("Scenario", list(C.SCENARIOS), index=2, key="e_scen")
    summary = runs = dept = meta = None
    if src.startswith("Saved"):
        summary, runs, dept, meta = load_saved("")
        if summary is None:
            st.error("No saved results - run `python scripts/run_comparison.py` first.")
            return
        runs, dept = runs[runs.policy == pol], dept[dept.policy == pol]
        n_seeds = runs.seed.nunique()
    else:
        n_seeds = c3.slider("Seeds per scenario", 5, 40, 15)
        if st.button("▶ Run experiment", type="primary"):
            ss.exp = cached_experiment(tuple(C.SCENARIOS), n_seeds, 101, pol, True)
        if "exp" not in ss:
            st.info("Press ▶ Run experiment (≈10 s for 15 seeds).")
            return
        runs, dept = ss.exp
        runs, dept = runs[runs.policy == pol], dept[dept.policy == pol]
        summary = pd.concat([paired_summary(runs, "normal", t).assign(policy=pol, comparison=f"normal_vs_{t}")
                             for t in ("ai", "reactive")])
        n_seeds = runs.seed.nunique()
    st.caption(f"Paired design: {n_seeds} seeds × scenario; Mode A and Mode B see **identical patients** (common random "
               f"numbers) and the same total workforce. Policy: **{pol}**.")
    st.markdown(f"##### Mode B (AI-assisted) vs Mode A (Normal) · {scen.replace('_', ' ')}")
    st.markdown(cmpd.kpi_cards_html(summary, scen, "normal_vs_ai", pol), unsafe_allow_html=True)
    vs = summary[(summary.policy == pol) & (summary.comparison == "normal_vs_ai")]
    vr = summary[(summary.policy == pol) & (summary.comparison == "normal_vs_reactive")]
    st.markdown(f"<div class='mf-note'><b>Verdict (waiting time, AI vs Normal).</b> {verdict(vs, scen)}<br>"
                f"<b>Reactive queue-rule control (no GNN) vs Normal.</b> {verdict(vr, scen)}<br>"
                f"<i>Honest reading:</i> compare the two lines above - if the control is as good as the GNN arm, the benefit "
                f"comes from flexible re-allocation, not from the GNN.</div>", unsafe_allow_html=True)
    g1, g2, g3 = st.columns(3)
    with g1:
        st.plotly_chart(cmpd.metric_bar(runs, scen, "avg_wait_per_visit_min", "Avg waiting time per visit (min)"),
                        width="stretch", config={"displayModeBar": False}, key="e1")
    with g2:
        st.plotly_chart(cmpd.metric_bar(runs, scen, "avg_queue_per_dept", "Avg queue length per department"),
                        width="stretch", config={"displayModeBar": False}, key="e2")
    with g3:
        st.plotly_chart(cmpd.metric_bar(runs, scen, "utilization", "Resource utilisation (%)", fmt=".1f", scale=100),
                        width="stretch", config={"displayModeBar": False}, key="e3")
    g4, g5, g6 = st.columns(3)
    with g4:
        st.plotly_chart(cmpd.metric_bar(runs, scen, "throughput_per_hour", "Throughput (patients / hour)"),
                        width="stretch", config={"displayModeBar": False}, key="e4")
    with g5:
        st.plotly_chart(cmpd.metric_bar(runs, scen, "congestion_incidents", "Congestion incidents (per day)", fmt=".1f"),
                        width="stretch", config={"displayModeBar": False}, key="e5")
    with g6:
        st.plotly_chart(cmpd.metric_bar(runs, scen, "critical_dept_minutes", "Time in critical congestion (dept-min)", fmt=".0f"),
                        width="stretch", config={"displayModeBar": False}, key="e6")
    d1, d2 = st.columns(2)
    with d1:
        st.plotly_chart(cmpd.dept_bar(dept, scen, "avg_queue", "Department-wise average queue length"),
                        width="stretch", config={"displayModeBar": False}, key="e7")
    with d2:
        st.plotly_chart(cmpd.dept_bar(dept, scen, "critical_min", "Department-wise time in critical congestion (min)", fmt=".0f"),
                        width="stretch", config={"displayModeBar": False}, key="e8")
    d3, d4 = st.columns(2)
    with d3:
        st.plotly_chart(cmpd.dept_bar(dept, scen, "utilization", "Department-wise utilisation (%)", scale=100),
                        width="stretch", config={"displayModeBar": False}, key="e9")
    with d4:
        st.plotly_chart(cmpd.dept_bar(dept, scen, "avg_wait", "Department-wise average waiting time (min)"),
                        width="stretch", config={"displayModeBar": False}, key="e10")

    st.markdown("##### One day side by side (seed from the sidebar)")
    pair = cached_pair(scen, int(seed), pol, 13, None, None, True)
    t1, t2 = st.columns(2)
    with t1:
        st.plotly_chart(cmpd.timeseries_compare({m: pair[m][0] for m in ("normal", "ai")}),
                        width="stretch", config={"displayModeBar": False}, key="ts1")
    with t2:
        st.plotly_chart(cmpd.staffing_timeline(pair["ai"][0], names, "Staffing under Mode B (this day)"),
                        width="stretch", config={"displayModeBar": False}, key="ts2")
    ma, mb = pair["normal"][1], pair["ai"][1]
    st.caption(f"This single day (seed {int(seed)}): avg wait {ma['avg_wait_per_visit_min']:.2f} → {mb['avg_wait_per_visit_min']:.2f} min, "
               f"served {ma['patients_served']} → {mb['patients_served']}, {mb['staff_transfers']} staff moves. "
               "A single day can differ from the multi-seed average.")

    with st.expander("Full metric table with confidence intervals"):
        cmp_sel = st.radio("Comparison", ["normal_vs_ai", "normal_vs_reactive"], horizontal=True)
        st.dataframe(cmpd.summary_table(summary, scen, cmp_sel, pol), hide_index=True, width="stretch")
        st.markdown("**Formulas.** Waiting-time improvement = (A − B)/A·100; queue-length reduction = (A − B)/A·100; "
                    "utilisation change = (B − A)·100 percentage points (neutral - higher is not automatically better); "
                    "throughput change = (B − A)/A·100. A = Normal, B = AI-assisted. Negative values mean B is worse. "
                    "CI: paired bootstrap (2000 resamples) over seeds.")


# --------------------------------------------------------------------------- #
# page body
# --------------------------------------------------------------------------- #
if settings_stale:
    st.warning("Settings changed - press **↺ Reset** to apply them to the simulation (speed applies immediately).")
section = st.radio("Section", SECTIONS, horizontal=True, label_visibility="collapsed")

if section.startswith("E"):
    st.markdown(header_html(run), unsafe_allow_html=True)
    if ss.running:
        st.caption("Live simulation is paused while viewing Business Impact (switch to A–D to continue).")
    section_e()
else:
    @st.fragment(run_every=TICK_SECONDS if ss.running and not run.finished else None)
    def live():
        advance(run)
        st.markdown(header_html(run), unsafe_allow_html=True)
        {"A": section_a, "B": section_b, "C": section_c, "D": section_d}[section[0]](run)
        if ss.running and run.finished:
            ss.running = False
            st.rerun()
    live()
