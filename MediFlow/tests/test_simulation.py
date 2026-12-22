import numpy as np, pandas as pd, pytest
import config as C
from simulation.department import status_level
from simulation.hospital_simulator import HospitalSimulator
from simulation.patient_flow import PatientPlan, build_routing, generate_patient_plans
from simulation.runner import MediFlowRun, RunConfig
from simulation.experiment import paired_summary

SEVEN = {"CheckPatientType", "Fill_Information", "MedicalRecord1", "MedicalRecord2",
         "MedicalRecord3", "MedicalRecord4", "Triage"}


def test_seven_departments_load_from_dataset(defn):
    assert defn.n == 7 and set(defn.names) == SEVEN
    assert defn.baseline_staff[defn.index_of("CheckPatientType")] == 2
    assert "OutPatientDepartment" not in defn.names


def test_graph_matches_graph_edges_file(defn):
    e = pd.read_csv(C.ARTIFACT_DIR / "graph_edges.csv")
    assert len(defn.edges()) == len(e)
    assert np.allclose(defn.routing.sum(axis=1) + defn.exit_prob, 1.0)


def test_patients_only_follow_valid_edges(defn):
    plans = generate_patient_plans(defn, 1.4, 7)
    assert len(plans) > 200
    for p in plans:
        assert p.path[0] == defn.entry_index
        for a, b in zip(p.path[:-1], p.path[1:]):
            assert defn.edge_counts[a, b] > 0


def test_routing_override_cannot_invent_edges(defn):
    with pytest.raises(ValueError):
        build_routing(defn, {"Triage": {"MedicalRecord4": 1.0}})
    P, ex = build_routing(defn, {"CheckPatientType": {"Triage": 1, "MedicalRecord4": 1, "MedicalRecord3": 0}})
    i = defn.index_of("CheckPatientType")
    assert P[i, defn.index_of("Triage")] == pytest.approx(P[i, defn.index_of("MedicalRecord4")])
    assert P[i].sum() + ex[i] == pytest.approx(1.0)


def test_same_seed_same_patients(defn):
    a, b = generate_patient_plans(defn, 1.2, 5), generate_patient_plans(defn, 1.2, 5)
    assert a == b and a != generate_patient_plans(defn, 1.2, 6)


def test_queue_arithmetic_hand_checked(defn):
    """Two patients arrive together at a 1-server desk: the second waits exactly one service time."""
    i = defn.entry_index
    plans = [PatientPlan(0, 400.0, (i,), (0.0,), (1.0,)), PatientPlan(1, 400.0, (i,), (0.0,), (1.0,))]
    staff = [1] + [1] * 6
    sim = HospitalSimulator(defn, plans, staff)
    sim.advance_to(400.0)
    assert sim.queue_lengths()[i] == 1 and sim.busy[i] == 1
    sim.advance_to(1000)
    s = defn.departments[i].median_service_min
    assert sim.visit_waits[i][0] == 0 and sim.visit_waits[i][1] == pytest.approx(s)
    assert len(sim.completed) == 2 and sim.queue_lengths()[i] == 0


def test_capacity_never_exceeded(defn, predictor):
    r = MediFlowRun(defn, predictor, RunConfig(scenario="High_Congestion", seed=3, mode="ai",
                                               staffing_policy="flexible")).run_to_end()
    for h in r.history:
        assert all(b <= s for b, s in zip(h["busy"], h["staff"]))
        assert all(q >= 0 for q in h["queue"])


def test_live_features_equal_notebook_log_formulas(defn):
    plans = generate_patient_plans(defn, 1.3, 11)
    sim = HospitalSimulator(defn, plans, slowdown=1.6, record_events=True, end_min=3000)
    live = {}
    short = HospitalSimulator(defn, plans, slowdown=1.6)
    for t in range(300, 1080, 60):
        short.advance_to(t)
        live[t] = short.snapshot_features(t)
    sim.advance_to(3000)
    df = pd.DataFrame(sim.event_log, columns=["d", "pid", "arr", "st", "ex"])
    W = C.WINDOW_MIN
    for t, got in live.items():
        for k in range(defn.n):
            x = df[df.d == k]
            a, s, e = x.arr.to_numpy(), x.st.to_numpy(), x.ex.to_numpy()
            wm = (a <= t) & (s > t)
            rs = (s > t - W) & (s <= t)
            exp = [wm.sum(), ((s <= t) & (e > t)).sum(), ((a > t - W) & (a <= t)).sum(),
                   ((e > t - W) & (e <= t)).sum(), (s - a)[rs].mean() if rs.any() else 0, float(rs.any()),
                   (t - a[wm]).mean() if wm.any() else 0, defn.baseline_staff[k]]
            assert np.allclose(got[k, :8], exp), (t, k)


def test_status_levels():
    assert [status_level(q) for q in (0, 1, 2, 3, 4, 5, 9)] == [0, 0, 1, 1, 2, 3, 3]


def test_both_modes_execute_with_identical_patients(defn, predictor):
    ra = MediFlowRun(defn, predictor, RunConfig(scenario="Busy", seed=9, mode="normal")).run_to_end()
    rb = MediFlowRun(defn, predictor, RunConfig(scenario="Busy", seed=9, mode="ai",
                                                staffing_policy="flexible")).run_to_end()
    assert ra.plans == rb.plans
    assert ra.metrics()["staff_transfers"] == 0
    assert ra.metrics()["patients_arrived"] == rb.metrics()["patients_arrived"]


def test_comparison_formulas():
    rows = []
    for s in range(5):
        for m, w, u, tp in (("normal", 10.0, 0.50, 20.0), ("ai", 8.0, 0.60, 22.0)):
            rows.append(dict(scenario="X", seed=s, mode=m, avg_wait_per_visit_min=w, avg_wait_per_patient_min=w,
                             p90_wait_per_visit_min=w, avg_queue_per_dept=w / 2, max_queue=10, utilization=u,
                             throughput_per_hour=tp, patients_served=100, congestion_incidents=5,
                             critical_dept_minutes=50))
    s = paired_summary(pd.DataFrame(rows)).set_index("metric")
    assert s.loc["avg_wait_per_visit_min", "change_pct"] == pytest.approx(20.0)      # (10-8)/10
    assert s.loc["avg_queue_per_dept", "change_pct"] == pytest.approx(20.0)
    assert s.loc["utilization", "change_pct"] == pytest.approx(10.0)                   # percentage points
    assert s.loc["throughput_per_hour", "change_pct"] == pytest.approx(10.0)
    assert s.loc["congestion_incidents", "change_pct"] == pytest.approx(0.0)
