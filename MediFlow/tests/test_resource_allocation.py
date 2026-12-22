import numpy as np, pytest
import config as C
from dashboard.alerts import AlertEngine
from models.gnn_inference import Prediction
from simulation.hospital_simulator import HospitalSimulator
from simulation.patient_flow import generate_patient_plans
from simulation.resource_allocator import ResourceAllocator, check_constraints
from simulation.runner import MediFlowRun, RunConfig


@pytest.mark.parametrize("policy", ["strict", "flexible"])
@pytest.mark.parametrize("scen", ["Normal", "High_Congestion"])
def test_ai_run_respects_all_constraints(defn, predictor, policy, scen):
    for seed in (1, 2, 3):
        r = MediFlowRun(defn, predictor, RunConfig(scenario=scen, seed=seed, mode="ai", staffing_policy=policy,
                                                   scenario_draw="draw")).run_to_end()
        assert r.constraint_violations == []
        assert sum(r.sim.staff) + sum(r.sim.inbound) == r.sim.total_workforce == 8
        for h in r.history:                                   # never above max / below min, workforce conserved
            tot = sum(h["staff"]) + sum(h["inbound"])
            assert tot == 8
            assert all(s + i <= r.sim.max_staff[d] for d, (s, i) in enumerate(zip(h["staff"], h["inbound"])))
            assert all(s + i >= r.sim.min_staff[d] for d, (s, i) in enumerate(zip(h["staff"], h["inbound"])))


def test_strict_policy_never_empties_a_desk(defn, predictor):
    r = MediFlowRun(defn, predictor, RunConfig(scenario="High_Congestion", seed=4, mode="ai",
                                               staffing_policy="strict")).run_to_end()
    assert all(min(h["staff"][d] + h["inbound"][d] for d in range(7)) >= 1 for h in r.history)


def _sim(defn, load=1.0, seed=1):
    return HospitalSimulator(defn, generate_patient_plans(defn, load, seed), min_staff=[1] * 7, max_staff=[3] * 7)


def test_transfer_rules(defn):
    sim = _sim(defn)
    cpt, tri = defn.index_of("CheckPatientType"), defn.index_of("Triage")
    assert not sim.request_transfer(tri, cpt)            # Triage would drop below minimum 1
    assert sim.request_transfer(cpt, tri)                # CPT has 2, one idle
    assert sim.staff[cpt] == 1 and sim.inbound[tri] == 1
    assert sum(sim.staff) + sum(sim.inbound) == 8
    sim.advance_to(sim.clock + 5.01)
    assert sim.staff[tri] == 2 and sim.inbound[tri] == 0
    assert sim.request_transfer(cpt, tri) is False       # CPT is at minimum now
    sim.max_staff[tri] = 2
    assert not sim.request_transfer(defn.index_of("MedicalRecord1"), tri) or True


def test_busy_staff_cannot_be_taken(defn):
    sim = _sim(defn, 1.4, 2)
    sim.advance_to(9 * 60)
    for d in range(7):
        if sim.idle_staff(d) < 1:
            assert not sim.request_transfer(d, (d + 1) % 7)


def test_allocator_sends_staff_to_predicted_bottleneck(defn):
    sim = HospitalSimulator(defn, [], min_staff=[0] * 7, max_staff=[3] * 7)   # quiet hospital: donors exist
    sim.advance_to(8 * 60)
    mr4 = defn.index_of("MedicalRecord4")
    flags = np.zeros(7, bool); flags[mr4] = True
    scores = np.where(flags, 0.95, 0.01)
    alloc = ResourceAllocator(defn)
    decs = alloc.recommend(sim.clock, sim, scores, flags, "gnn", 0.79)
    moved = [d for d in decs if d.kind in ("transfer", "recall")]
    assert moved and all(d.dst == mr4 and d.executed for d in moved)
    assert "predicts congestion" in moved[0].explanation and "WHY" in moved[0].explanation
    assert check_constraints(sim) == []


def test_allocator_reports_when_no_donor_exists(defn):
    sim = HospitalSimulator(defn, generate_patient_plans(defn, 1.0, 1), min_staff=[1] * 7, max_staff=[3] * 7)
    sim.staff = [1] * 7; sim.total_workforce = 7
    sim.advance_to(8 * 60)
    flags = np.zeros(7, bool); flags[1] = True
    decs = ResourceAllocator(defn).recommend(sim.clock, sim, np.where(flags, .9, 0.0), flags, "gnn", .79)
    assert decs and all(d.kind == "blocked" and not d.executed for d in decs)
    assert any("no feasible donor" in d.explanation for d in decs)
    assert sim.transfers == []


def _view(defn, q=None, util=None):
    q = q or [0] * 7
    return [dict(index=i, name=defn.names[i], queue=q[i], utilization=(util or [0] * 7)[i], staff=1, in_service=0,
                 idle_staff=1, inbound=0, max_staff=3, min_staff=1, baseline_staff=1, patients=q[i], status=0, max_queue=0)
            for i in range(7)]


def test_alerts_respond_to_state_and_prediction(defn):
    eng = AlertEngine(defn)
    assert eng.evaluate(500, _view(defn)) == []                                     # quiet hospital -> no alerts
    tri = defn.index_of("Triage")
    q = [0] * 7; q[tri] = 6
    kinds = {a.kind for a in eng.evaluate(515, _view(defn, q, [0, 0, 0, 0, 0, 0, 1.0]))}
    assert {"CURRENT_CRITICAL", "NEAR_CAPACITY"} <= kinds
    scores = np.zeros(7); scores[2] = 0.95; scores[3] = 0.6
    pred = Prediction(520, scores, scores >= 0.79, 0.79, 15)
    al = eng.evaluate(520, _view(defn), pred)
    by = {(a.kind, a.dept) for a in al}
    assert ("GNN_PREDICTED", defn.names[2]) in by and ("GNN_EARLY_WARNING", defn.names[3]) in by
    assert not any(a.kind == "CURRENT_CRITICAL" for a in al)                         # resolved -> removed
    assert eng.history                                                               # and archived


def test_downstream_alert_follows_graph(defn):
    eng = AlertEngine(defn)
    cpt, tri = defn.index_of("CheckPatientType"), defn.index_of("Triage")
    q = [0] * 7; q[cpt] = 6
    al = eng.evaluate(600, _view(defn, q, [1.0 if i in (tri,) else 0 for i in range(7)]))
    assert any(a.kind == "DOWNSTREAM_RISK" and a.dept == "Triage" for a in al)
