"""Orchestrates one simulated day for one operating mode.

Modes
-----
``normal``    Mode A - fixed staffing, no predictive intervention.  The GNN may run in
              *shadow* (display + audit only); alerts are observed-state only.
``ai``        Mode B - GNN predictions -> predictive alerts -> dynamic staff re-allocation.
``reactive``  Extra control arm used in the experiments: same allocator, but triggered by a
              plain "queue >= 3" rule instead of the GNN.

Every ``decision_interval`` minutes (default 5) the runner extracts the 11 features,
(optionally) calls the trained GNN, scores older forecasts against what happened, raises
alerts and lets the allocator act.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

import config as C
from dashboard.alerts import AlertConfig, AlertEngine
from simulation.department import HospitalDefinition, low_volume_departments
from simulation.hospital_simulator import HospitalSimulator
from simulation.patient_flow import build_routing, generate_patient_plans, scenario_parameters
from simulation.resource_allocator import AllocatorConfig, ResourceAllocator, check_constraints

MODES = ("normal", "ai", "reactive")
MODE_LABEL = {"normal": "Mode A - Normal operations", "ai": "Mode B - AI-assisted (GNN)",
              "reactive": "Control - reactive queue rule (no GNN)"}


@dataclass
class RunConfig:
    scenario: str = "Normal"
    load: float | None = None            # None -> scenario midpoint (or seeded draw)
    slowdown: float | None = None
    scenario_draw: str = "midpoint"      # "midpoint" (live app) | "draw" (experiments)
    seed: int = 42
    mode: str = "normal"
    duration_hours: float = 13.0
    routing_overrides: dict | None = None
    staff: dict | None = None            # {dept_name: staff}; default = dataset baseline
    min_staff: dict | None = None        # {dept_name: min}
    max_staff: dict | None = None
    decision_interval: int = C.DEFAULT_DECISION_INTERVAL_MIN
    transfer_delay: float = C.DEFAULT_TRANSFER_DELAY_MIN
    cooldown: float = C.DEFAULT_COOLDOWN_MIN
    max_moves: int = C.DEFAULT_MAX_MOVES_PER_CYCLE
    staffing_policy: str = "strict"       # strict: every desk keeps >=1 | flexible: low-volume desks may be emptied
    shadow_gnn: bool = True              # run GNN in Mode A for display/audit only
    alert_cfg: AlertConfig = field(default_factory=AlertConfig)
    alloc_overrides: dict = field(default_factory=dict)

    def resolved_load_slowdown(self):
        load, slow = scenario_parameters(self.scenario, self.seed, self.scenario_draw)
        return (self.load if self.load is not None else load,
                self.slowdown if self.slowdown is not None else slow)


class MediFlowRun:
    def __init__(self, defn: HospitalDefinition, predictor, cfg: RunConfig):
        assert cfg.mode in MODES
        assert 15 % cfg.decision_interval == 0, "decision interval must divide 15 minutes"
        self.defn, self.predictor, self.cfg = defn, predictor, cfg
        n = defn.n
        names = defn.names
        self.load, self.slowdown = cfg.resolved_load_slowdown()

        routing, _ = build_routing(defn, cfg.routing_overrides)
        self.plans = generate_patient_plans(defn, self.load, cfg.seed, routing)

        staff = [int((cfg.staff or {}).get(nm, defn.baseline_staff[i])) for i, nm in enumerate(names)]
        mn = [int((cfg.min_staff or {}).get(nm, C.DEFAULT_MIN_STAFF)) for nm in names]
        mx = [int((cfg.max_staff or {}).get(nm, max(C.DEFAULT_MAX_STAFF, staff[i]))) for i, nm in enumerate(names)]
        if cfg.staffing_policy == "flexible":
            lv = set(low_volume_departments(defn))
            mn = [0 if (nm in lv and not (cfg.min_staff or {}).get(nm)) else m for nm, m in zip(names, mn)]
        mn = [min(m, s) for m, s in zip(mn, staff)]
        end = C.START_MIN + cfg.duration_hours * 60
        self.sim = HospitalSimulator(defn, self.plans, staff, slowdown=self.slowdown,
                                     transfer_delay_min=cfg.transfer_delay, start_min=C.START_MIN,
                                     end_min=end, min_staff=mn, max_staff=mx)
        # AI arm: the GNN's own frozen decision threshold is the only meaningful cut-off for its
        # (uncalibrated) score, so a donor is vetoed only if the GNN *flags* it; an observed-queue
        # safety net (>=3) covers forecast misses.  Both chosen on tuning seeds 1-20, see README.
        alloc_kw = {}
        if cfg.mode == "ai":
            alloc_kw = {"donor_max_score": float(predictor.threshold),
                        "observed_trigger": C.AI_OBSERVED_TRIGGER}
        alloc_kw.update(cfg.alloc_overrides)
        self.allocator = ResourceAllocator(defn, AllocatorConfig(
            cooldown_min=cfg.cooldown, max_moves_per_cycle=cfg.max_moves, **alloc_kw))
        self.alerts = AlertEngine(defn, cfg.alert_cfg)
        if cfg.mode in ("ai", "reactive"):
            self.sim.on_stockout = self._stockout

        self.next_epoch = C.START_MIN + cfg.decision_interval
        self.prediction = None
        self.pending = deque()                 # (t_pred, flags, scores)
        self.audit = np.zeros((n, 4), dtype=int)       # TP FP FN TN per department
        self.decisions = []
        self.history = []
        self.queue_hist = deque(maxlen=C.WINDOW_MIN // cfg.decision_interval)
        self.constraint_violations = []
        self.ood_events = 0
        self._record(C.START_MIN)

    # ------------------------------------------------------------------ #
    def _stockout(self, d, t):
        """Patient reached an unstaffed desk -> immediate recall (policy arms only)."""
        n = self.sim.n
        if self.cfg.mode == "ai" and self.prediction is not None:
            sc, fl, src, thr = self.prediction.scores, self.prediction.flags, "gnn", self.prediction.threshold
        else:
            q = np.array(self.sim.queue_lengths())
            sc, fl, src, thr = np.minimum(q / C.CONGESTION_QUEUE, 1.0), q >= self.allocator.cfg.reactive_queue, "reactive", None
        dec = self.allocator.emergency_recall(t, self.sim, d, sc, fl, src, thr)
        if dec:
            self.decisions.append(dec)

    def _record(self, t):
        sim = self.sim
        sc = self.prediction.scores if self.prediction is not None else np.full(sim.n, np.nan)
        self.history.append({"t": t, "queue": sim.queue_lengths(), "staff": list(sim.staff),
                             "busy": list(sim.busy), "inbound": list(sim.inbound),
                             "score": list(map(float, sc))})

    def _score_old_predictions(self, t):
        h = C.WINDOW_MIN
        while self.pending and self.pending[0][0] <= t - h + 1e-9:
            t0, flags, _ = self.pending.popleft()
            if abs(t0 + h - t) > 1e-6:      # not aligned with an epoch (cannot happen: 15 % interval == 0)
                continue
            truth = np.array(self.sim.queue_lengths()) >= C.CONGESTION_QUEUE
            for d in range(self.sim.n):
                k = (0 if (flags[d] and truth[d]) else 1 if (flags[d] and not truth[d])
                     else 2 if (not flags[d] and truth[d]) else 3)
                self.audit[d, k] += 1

    def _epoch(self, t):
        sim, cfg = self.sim, self.cfg
        dv = sim.department_view()
        q_prev = self.queue_hist[0] if len(self.queue_hist) == self.queue_hist.maxlen else None
        self._score_old_predictions(t)

        if cfg.mode == "ai" or (cfg.mode == "normal" and cfg.shadow_gnn):
            raw = sim.snapshot_features(t)
            self.prediction = self.predictor.predict(raw, t)
            if self.prediction.ood:
                self.ood_events += 1
            self.pending.append((t, self.prediction.flags.copy(), self.prediction.scores.copy()))
        else:
            self.prediction = None

        use_pred = self.prediction is not None and cfg.mode == "ai"
        self.alerts.evaluate(t, dv, self.prediction if use_pred else None, q_prev)

        if cfg.mode == "ai":
            decs = self.allocator.recommend(t, sim, self.prediction.scores, self.prediction.flags,
                                            source="gnn", threshold=self.prediction.threshold)
        elif cfg.mode == "reactive":
            q = np.array(sim.queue_lengths())
            scores = np.minimum(q / C.CONGESTION_QUEUE, 1.0)
            flags = q >= self.allocator.cfg.reactive_queue
            decs = self.allocator.recommend(t, sim, scores, flags, source="reactive")
        else:
            decs = []
        self.decisions.extend(decs)
        bad = check_constraints(sim)
        if bad:
            self.constraint_violations.append((t, bad))
        self.queue_hist.append(sim.queue_lengths())
        self._record(t)

    def step_to(self, t_target: float):
        t_target = min(t_target, self.sim.end_min)
        while self.next_epoch <= t_target + 1e-9 and self.next_epoch <= self.sim.end_min + 1e-9:
            self.sim.advance_to(self.next_epoch)
            self._epoch(self.next_epoch)
            self.next_epoch += self.cfg.decision_interval
        self.sim.advance_to(t_target)

    def run_to_end(self):
        self.step_to(self.sim.end_min)
        return self

    @property
    def finished(self):
        return self.sim.finished

    # ------------------------------------------------------------------ #
    def metrics(self) -> dict:
        m = self.sim.metrics()
        tp, fp, fn, tn = self.audit.sum(axis=0)
        m["audit"] = {
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "precision": float(tp / (tp + fp)) if tp + fp else float("nan"),
            "recall": float(tp / (tp + fn)) if tp + fn else float("nan"),
            "per_dept": self.audit.tolist(),
        }
        m["mode"] = self.cfg.mode
        m["seed"] = self.cfg.seed
        m["load"], m["slowdown"] = self.load, self.slowdown
        m["constraint_violations"] = len(self.constraint_violations)
        m["ood_epochs"] = self.ood_events
        return m
