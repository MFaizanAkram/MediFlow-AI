"""Congestion-aware staff re-allocation.

The allocator is a transparent rule-based policy that is *driven by the GNN's output*.

1. RECEIVERS  - departments the GNN predicts will be congested in 15 min (score >= the frozen
                threshold) or that are congested right now; closed desks that patients are
                about to reach (graph look-ahead); departments that lent staff and now show
                rising risk (reclaim baseline).
2. DONORS     - departments with an *idle* staff member that pass every safety check:
                 * own GNN risk is low and no queue,
                 * stays above its minimum staffing,
                 * capacity check - observed arrival rate x mean service time divided by the
                   remaining staff stays below ``donor_max_util_after``.  The GNN cannot answer
                   "what if I remove a server?" (it never saw staffing change in training), so this
                   counter-factual is checked explicitly,
                 * graph look-ahead - patients queued/in service upstream or walking towards the
                   department do not need it in the next minutes,
                 * its upstream departments are not congested (flow about to arrive).
3. A move takes ``transfer_delay`` minutes (the person is unavailable meanwhile).  The donor is
   then in cooldown (default 30 min) and the receiver in a short cooldown (10 min).

Hard constraints (re-checked by :func:`check_constraints`, also used in the tests):
* total workforce is conserved (staff in departments + staff in transit == total),
* min_staff[d] <= staff[d] + inbound[d] <= max_staff[d] for every department,
* only idle staff can leave a department (nobody abandons a patient mid-service).

The same class drives the *reactive control arm* (``source="reactive"``): identical rules and safety
checks, but the risk signal is simply "queue >= 3" instead of the GNN.  This separates "does
re-allocation help?" from "does the GNN add anything over a simple queue rule?".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import config as C


@dataclass
class AllocatorConfig:
    cooldown_min: float = C.DEFAULT_COOLDOWN_MIN              # donors
    receiver_cooldown_min: float = 10.0
    max_moves_per_cycle: int = C.DEFAULT_MAX_MOVES_PER_CYCLE
    warn_score: float = C.WARN_SCORE
    donor_max_score: float = C.DONOR_MAX_SCORE
    donor_max_util_after: float = C.DONOR_MAX_UTIL_AFTER
    reactive_queue: int = C.REACTIVE_QUEUE_TRIGGER
    protect_downstream: bool = True
    downstream_min_prob: float = 0.20
    restore_baseline: bool = False
    observed_trigger: int | None = None     # AI arm safety net: queue >= N also counts as a need
    inflow_open_threshold: float = 0.5      # expected patients that justify re-opening a closed desk
    closure_max_recent_arrivals: int = 0    # a desk may only be emptied if nobody arrived in last 15 min


@dataclass
class Decision:
    time: float
    kind: str                      # "transfer" | "restore" | "recall" | "blocked"
    src: int | None
    dst: int | None
    summary: str
    explanation: str
    evidence: dict = field(default_factory=dict)
    executed: bool = False


class ResourceAllocator:
    def __init__(self, defn, cfg: AllocatorConfig | None = None):
        self.defn = defn
        self.cfg = cfg or AllocatorConfig()
        self.last_donated: dict = {}
        self.last_received: dict = {}
        self._last_blocked: dict = {}
        self.log: list = []

    # ---- flow look-ahead helpers (observable quantities only) -------------- #
    def mean_service_min(self, sim, d):
        spec = self.defn.departments[d]
        m = spec.median_service_min * float(np.exp(C.SERVICE_TIME_SIGMA ** 2 / 2))
        return m * (sim.slowdown if spec.slowdown_applies else 1.0)

    def offered_load(self, sim, d, t):
        """Staff-equivalents of work that arrived during the last window."""
        return sim.recent_arrival_count(d, t) / C.WINDOW_MIN * self.mean_service_min(sim, d)

    def expected_inflow(self, sim, d):
        """Patients heading to ``d``: walking there now + upstream patients x P(route)."""
        x = float(sim.transit_into(d))
        for u in range(self.defn.n):
            if u != d:
                x += (len(sim.queue[u]) + sim.busy[u]) * float(self.defn.routing[u, d])
        return x

    # ------------------------------------------------------------------ #
    def _ctx(self, t, sim, scores, flags, source, threshold):
        n = self.defn.n
        return {"t": t, "sim": sim, "scores": np.asarray(scores, float),
                "flags": np.asarray(flags, bool), "source": source, "threshold": threshold, "n": n,
                "eff": [sim.effective_staff(d) for d in range(n)],
                "q": sim.queue_lengths(), "busy": list(sim.busy)}

    def _risk_txt(self, c, d):
        if c["source"] == "gnn":
            return f"GNN risk {c['scores'][d]:.2f} (cut-off {c['threshold']:.2f})"
        return f"queue {c['q'][d]} (trigger >= {self.cfg.reactive_queue})"

    def _donor_check(self, c, e, receiver_set, relaxed=False):
        cfg, sim, defn, t = self.cfg, c["sim"], self.defn, c["t"]
        names = defn.names
        eff, q, busy, scores, flags = c["eff"], c["q"], c["busy"], c["scores"], c["flags"]
        if e in receiver_set:
            return False, "itself needs staff"
        if eff[e] - 1 < sim.min_staff[e]:
            return False, f"at minimum staffing ({sim.min_staff[e]})"
        if sim.idle_staff(e) < 1:
            return False, "no idle staff member"
        if not relaxed and t - self.last_donated.get(e, -1e9) < cfg.cooldown_min:
            return False, "recent transfer (cooldown)"
        if q[e] > 0:
            return False, f"has {q[e]} waiting"
        if flags[e] or scores[e] >= cfg.donor_max_score:
            return False, f"own risk too high ({self._risk_txt(c, e)})"
        rem = eff[e] - 1
        cap = 0.9 if relaxed else cfg.donor_max_util_after
        load = self.offered_load(sim, e, t)
        if rem == 0:
            if busy[e] > 0:
                return False, "still serving a patient"
            infl = self.expected_inflow(sim, e)
            if infl >= cfg.inflow_open_threshold:
                return False, f"{infl:.1f} patients expected to arrive"
            if sim.recent_arrival_count(e, t) > cfg.closure_max_recent_arrivals:
                return False, "patients arrived in the last 15 min"
        else:
            if busy[e] / rem > cap:
                return False, "would become overloaded"
            if load / rem > cap:
                return False, f"arrival load {load:.2f} staff-equiv. too high for remaining {rem}"
        if cfg.protect_downstream:
            for u, p in defn.upstream(e, cfg.downstream_min_prob - 1e-12):
                if u != e and (flags[u] or q[u] >= C.CONGESTION_QUEUE):
                    return False, f"upstream {names[u]} is congested and routes {p:.0%} here"
        return True, ""

    def _execute(self, c, src, dst, kind, why, apply):
        sim, names = c["sim"], self.defn.names
        t, eff, q, busy, scores = c["t"], c["eff"], c["q"], c["busy"], c["scores"]
        ok = sim.request_transfer(src, dst, t) if apply else True
        if not ok:
            return None
        eff[src] -= 1
        eff[dst] += 1
        self.last_donated[src] = t
        self.last_received[dst] = t
        expl = (f"Move 1 staff {names[src]} -> {names[dst]} (arrives in {sim.transfer_delay:.0f} min). "
                f"WHY {names[dst]}: {why}. Staff will be {eff[dst]} (max {sim.max_staff[dst]}). "
                f"WHY {names[src]} can spare one: queue 0, utilisation {busy[src] / max(eff[src] + 1, 1):.0%}, "
                f"arrival load {self.offered_load(sim, src, t):.2f} staff-equiv., "
                f"{self._risk_txt(c, src)}; keeps {eff[src]} >= minimum {sim.min_staff[src]}.")
        return Decision(t, kind, src, dst, f"{names[src]} -> {names[dst]}", expl,
                        {"dst_score": float(scores[dst]), "dst_queue": q[dst],
                         "src_score": float(scores[src]), "src_queue": q[src]}, executed=bool(apply))

    # ------------------------------------------------------------------ #
    def recommend(self, t, sim, scores, flags, source="gnn", threshold=None, apply=True):
        cfg, defn = self.cfg, self.defn
        n, names = defn.n, defn.names
        c = self._ctx(t, sim, scores, flags, source, threshold)
        eff, q, base = c["eff"], c["q"], defn.baseline_staff
        scores, flags = c["scores"], c["flags"]
        src_label = "GNN" if source == "gnn" else "queue rule"

        needs = []
        for d in range(n):
            if eff[d] >= sim.max_staff[d]:
                continue
            inflow = self.expected_inflow(sim, d) if eff[d] == 0 else 0.0
            unstaffed = eff[d] == 0 and q[d] > 0
            critical = q[d] >= C.CONGESTION_QUEUE
            predicted = bool(flags[d])
            deficit = eff[d] < base[d]
            warn = scores[d] >= cfg.warn_score
            if unstaffed:
                prio, why = 5, f"desk has no staff while {q[d]} patient(s) wait"
            elif eff[d] == 0 and inflow >= cfg.inflow_open_threshold:
                prio, why = 4, (f"desk is closed but ~{inflow:.1f} patient(s) queued/walking upstream "
                                f"are routed here")
            elif predicted and critical:
                prio, why = 3, f"congested now (queue {q[d]}) and {src_label} expects it to persist"
            elif predicted:
                prio, why = 3, f"{src_label} predicts congestion in {C.WINDOW_MIN} min - {self._risk_txt(c, d)}"
            elif critical:
                prio, why = 2, f"congested now (queue {q[d]} >= {C.CONGESTION_QUEUE})"
            elif source == "gnn" and cfg.observed_trigger is not None and q[d] >= cfg.observed_trigger:
                prio, why = 2, f"observed queue {q[d]} >= safety-net trigger {cfg.observed_trigger} (GNN risk {scores[d]:.2f})"
            elif deficit and eff[d] > 0 and (warn or q[d] >= 2):
                prio, why = 1, f"below its baseline staffing ({eff[d]} < {base[d]}) and load is rising"
            else:
                continue
            if prio < 4 and t - self.last_received.get(d, -1e9) < cfg.receiver_cooldown_min:
                continue
            needs.append((prio, float(scores[d]), q[d], d, why))
        needs.sort(reverse=True)
        receiver_set = {x[3] for x in needs}

        decisions, used = [], set()
        for prio, _, _, dst, why in needs:
            if len(used) >= cfg.max_moves_per_cycle:
                break
            cands, reasons = [], {}
            for e in range(n):
                if e == dst or e in used:
                    continue
                ok, r = self._donor_check(c, e, receiver_set, relaxed=prio >= 4)
                if ok:
                    cands.append(e)
                else:
                    reasons[names[e]] = r
            if not cands:
                if t - self._last_blocked.get(dst, -1e9) >= C.WINDOW_MIN:
                    self._last_blocked[dst] = t
                    detail = "; ".join(f"{k}: {v}" for k, v in reasons.items())
                    decisions.append(Decision(
                        t, "blocked", None, dst, f"No transfer possible to {names[dst]}",
                        f"{names[dst]} needs staff ({why}) but no feasible donor - {detail}.",
                        {"dst_score": float(scores[dst])}, executed=False))
                continue
            cands.sort(key=lambda e: (scores[e], c["busy"][e] / max(eff[e], 1), -eff[e]))
            dec = self._execute(c, cands[0], dst, "recall" if prio >= 4 else "transfer", why, apply)
            if dec:
                used.add(cands[0])
                decisions.append(dec)

        if cfg.restore_baseline and not needs and len(used) < cfg.max_moves_per_cycle:
            below = [r for r in range(n) if 0 < eff[r] < base[r]]
            for e in range(n):
                if not below or len(used) >= cfg.max_moves_per_cycle:
                    break
                if eff[e] > base[e] and e not in used and self._donor_check(c, e, set())[0]:
                    r = below.pop(0)
                    dec = self._execute(c, e, r, "restore", f"returning borrowed staff (baseline {base[r]})", apply)
                    if dec:
                        used.add(e)
                        decisions.append(dec)
        self.log.extend(decisions)
        return decisions

    def emergency_recall(self, t, sim, d, scores, flags, source="gnn", threshold=None):
        """A patient just arrived at an unstaffed desk: bring somebody immediately."""
        c = self._ctx(t, sim, scores, flags, source, threshold)
        names = self.defn.names
        cands = [e for e in range(sim.n) if e != d and self._donor_check(c, e, set(), relaxed=True)[0]]
        if not cands:
            return None
        cands.sort(key=lambda e: (c["scores"][e], c["busy"][e] / max(c["eff"][e], 1), -c["eff"][e]))
        dec = self._execute(c, cands[0], d, "recall",
                            f"patient arrived at an unstaffed desk ({names[d]})", True)
        if dec:
            self.log.append(dec)
        return dec


def check_constraints(sim) -> list:
    """Return a list of violated hard constraints (empty list == feasible)."""
    v = []
    in_dept, in_transit = sum(sim.staff), sum(sim.inbound)
    if in_dept + in_transit != sim.total_workforce:
        v.append(f"workforce not conserved: {in_dept}+{in_transit} != {sim.total_workforce}")
    for d in range(sim.n):
        eff = sim.effective_staff(d)
        name = sim.defn.names[d]
        if sim.staff[d] < 0:
            v.append(f"{name}: negative staff")
        if eff > sim.max_staff[d]:
            v.append(f"{name}: {eff} > max {sim.max_staff[d]}")
        if eff < sim.min_staff[d]:
            v.append(f"{name}: {eff} < min {sim.min_staff[d]}")
        if sim.busy[d] > sim.staff[d]:
            v.append(f"{name}: busy {sim.busy[d]} > staff {sim.staff[d]}")
    return v
