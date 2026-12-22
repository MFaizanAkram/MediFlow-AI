"""Discrete-event simulation of patient flow through the seven MediFlow services.

* Event-driven (heap) engine; FIFO queue per department; one patient per staff member.
* Staff counts can change during the run through :meth:`request_transfer`
  (staff are unavailable while "in transit").
* Metrics are integrated *exactly* between events (no sampling error).
* :meth:`snapshot_features` returns the 11 raw GNN input features per department,
  computed with the **same definitions** as the dataset notebook (Step 10); a test
  verifies them against the original event logs.
"""
from __future__ import annotations

import heapq
from collections import deque

import numpy as np

import config as C
from simulation.department import HospitalDefinition, status_level
from simulation.patient_flow import PatientPlan

EV_STAFF_ARRIVE, EV_SERVICE_END, EV_ARRIVE = 0, 1, 2
FEATURES = ["current_queue", "active_patients", "recent_arrivals", "recent_completions",
            "mean_recent_wait", "wait_observed", "mean_waiting_age", "server_capacity",
            "utilization", "time_sin", "time_cos"]


class HospitalSimulator:
    def __init__(self, defn: HospitalDefinition, plans: list, staff: list | None = None, *,
                 slowdown: float = 1.0, transfer_delay_min: float = C.DEFAULT_TRANSFER_DELAY_MIN,
                 start_min: float = C.START_MIN, end_min: float = C.END_MIN,
                 min_staff: list | None = None, max_staff: list | None = None,
                 record_events: bool = False):
        self.defn = defn
        self.record_events = record_events
        self.on_stockout = None                      # callback(dept, t): patient arrived at an unstaffed desk
        self.event_log = []                          # (dept, pid, arrive, start, exit) if recording
        self.n = defn.n
        self.slowdown = float(slowdown)
        self.transfer_delay = float(transfer_delay_min)
        self.start_min, self.end_min = float(start_min), float(end_min)
        self.clock = self.start_min
        self.plans = {p.pid: p for p in plans}
        self.n_patients = len(plans)

        self.staff = list(staff) if staff is not None else list(defn.baseline_staff)
        self.total_workforce = sum(self.staff)
        self.min_staff = list(min_staff) if min_staff is not None else [0] * self.n
        self.max_staff = list(max_staff) if max_staff is not None else [self.total_workforce] * self.n
        self.inbound = [0] * self.n                 # staff on their way to each department
        self.busy = [0] * self.n
        self.queue = [deque() for _ in range(self.n)]    # (pid, step, t_arrive)

        # event machinery
        self._heap, self._seq = [], 0
        for p in plans:
            if p.arrival >= self.start_min:
                self._push(p.arrival, EV_ARRIVE, p.pid, 0, 0)

        # rolling windows for GNN features
        self._arr_log = [deque() for _ in range(self.n)]
        self._comp_log = [deque() for _ in range(self.n)]
        self._start_log = [deque() for _ in range(self.n)]   # (t_start, wait)

        # exact integrals / counters for metrics
        self._q_int = np.zeros(self.n)
        self._busy_int = np.zeros(self.n)
        self._staff_int = np.zeros(self.n)
        self._crit_int = np.zeros(self.n)
        self._status_int = np.zeros((self.n, len(C.STATUS_LEVELS)))
        self.max_queue = np.zeros(self.n, dtype=int)
        self.incidents = np.zeros(self.n, dtype=int)
        self.arrivals_count = np.zeros(self.n, dtype=int)
        self.completions_count = np.zeros(self.n, dtype=int)

        # patient-level book-keeping
        self.visit_waits = [[] for _ in range(self.n)]       # wait per started visit
        self.p_wait = {}                                      # pid -> accumulated queue wait
        self.p_first_arrival = {}
        self.completed = []                                   # (pid, t_done, journey_min, total_wait)
        self.transit = {}                                     # pid -> (src, dst, t0, t1)
        self.recent_departures = deque()                      # (pid, src, t_exit)
        self.transfers = []                                   # executed staff moves
        self.history = []                                     # time series, appended by caller

    # ------------------------------------------------------------------ #
    # engine internals
    # ------------------------------------------------------------------ #
    def _push(self, t, kind, a, b, c):
        self._seq += 1
        heapq.heappush(self._heap, (t, self._seq, kind, a, b, c))

    def _integrate(self, t):
        dt = t - self.clock
        if dt <= 0:
            return
        for d in range(self.n):
            q = len(self.queue[d])
            self._q_int[d] += q * dt
            self._busy_int[d] += self.busy[d] * dt
            self._staff_int[d] += self.staff[d] * dt
            if q >= C.CONGESTION_QUEUE:
                self._crit_int[d] += dt
            self._status_int[d, status_level(q)] += dt
        self.clock = t

    def _trim(self, log, t):
        lim = t - C.WINDOW_MIN
        while log and (log[0] if not isinstance(log[0], tuple) else log[0][0]) <= lim:
            log.popleft()

    def _duration(self, plan: PatientPlan, step: int, dept: int) -> float:
        spec = self.defn.departments[dept]
        d = spec.median_service_min * float(np.exp(C.SERVICE_TIME_SIGMA * plan.z[step]))
        return d * (self.slowdown if spec.slowdown_applies else 1.0)

    def _try_start(self, d, t):
        q = self.queue[d]
        while q and self.busy[d] < self.staff[d]:
            pid, step, t_arr = q.popleft()
            wait = t - t_arr
            self.visit_waits[d].append(wait)
            self.p_wait[pid] = self.p_wait.get(pid, 0.0) + wait
            self._trim(self._start_log[d], t)
            self._start_log[d].append((t, wait))
            self.busy[d] += 1
            dur = self._duration(self.plans[pid], step, d)
            if self.record_events:
                self.event_log.append((d, pid, t_arr, t, t + dur))
            self._push(t + dur, EV_SERVICE_END, d, pid, step)

    def _process(self, t, kind, a, b, c):
        if kind == EV_ARRIVE:
            pid, step = a, b
            plan = self.plans[pid]
            d = plan.path[step]
            if step == 0:
                self.p_first_arrival[pid] = t
            self.transit.pop(pid, None)
            prev_q = len(self.queue[d])
            self.queue[d].append((pid, step, t))
            self._trim(self._arr_log[d], t)
            self._arr_log[d].append(t)
            self.arrivals_count[d] += 1
            self._try_start(d, t)                         # a free server takes the patient at once
            ql = len(self.queue[d])                       # -> only genuinely waiting patients count
            self.max_queue[d] = max(self.max_queue[d], ql)
            if prev_q < C.CONGESTION_QUEUE <= ql:         # rising edge: <5 -> >=5 = one incident
                self.incidents[d] += 1
            if self.on_stockout is not None and self.staff[d] + self.inbound[d] == 0:
                self.on_stockout(d, t)                    # nobody there and nobody on the way
        elif kind == EV_SERVICE_END:
            d, pid, step = a, b, c
            self.busy[d] -= 1
            self._trim(self._comp_log[d], t)
            self._comp_log[d].append(t)
            self.completions_count[d] += 1
            plan = self.plans[pid]
            if step + 1 < len(plan.path):
                nxt = plan.path[step + 1]
                t_arr = t + plan.travel[step]
                self.transit[pid] = (d, nxt, t, t_arr)
                self._push(t_arr, EV_ARRIVE, pid, step + 1, 0)
            else:
                self.completed.append((pid, t, t - self.p_first_arrival[pid], self.p_wait.get(pid, 0.0)))
                self.recent_departures.append((pid, d, t))
            self._try_start(d, t)
        else:  # EV_STAFF_ARRIVE
            d = a
            self.inbound[d] -= 1
            self.staff[d] += 1
            self._try_start(d, t)

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def advance_to(self, t_target: float):
        t_target = min(float(t_target), self.end_min)
        while self._heap and self._heap[0][0] <= t_target:
            t, _, kind, a, b, c = heapq.heappop(self._heap)
            self._integrate(t)
            self._process(t, kind, a, b, c)
        self._integrate(t_target)
        while self.recent_departures and self.recent_departures[0][2] < t_target - 3:
            self.recent_departures.popleft()

    @property
    def finished(self) -> bool:
        return self.clock >= self.end_min - 1e-9

    def effective_staff(self, d: int) -> int:
        """Staff present + already on their way (what the allocator reasons about)."""
        return self.staff[d] + self.inbound[d]

    def idle_staff(self, d: int) -> int:
        return self.staff[d] - self.busy[d]

    def request_transfer(self, src: int, dst: int, t: float | None = None) -> bool:
        """Move one *idle* staff member src -> dst (unavailable while travelling)."""
        t = self.clock if t is None else t
        if src == dst or self.idle_staff(src) < 1:
            return False
        if self.effective_staff(src) - 1 < self.min_staff[src]:
            return False
        if self.effective_staff(dst) + 1 > self.max_staff[dst]:
            return False
        self.staff[src] -= 1
        self.inbound[dst] += 1
        self._push(t + self.transfer_delay, EV_STAFF_ARRIVE, dst, 0, 0)
        self.transfers.append({"time": t, "src": src, "dst": dst, "arrive": t + self.transfer_delay})
        assert sum(self.staff) + sum(self.inbound) == self.total_workforce
        return True

    # ---- state views ------------------------------------------------- #
    def queue_lengths(self):
        return [len(q) for q in self.queue]

    def recent_arrival_count(self, d: int, t: float | None = None) -> int:
        t = self.clock if t is None else t
        return sum(1 for x in self._arr_log[d] if x > t - C.WINDOW_MIN)

    def recent_arrival_times(self, d: int, minutes: float):
        return [x for x in self._arr_log[d] if x > self.clock - minutes]

    def transit_into(self, d: int) -> int:
        return sum(1 for (_, dst, _, _) in self.transit.values() if dst == d)

    def snapshot_features(self, t: float | None = None) -> np.ndarray:
        """Raw (n, 11) GNN feature matrix at time ``t`` (default: current clock)."""
        t = self.clock if t is None else t
        W = C.WINDOW_MIN
        out = np.zeros((self.n, len(FEATURES)))
        for d in range(self.n):
            q = self.queue[d]
            qlen = len(q)
            arr = sum(1 for x in self._arr_log[d] if x > t - W)
            comp = sum(1 for x in self._comp_log[d] if x > t - W)
            waits = [w for (ts, w) in self._start_log[d] if ts > t - W]
            cap = self.staff[d]
            age = float(np.mean([t - x[2] for x in q])) if qlen else 0.0
            out[d] = [qlen, self.busy[d], arr, comp,
                      float(np.mean(waits)) if waits else 0.0, 1.0 if waits else 0.0, age,
                      cap, (self.busy[d] / cap) if cap > 0 else 0.0,
                      np.sin(2 * np.pi * t / 1440), np.cos(2 * np.pi * t / 1440)]
        return out

    def department_view(self):
        rows = []
        for d, spec in enumerate(self.defn.departments):
            qlen = len(self.queue[d])
            rows.append({
                "index": d, "name": spec.name, "queue": qlen, "in_service": self.busy[d],
                "patients": qlen + self.busy[d], "staff": self.staff[d],
                "idle_staff": self.staff[d] - self.busy[d], "inbound": self.inbound[d],
                "max_staff": self.max_staff[d], "min_staff": self.min_staff[d],
                "baseline_staff": spec.baseline_staff,
                "utilization": (self.busy[d] / self.staff[d]) if self.staff[d] > 0 else 0.0,
                "status": status_level(qlen), "max_queue": int(self.max_queue[d]),
            })
        return rows

    def transit_view(self, t: float | None = None):
        """[(pid, src, dst, fraction)] for patients currently walking between desks."""
        t = self.clock if t is None else t
        out = []
        for pid, (s, d, t0, t1) in self.transit.items():
            if t1 > t0:
                out.append((pid, s, d, min(max((t - t0) / (t1 - t0), 0.0), 1.0)))
        return out

    def departure_view(self, t: float | None = None):
        """[(pid, src, fraction)] patients that just finished (walk to the exit for 3 min)."""
        t = self.clock if t is None else t
        return [(pid, d, min(max((t - te) / 3.0, 0.0), 1.0))
                for pid, d, te in self.recent_departures if t - te <= 3.0]

    # ---- results ------------------------------------------------------ #
    def metrics(self) -> dict:
        """KPIs up to the current clock.  Patients still waiting contribute their wait-so-far
        (right-censored) so that leaving people in the queue cannot flatter a policy."""
        t = self.clock
        elapsed = max(t - self.start_min, 1e-9)
        n = self.n
        waits_by_dept = []
        for d in range(n):
            w = list(self.visit_waits[d]) + [t - x[2] for x in self.queue[d]]
            waits_by_dept.append(w)
        all_w = [x for w in waits_by_dept for x in w]

        # per-patient accumulated wait (including current censored wait)
        p_tot = dict(self.p_wait)
        for d in range(n):
            for pid, _, t_arr in self.queue[d]:
                p_tot[pid] = p_tot.get(pid, 0.0) + (t - t_arr)
        arrived = list(self.p_first_arrival)
        per_patient_wait = [p_tot.get(pid, 0.0) for pid in arrived]

        busy_total, staff_total = self._busy_int.sum(), self._staff_int.sum()
        dept_util = np.divide(self._busy_int, self._staff_int, out=np.zeros(n), where=self._staff_int > 0)
        n_done = len(self.completed)
        return {
            "elapsed_min": elapsed,
            "patients_arrived": len(arrived),
            "patients_served": n_done,                     # completed their whole journey
            "visits_completed": int(self.completions_count.sum()),
            "throughput_per_hour": n_done / (elapsed / 60.0),
            "avg_wait_per_visit_min": float(np.mean(all_w)) if all_w else 0.0,
            "avg_wait_per_patient_min": float(np.mean(per_patient_wait)) if per_patient_wait else 0.0,
            "p90_wait_per_visit_min": float(np.percentile(all_w, 90)) if all_w else 0.0,
            "avg_journey_min": float(np.mean([c[2] for c in self.completed])) if self.completed else 0.0,
            "avg_queue_per_dept": float(self._q_int.sum() / elapsed / n),
            "avg_total_queue": float(self._q_int.sum() / elapsed),
            "max_queue": int(self.max_queue.max()),
            "utilization": float(busy_total / staff_total) if staff_total > 0 else 0.0,
            "congestion_incidents": int(self.incidents.sum()),
            "critical_dept_minutes": float(self._crit_int.sum()),
            "still_in_queue_at_end": int(sum(len(q) for q in self.queue)),
            "staff_transfers": len(self.transfers),
            "dept": {
                "name": self.defn.names,
                "avg_queue": (self._q_int / elapsed).tolist(),
                "max_queue": self.max_queue.tolist(),
                "avg_wait": [float(np.mean(w)) if w else 0.0 for w in waits_by_dept],
                "utilization": dept_util.tolist(),
                "avg_staff": (self._staff_int / elapsed).tolist(),
                "critical_min": self._crit_int.tolist(),
                "incidents": self.incidents.tolist(),
                "visits": [len(w) for w in waits_by_dept],
                "status_minutes": self._status_int.tolist(),
            },
        }
