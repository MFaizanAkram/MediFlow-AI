"""Hospital definition: departments, patient-flow graph, routing and arrival profile.

All of it is *derived from the supplied dataset files*:

* department names / node order .......... ``graph_nodes.csv``
* service times and baseline server counts ``service_configuration.csv``
* directed patient-flow connections ....... ``graph_edges.csv`` (also re-derived from
  the raw patient journeys in ``service_events_clean.csv`` and cross-checked)
* routing probabilities ................... transition counts / visits per department
* arrival hour profile and base volume .... entry events in ``service_events_clean.csv``

The raw file also lists an ``OutPatientDepartment`` service that has no timestamps; the
project (graph, model) excludes it and so does MediFlow - seven services only.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config as C


@dataclass(frozen=True)
class DepartmentSpec:
    index: int
    name: str
    median_service_min: float
    baseline_staff: int            # "servers" in service_configuration.csv
    slowdown_applies: bool         # Triage and MedicalRecord4 in the dataset generator


@dataclass
class HospitalDefinition:
    departments: list
    edge_counts: np.ndarray        # (n, n) observed transition counts (graph_edges.csv)
    visit_counts: np.ndarray       # (n,) number of patient visits per department
    routing: np.ndarray            # (n, n) P(next = j | finished i)
    exit_prob: np.ndarray          # (n,) P(patient leaves hospital pathway after i)
    hour_probs: dict               # {hour: probability} of entering the hospital
    base_patients: int             # patients/day in the source data (load multiplier = 1)
    route_templates: Counter = field(default_factory=Counter)
    entry_index: int = 0
    assumptions: list = field(default_factory=list)

    # -- convenience ------------------------------------------------------ #
    @property
    def names(self):
        return [d.name for d in self.departments]

    @property
    def n(self):
        return len(self.departments)

    def index_of(self, name: str) -> int:
        return self.names.index(name)

    @property
    def baseline_staff(self):
        return [d.baseline_staff for d in self.departments]

    def edges(self):
        """Directed edges [(src_idx, dst_idx, count, prob)]."""
        out = []
        for i in range(self.n):
            for j in range(self.n):
                if self.edge_counts[i, j] > 0:
                    out.append((i, j, int(self.edge_counts[i, j]), float(self.routing[i, j])))
        return out

    def upstream(self, j: int, min_prob: float = 0.0):
        """[(i, p)] departments that route to j with probability > min_prob."""
        return [(i, float(self.routing[i, j])) for i in range(self.n)
                if self.routing[i, j] > min_prob]

    def downstream(self, i: int, min_prob: float = 0.0):
        return [(j, float(self.routing[i, j])) for j in range(self.n)
                if self.routing[i, j] > min_prob]


def load_hospital_definition(data_dir=C.DATA_DIR, artifact_dir=C.ARTIFACT_DIR) -> HospitalDefinition:
    nodes = pd.read_csv(artifact_dir / "graph_nodes.csv").sort_values("node_id")
    names = nodes["service"].tolist()
    idx = {n: i for i, n in enumerate(names)}
    cfg = pd.read_csv(artifact_dir / "service_configuration.csv").set_index("service")
    edges = pd.read_csv(artifact_dir / "graph_edges.csv")

    specs = [DepartmentSpec(
        index=i, name=n,
        median_service_min=float(cfg.loc[n, "median_service_minutes"]),
        baseline_staff=int(cfg.loc[n, "servers"]),
        slowdown_applies=n in C.SLOWDOWN_SERVICES) for i, n in enumerate(names)]

    # ---- raw journeys: route templates, visit counts, arrival profile ------ #
    ev = pd.read_csv(data_dir / "service_events_clean.csv")
    ev["arrival_time"] = pd.to_datetime(ev["arrival_time"], errors="coerce")
    ev = ev.dropna(subset=["arrival_time"]).sort_values(["patient_id", "arrival_time"])
    ev = ev[ev["service"].isin(names)]          # drops OutPatientDepartment (no timestamps)
    routes = []
    for _, g in ev.groupby("patient_id"):
        path = g["service"].tolist()
        if path[0] == C.ENTRY_SERVICE:
            routes.append(tuple(path))
    templates = Counter(routes)
    base_patients = len(routes)

    visits = np.zeros(len(names))
    trans = np.zeros((len(names), len(names)))
    for path, cnt in templates.items():
        for s in path:
            visits[idx[s]] += cnt
        for a, b in zip(path[:-1], path[1:]):
            if a != b:
                trans[idx[a], idx[b]] += cnt

    # cross-check with the supplied graph_edges.csv (single source of truth for the model)
    edge_counts = np.zeros_like(trans)
    for _, r in edges.iterrows():
        edge_counts[int(r.source_id), int(r.target_id)] = r.transition_count
    if not np.array_equal(edge_counts, trans):
        raise ValueError("graph_edges.csv does not match transitions derived from the raw journeys")

    routing = np.divide(edge_counts, visits[:, None], out=np.zeros_like(edge_counts),
                        where=visits[:, None] > 0)
    exit_prob = 1.0 - routing.sum(axis=1)
    exit_prob[exit_prob < 1e-12] = 0.0

    entries = ev[ev["service"] == C.ENTRY_SERVICE].drop_duplicates("patient_id")
    hc = entries["arrival_time"].dt.hour.value_counts().sort_index()
    hour_probs = (hc / hc.sum()).to_dict()

    assumptions = [
        "Routing is a first-order Markov chain estimated from transition counts / visits "
        "(reproduces the observed route templates exactly).",
        "Patients enter at CheckPatientType; hour of entry follows the empirical hourly profile.",
        "Service time ~ lognormal(median from service_configuration.csv, sigma=0.35); "
        "Triage and MedicalRecord4 are multiplied by the scenario 'slowdown' factor.",
        "Walking time between desks ~ Uniform(0.5, 3.0) min.  Queues are FIFO, one patient per staff member.",
        "'Staff' = servers in service_configuration.csv (the dataset has no separate "
        "bed/space capacity, so department capacity = number of concurrently serving staff).",
    ]
    return HospitalDefinition(
        departments=specs, edge_counts=edge_counts, visit_counts=visits, routing=routing,
        exit_prob=exit_prob, hour_probs=hour_probs, base_patients=base_patients,
        route_templates=templates, entry_index=idx[C.ENTRY_SERVICE], assumptions=assumptions)


def low_volume_departments(defn: HospitalDefinition, max_busy_fraction: float = 0.15):
    """Departments whose expected busy fraction (visits x mean service over the 10-hour arrival
    window, per baseline staff member) is below ``max_busy_fraction`` at load 1.0.  Data-driven:
    these are the desks where a dedicated person is idle most of the day."""
    window = (max(defn.hour_probs) + 1 - min(defn.hour_probs)) * 60.0
    out = []
    for d in defn.departments:
        mean_s = d.median_service_min * float(np.exp(C.SERVICE_TIME_SIGMA ** 2 / 2))
        frac = defn.visit_counts[d.index] * mean_s / (window * d.baseline_staff)
        if frac < max_busy_fraction:
            out.append(d.name)
    return out


def status_level(queue_len: int) -> int:
    """0=Normal, 1=Moderate, 2=High, 3=Critical (queue-based; Critical == dataset 'congested')."""
    lvl = 0
    for k, (_, qmin, _) in enumerate(C.STATUS_LEVELS):
        if queue_len >= qmin:
            lvl = k
    return lvl


def status_name(level: int) -> str:
    return C.STATUS_LEVELS[level][0]


def status_color(level: int) -> str:
    return C.STATUS_LEVELS[level][2]
