"""Patient arrival and routing, with *common random numbers*.

For a given ``(seed, load, routing)`` the list of :class:`PatientPlan` objects is fully
determined: arrival time, route through the graph, one standard-normal draw per
service step (-> service duration) and one uniform per walk between desks.
Both simulation modes receive the *same* plans, so the only thing that differs
between "Normal" and "AI-assisted" is the staffing policy - not luck.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import config as C
from simulation.department import HospitalDefinition

MAX_STEPS = 8


@dataclass(frozen=True)
class PatientPlan:
    pid: int
    arrival: float                 # minutes from midnight
    path: tuple                    # department indices, in visiting order
    z: tuple                       # N(0,1) draw per step  (service duration)
    travel: tuple                  # walking time after each step (min)


def build_routing(defn: HospitalDefinition, overrides: dict | None = None):
    """Return (routing_matrix, exit_prob) after optional probability overrides.

    ``overrides = {"Triage": {"Fill_Information": 0.2, "MedicalRecord1": 0.6, ...}}``
    Only *existing* graph edges can be re-weighted (no invented connections).  Weights for
    a department are re-normalised over its existing out-edges so that the exit
    probability of that department is unchanged.
    """
    P = defn.routing.copy()
    if overrides:
        for src_name, weights in overrides.items():
            i = defn.index_of(src_name)
            allowed = [j for j in range(defn.n) if defn.edge_counts[i, j] > 0]
            w = np.zeros(defn.n)
            for dst_name, val in weights.items():
                j = defn.index_of(dst_name)
                if j not in allowed:
                    raise ValueError(f"{src_name}->{dst_name} is not a connection in the hospital graph")
                w[j] = max(float(val), 0.0)
            if w.sum() <= 0:
                raise ValueError(f"routing weights for {src_name} sum to zero")
            P[i, :] = 0.0
            P[i, :] = w / w.sum() * (1.0 - defn.exit_prob[i])
    return P, 1.0 - P.sum(axis=1)


def generate_patient_plans(defn: HospitalDefinition, load: float, seed: int,
                           routing: np.ndarray | None = None,
                           n_patients: int | None = None) -> list:
    """Poisson daily volume = base_patients * load; hour from empirical profile."""
    rng = np.random.default_rng(seed)
    P = defn.routing if routing is None else routing
    n = int(rng.poisson(defn.base_patients * load)) if n_patients is None else int(n_patients)

    hours = np.array(sorted(defn.hour_probs))
    probs = np.array([defn.hour_probs[h] for h in hours])
    arr_hour = rng.choice(hours, size=n, p=probs / probs.sum())
    arrivals = arr_hour * 60.0 + rng.uniform(0, 60, size=n)
    u_route = rng.random((n, MAX_STEPS))
    z = rng.standard_normal((n, MAX_STEPS))
    travel = rng.uniform(*C.TRAVEL_TIME_RANGE, size=(n, MAX_STEPS))

    order = np.argsort(arrivals, kind="stable")
    cum = np.cumsum(P, axis=1)
    plans = []
    for new_pid, k in enumerate(order):
        cur = defn.entry_index
        path = [cur]
        for step in range(MAX_STEPS - 1):
            r = u_route[k, step]
            if r >= cum[cur, -1]:          # leaves pathway
                break
            nxt = int(np.searchsorted(cum[cur], r, side="right"))
            path.append(nxt)
            cur = nxt
        plans.append(PatientPlan(pid=new_pid, arrival=float(arrivals[k]), path=tuple(path),
                                 z=tuple(z[k, :len(path)]), travel=tuple(travel[k, :len(path)])))
    return plans


def scenario_parameters(name: str, seed: int, mode: str = "midpoint"):
    """Return (load, slowdown) for a named dataset scenario.

    ``midpoint`` -> deterministic mid value (live app presets);
    ``draw``     -> uniform draw from the dataset ranges, keyed by seed (batch experiments,
                    identical to how the dataset's runs vary day to day).
    """
    s = C.SCENARIOS[name]
    if mode == "midpoint":
        return float(np.mean(s["load"])), float(np.mean(s["slowdown"]))
    rng = np.random.default_rng(10_000 + seed)
    return float(rng.uniform(*s["load"])), float(rng.uniform(*s["slowdown"]))
