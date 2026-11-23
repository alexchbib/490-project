"""Synthetic reference and collector interface. Replace collection, not the scheduler."""
from typing import Protocol
import numpy as np
import pandas as pd
from .core import Query


class Collector(Protocol):
    def collect(self, query: Query, step: int) -> dict[int, int]:
        """Return observed directed edge -> category (0 normal, 1 slow, 2 jam).

        Omit unavailable edges. A live adapter must use returned geometry, not assume
        the intended path was followed. One total route duration cannot satisfy this
        edge-category interface.
        """
        ...


class ReplayCollector:
    """The evaluator owns the reference; the policy gets only this collection method."""
    def __init__(self, reference):
        self._reference = reference

    def collect(self, query, step):
        return {edge: int(self._reference[step, edge]) for edge in query.edges}


def synthetic_reference(edge_count, days=12, seed=42):
    """Illustrative hidden traffic categories; no geographic/empirical Beirut claim."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-09-07", periods=days * 96, freq="15min", tz="Asia/Beirut")
    rain = np.zeros(len(times))
    for day in range(days):
        if rng.random() < .45:
            start = day * 96 + int(rng.integers(16, 65))
            rain[start:start + int(rng.integers(8, 24))] = 1
    sensitivity = rng.uniform(.6, 1.5, edge_count)
    phase = rng.uniform(-.7, .7, edge_count)
    latent = rng.normal(0, .12, edge_count)
    reference = np.zeros((len(times), edge_count), dtype=int)
    incident_until = np.zeros(edge_count, dtype=int)
    for step, timestamp in enumerate(times):
        hour = timestamp.hour + timestamp.minute / 60
        peak = (np.exp(-((hour - 8 - phase) / 1.5) ** 2)
                + np.exp(-((hour - 17 - phase) / 2) ** 2))
        if timestamp.dayofweek >= 5:
            peak *= .45
        latent = .85 * latent + rng.normal(0, .12, edge_count)
        starts = rng.random(edge_count) < .002
        incident_until[starts] = step + rng.integers(2, 9, starts.sum())
        score = sensitivity * peak + .35 * rain[step] + latent
        score += (incident_until > step) * 1.4
        reference[step] = np.digitize(score, [.55, 1.2])
    return times, rain, reference
