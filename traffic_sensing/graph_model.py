"""B12: compact refresh probabilities from the policy's available observations only."""
from collections import defaultdict
import math

import pandas as pd

from .graph_features import SCHEMA_VERSION, cell_records, features
from .graph_replay import utc
from .train_collected import positive_probability
from .monitoring_units import observation_id


class RefreshPriorities:
    def __init__(self, artifact, dataset, weather=(), max_age_minutes=120, minimum_probability=.15):
        if (artifact.get("feature_schema_version") != SCHEMA_VERSION
                or artifact.get("graph_version") != dataset["raw"]["graph_version"]
                or artifact.get("observation_unit", "directed_edge") != dataset.get("observation_unit", "directed_edge")
                or artifact.get("data_mode") != dataset["raw"]["data_mode"]):
            raise ValueError("Refresh artifact graph/schema/data mode mismatch")
        if min(dataset["decisions"]) < utc(artifact["train_before"]):
            raise ValueError("Cannot replay a model before its training cutoff")
        self.artifact, self.weather, self.max_age_minutes = artifact, weather, max_age_minutes
        if not 0 <= minimum_probability <= 1 or max_age_minutes <= 0:
            raise ValueError("Refresh threshold/maximum age is invalid")
        self.minimum_probability = minimum_probability

    def __call__(self, cache, at, unknown_age):
        artifact = self.artifact
        unit = artifact.get("observation_unit", "directed_edge")
        if unit != cache.observation_unit:
            raise ValueError("Model and monitoring observation unit mismatch")
        records, _ = cell_records([row for group in cache.observations.values() for row in group],
                                   artifact["graph_version"], artifact["cells_per_edge"], unit)
        groups = defaultdict(list)
        for row in records:
            groups[row["interval_id"]].append(row)
        rows, keys = [], []
        priorities = dict(cache.weights)  # Unknown cells start at refresh probability one.
        for group in groups.values():
            known = [row for row in group if row["available_at"] <= at]
            if not known:
                continue
            latest = max(known, key=lambda row: (row["freshness_at"], -row["available_at"].timestamp()))
            current = [piece for piece in cache.ranges(observation_id(latest))
                       if min(piece[1], latest["end_fraction"]) > max(piece[0], latest["start_fraction"])]
            if (any(piece[2] != latest["speed_level"] or piece[3] != latest["freshness_at"] for piece in current)
                    or (at - latest["freshness_at"]).total_seconds() / 60 >= self.max_age_minutes):
                continue
            rows.append(features(known, latest, at, self.weather))
            keys.append(observation_id(latest))
        if rows:
            probabilities = positive_probability(artifact["model"], pd.DataFrame(rows)[artifact["features"]])
            for edge, probability in zip(keys, probabilities):
                if not math.isfinite(probability) or not 0 <= probability <= 1:
                    raise ValueError("Invalid model refresh probability")
                probability = float(probability) if probability >= self.minimum_probability else 0.
                priorities[edge] -= cache.weights[edge] * (1 - probability) / artifact["cells_per_edge"]
        return {edge: max(0., value) for edge, value in priorities.items()}
