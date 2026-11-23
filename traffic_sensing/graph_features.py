"""B10: fixed graph support, observed-change labels and past-only compact features."""
from collections import defaultdict
from datetime import timedelta
import math
from zoneinfo import ZoneInfo

from .collected import weather_context
from .graph_replay import content_hash, partition
from .observation_time import as_utc, freshness_at
from .monitoring_units import observation_id

SCHEMA_VERSION = 2  # Age now respects verified source observation time; old artifacts must retrain.
CORE = ["age_minutes", "last_speed_level", "last_category_changed", "hour_sin", "hour_cos", "day_of_week"]
HISTORY = ["historical_busy_rate", "historical_change_risk", "history_support_days"]
WEATHER = ["rain_condition", "rain_onset", "weather_age_minutes", "weather_missing"]
FEATURE_SETS = {"core": CORE, "history": CORE + HISTORY, "weather": CORE + HISTORY + WEATHER}
LOCAL = ZoneInfo("Asia/Beirut")


def cell_records(observations, graph_version, cells_per_edge=1, observation_unit="directed_edge"):
    """Only fully observed, uniform fixed cells become records; never fill a gap.

    Fixed fractions are independent of future geometry/traffic. Multiple fragments
    from a capture merge once, and conflicts/heterogeneity produce no cell label.
    """
    if type(cells_per_edge) is not int or not 1 <= cells_per_edge <= 20:
        raise ValueError("Cells per edge must be an integer between 1 and 20")
    grouped = defaultdict(list)
    for row in observations:
        grouped[(observation_id(row), row["collected_at"])].append(row)
    records, unsupported = [], 0
    for (edge, collected), fragments in sorted(grouped.items()):
        pieces = partition(fragments)
        available = max(row["available_at"] for row in fragments)
        for index in range(cells_per_edge):
            start, end = index / cells_per_edge, (index + 1) / cells_per_edge
            levels = {level for a, b, level, _ in pieces if min(b, end) > max(a, start)}
            if None in levels or len(levels) != 1:
                unsupported += 1
                continue
            records.append({"interval_id": f"{graph_version}:{'section' if observation_unit == 'road_section' else 'edge'}:{edge}:cell:{index}/{cells_per_edge}",
                ("section_id" if observation_unit == "road_section" else "edge_id"): edge,
                "cell_index": index, "start_fraction": start, "end_fraction": end,
                "capture_at": collected, "available_at": available, "speed_level": next(iter(levels)),
                "decision_at": min(as_utc(row["request_started_at"]) if row.get("request_started_at") else collected
                                   for row in fragments),
                "freshness_at": min(time for a, b, level, time in pieces if min(b, end) > max(a, start)),
                "source_observed_at": min(freshness_at(row) for row in fragments).isoformat()
                    if all(row.get("source_observation_time_verified") is True for row in fragments) else None,
                "source_observation_time_verified": all(row.get("source_observation_time_verified") is True for row in fragments)})
    return records, {"unsupported_or_mixed_cells": unsupported, "uniform_observed_cells": len(records)}


def historical_profile(records, cached, decision):
    local = decision.astimezone(LOCAL)
    day = local.date()
    cutoff = min(decision, cached["available_at"])
    history = {}
    conflicts = set()
    for row in records:
        when = row.get("freshness_at", row["capture_at"])
        if row["available_at"] > cutoff or not day - timedelta(days=28) <= when.astimezone(LOCAL).date() < day:
            continue
        if when in history and history[when]["speed_level"] != row["speed_level"]:
            conflicts.add(when)
        history[when] = {**row, "capture_at": when}
    history = [row for when, row in history.items() if when not in conflicts]
    days = defaultdict(list)
    for row in history:
        days[row["capture_at"].astimezone(LOCAL).date()].append(row)
    missing = {"historical_busy_rate": None, "historical_change_risk": None, "history_support_days": 0}
    if len(days) < 3:
        return missing
    broad, matching, changes, exposure, local_changes, local_exposure = [], [], 0., 0., 0., 0.
    def similar(row):
        value = row["capture_at"].astimezone(LOCAL)
        return value.hour // 2 == local.hour // 2 and (value.weekday() >= 5) == (local.weekday() >= 5)
    for group in days.values():
        group.sort(key=lambda row: row["capture_at"])
        broad.append(sum(row["speed_level"] != 1 for row in group) / len(group))
        selected = [row for row in group if similar(row)]
        if selected:
            matching.append(sum(row["speed_level"] != 1 for row in selected) / len(selected))
        for before, after in zip(group, group[1:]):
            gap = (after["capture_at"] - before["capture_at"]).total_seconds() / 60
            if 0 < gap <= 90:
                change = int(before["speed_level"] != after["speed_level"])
                changes += change
                exposure += gap
                if similar(after):
                    local_changes += change
                    local_exposure += gap
    busy = (sum(matching) + 3 * sum(broad) / len(broad)) / (len(matching) + 3)
    risk = None
    if exposure:
        rate = (local_changes + 120 * changes / exposure) / (local_exposure + 120)
        age = min(1440, max(0., (decision - cached.get("freshness_at", cached["capture_at"])).total_seconds() / 60))
        risk = -math.expm1(-rate * age)
    return {"historical_busy_rate": busy, "historical_change_risk": risk, "history_support_days": len(matching)}


def features(records, cached, decision, weather=()):
    """One function shared by preparation and policy inference; target is never passed."""
    eligible = [row for row in records if row.get("freshness_at", row["capture_at"]) < cached.get("freshness_at", cached["capture_at"])
                and row["available_at"] <= cached["available_at"]]
    previous = max(eligible, key=lambda row: row["capture_at"], default=None)
    local = decision.astimezone(LOCAL)
    hour = local.hour + local.minute / 60
    context = weather_context(weather, decision.isoformat())
    return {"age_minutes": (decision - cached.get("freshness_at", cached["capture_at"])).total_seconds() / 60,
        "last_speed_level": cached["speed_level"],
        "last_category_changed": int(previous["speed_level"] != cached["speed_level"]) if previous else 0,
        "hour_sin": math.sin(2 * math.pi * hour / 24), "hour_cos": math.cos(2 * math.pi * hour / 24),
        "day_of_week": local.weekday(), **historical_profile(records, cached, decision),
        **{key: None if context[key] is None or not math.isfinite(float(context[key])) else float(context[key]) for key in WEATHER}}


def build_examples(dataset, cells_per_edge=1, weather=()):
    unit = dataset.get("observation_unit", "directed_edge")
    observations = [row for rows in dataset["checkpoints"].values() for row in rows if observation_id(row) in dataset["weights"]]
    records, diagnostics = cell_records(observations, dataset["raw"]["graph_version"], cells_per_edge, unit)
    by_cell = defaultdict(list)
    for row in records:
        by_cell[row["interval_id"]].append(row)
    examples = []
    for identifier, group in sorted(by_cell.items()):
        group.sort(key=lambda row: row["capture_at"])
        for target in group:
            at = target["decision_at"]
            known = [row for row in group if row["available_at"] < at and row["capture_at"] < at]
            for offset in (1, 2, 4, 8):
                if len(known) < offset:
                    continue
                cached = known[-offset]
                if target["freshness_at"] < cached["freshness_at"] or (
                        target["freshness_at"] == cached["freshness_at"] and target["speed_level"] != cached["speed_level"]):
                    continue  # An older source return or contradiction is not a newer training label.
                examples.append({"graph_version": dataset["raw"]["graph_version"], "interval_id": identifier,
                    ("section_id" if unit == "road_section" else "edge_id"): observation_id(target), "cell_index": target["cell_index"],
                    "decision_at": at.isoformat(), "label_available_at": target["available_at"].isoformat(),
                    "cached_at": cached["capture_at"].isoformat(), "cached_available_at": cached["available_at"].isoformat(),
                    "cache_offset": offset, "refresh_needed": int(cached["speed_level"] != target["speed_level"]),
                    **features(group, cached, at, weather)})
    # One target's cache variants have total weight one, rather than independent support.
    counts = defaultdict(int)
    for row in examples:
        counts[(row["interval_id"], row["decision_at"])] += 1
    for row in examples:
        row["sample_weight"] = 1 / counts[(row["interval_id"], row["decision_at"])]
    report = {"schema_version": SCHEMA_VERSION, "graph_version": dataset["raw"]["graph_version"],
        "observation_unit": unit,
        "dataset_version": dataset["dataset_version"], "data_mode": dataset["raw"]["data_mode"],
        "cells_per_edge": cells_per_edge, "feature_sets": FEATURE_SETS,
        "examples": len(examples), "distinct_targets": len(counts), **diagnostics,
        "target": "cached source category differs from an actually observed later uniform cell",
        "note": "Reference-derived cache variants assume known history through cached availability, then withhold intervening targets. "
                "No unknown/heterogeneous cell is labeled; no road ID is a model feature."}
    clean_weather = [{key: (None if isinstance(value, float) and not math.isfinite(value) else value)
                      for key, value in row.items()} for row in weather]
    report["preparation_version"] = "graph-features-" + content_hash({**report, "weather": clean_weather})
    return examples, report
