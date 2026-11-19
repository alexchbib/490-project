"""Availability-safe replay on a fixed directed graph, with partial observation support."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from shapely.geometry import box
from shapely.ops import unary_union

from .route_candidates import target_polygon
from .observation_time import CLOCK_FIELDS, clocks, freshness_at, time_basis
from .cost_accounting import replay_expenses, validate_manifest
from .monitoring_evaluation import evaluate_detection, positive_minutes, reference_changes
from .monitoring_units import action_units, observation_id, support_catalog


def utc(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Replay timestamps must include a timezone")
    return parsed.astimezone(timezone.utc)


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def load_dataset(network, region, path):
    return validate_dataset(network, region, json.loads(Path(path).read_text()))


def validate_dataset(network, region, raw):
    unit = raw.get("observation_unit", "directed_edge")
    schema = 2 if unit == "road_section" else 1
    if unit not in {"directed_edge", "road_section"} or (unit == "road_section" and raw.get("schema_version") != 2):
        raise ValueError("Road-section observations require section-aware schema 2 event construction")
    region_version = "region-" + content_hash(region)
    if (raw.get("schema_version") != schema or raw.get("graph_version") != network.graph_version
            or raw.get("region_version") != region_version):
        raise ValueError("Replay schema/graph/region version mismatch")
    if raw.get("data_mode") not in {"synthetic_fixture", "recorded_reviewed"}:
        raise ValueError("Replay must explicitly declare synthetic_fixture or recorded_reviewed")
    if not isinstance(raw.get("cost_unit"), str) or not raw["cost_unit"].strip():
        raise ValueError("Replay requires an explicit integer cost-unit label")
    expense_manifest = validate_manifest(raw["expense_manifest"]) if raw.get("expense_manifest") is not None else None
    if expense_manifest is not None and raw["data_mode"] == "synthetic_fixture":
        raise ValueError("Synthetic traffic cannot be assigned recorded USD expenses")
    expense_lookup = {row["expense_id"]: row for row in expense_manifest["expenses"]} if expense_manifest else {}
    shared_expense_ids = raw.get("shared_expense_ids", [])
    if (not isinstance(shared_expense_ids, list) or len(set(shared_expense_ids)) != len(shared_expense_ids)
            or any(key not in expense_lookup for key in shared_expense_ids)):
        raise ValueError("Shared expense IDs must be unique entries in the expense manifest")
    decisions = [utc(value) for value in raw["decision_times"]]
    if not decisions or decisions != sorted(set(decisions)):
        raise ValueError("Decision times must be nonempty, unique and increasing")
    polygon = target_polygon(region)
    catalog = support_catalog(network, unit)
    weights = {key: row["length_m"] for key, row in catalog.items() if polygon.intersects(row["geometry"])}
    if unit == "road_section":
        scope = raw.get("target_scope", "region")
        if scope not in {"region", "planned_patches"}:
            raise ValueError("Unknown predeclared section study scope")
        if scope == "planned_patches":
            if any(not a.get("bounds") for a in raw["actions"]):
                raise ValueError("Patch-scoped evaluation needs declared acquisition bounds")
            footprint = unary_union([box(*a["bounds"]) for a in raw["actions"]])
            weights = {key: value for key, value in weights.items() if footprint.intersects(catalog[key]["geometry"])}
    if not weights:
        raise ValueError("Replay needs a nonempty fixed graph target")
    actions, known = [], set()
    for action in raw["actions"]:
        query_id = action["query_id"]
        if not isinstance(query_id, str) or not query_id or query_id in known:
            raise ValueError("Action IDs must be nonempty and unique")
        integer(action["cost_units"], "Action reservation", 1)
        if unit == "road_section" and "expected_section_ids" not in action:
            raise ValueError("Section actions must declare expected_section_ids separately from directed paths")
        edges = action_units(action)
        if ((unit == "directed_edge" and not edges) or len(edges) != len(set(edges))
                or any(type(edge) is not int or edge not in catalog for edge in edges)):
            raise ValueError("Expected action coverage contains an empty/unknown graph path")
        if action.get("kind") == "route":
            route_edges = action["expected_edge_ids"]
            locations = [network.edge_index[edge] for edge in route_edges]
            if (action["origin_node"] == action["destination_node"]
                    or locations[0][0] != action["origin_node"] or locations[-1][1] != action["destination_node"]
                    or any(a[1] != b[0] for a, b in zip(locations, locations[1:]))):
                raise ValueError("Route action path disagrees with directed endpoints")
        elif action.get("kind") != "tile_patch":
            raise ValueError("Action kind must be route or tile_patch")
        actions.append(dict(action))
        known.add(query_id)
    if not actions:
        raise ValueError("Replay needs at least one action")

    def observation(row):
        if unit == "directed_edge" and (row.get("observation_unit", "directed_edge") != "directed_edge" or "section_id" in row):
            raise ValueError("Road-section observations cannot be copied into directed replay labels")
        if unit == "road_section" and (row.get("observation_unit") != unit or "edge_id" in row or row.get("direction") != "unspecified"):
            raise ValueError("Section observations require explicit unspecified direction and no directed edge label")
        edge = observation_id(row)
        if type(edge) is not int or edge not in catalog:
            raise ValueError("Observation graph edge is unknown")
        start, end = row["start_fraction"], row["end_fraction"]
        if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (start, end))
                or not 0 <= start < end <= 1):
            raise ValueError("Observation must cover a positive fraction within [0,1]")
        if type(row["raw_speed_level"]) is not int or row["raw_speed_level"] not in {1, 2, 3, 4, 6}:
            raise ValueError("Observation needs a source-native category 1/2/3/4/6")
        collected, available = utc(row["collected_at"]), utc(row["available_at"])
        if available < collected:
            raise ValueError("Observation availability precedes collection")
        evidence = "match_evidence" if unit == "road_section" else "direction_evidence"
        if raw["data_mode"] == "recorded_reviewed" and (not row.get(evidence) or not row.get("source_payload_sha256")):
            raise ValueError("Recorded directed observations need review evidence and source payload provenance")
        timing = clocks(row, collected)
        return {**row, **timing, "collected_at": collected, "available_at": available}

    responses, action_lookup, expense_links = {}, {a["query_id"]: a for a in actions}, set()
    for response in raw["responses"]:
        query_id, requested = response["query_id"], utc(response["requested_at"])
        key = (requested, query_id)
        if query_id not in known or requested not in decisions or key in responses:
            raise ValueError("Response has unknown action/time or duplicate request identity")
        available = utc(response["available_at"])
        if available < requested or response["status"] not in {"SUCCEEDED", "FAILED"}:
            raise ValueError("Response status/availability is invalid")
        expense_id = response.get("expense_id")
        if expense_id is not None:
            if expense_id not in expense_lookup or expense_id in expense_links or expense_id in shared_expense_ids:
                raise ValueError("Response expense must be known and linked once; deduplicate actual acquisition actions")
            expense = expense_lookup[expense_id]
            if (response.get("provider") != expense["provider"] or not expense.get("run_id")
                    or response.get("provider_run_id") != expense["run_id"]):
                raise ValueError("Response expense link needs matching provider and provider_run_id")
            if not requested <= utc(expense["incurred_at"]) <= available:
                raise ValueError("Linked expense timestamp is outside its acquisition attempt")
            expense_links.add(expense_id)
        cost = response.get("reported_cost_units")
        if cost is not None:
            integer(cost, "Reported response cost")
            if cost > action_lookup[query_id]["cost_units"]:
                raise ValueError("Reported cost exceeds upfront action reservation; revise the cost contract")
        observations = [observation(row) for row in response["observations"]]
        if response["status"] == "FAILED" and observations:
            raise ValueError("Failed response cannot supply usable observations")
        if any(row["collected_at"] < requested or row["available_at"] != available for row in observations):
            raise ValueError("Response observations must be collected after request and share response availability")
        responses[key] = dict(response, requested_at=requested, available_at=available, observations=observations)
    checkpoints, checkpoint_scope = {}, {}
    for checkpoint in raw["reference_checkpoints"]:
        at = utc(checkpoint["at"])
        if at in checkpoints:
            raise ValueError("Reference checkpoint times must be unique")
        observations = [observation(row) for row in checkpoint["observations"]]
        if any(row["collected_at"] != at for row in observations):
            raise ValueError("Reference observations must belong to their exact checkpoint; no forward filling")
        checkpoints[at] = observations
        if unit == "road_section":
            scope = checkpoint.get("attempted_section_ids")
            if not isinstance(scope, list) or any(type(key) is not int or key not in catalog for key in scope):
                raise ValueError("Section reference checkpoints require explicit attempted section support")
            if any(observation_id(row) not in scope for row in observations):
                raise ValueError("Reference observations lie outside declared attempted support")
            checkpoint_scope[at] = set(scope)
    if not checkpoints:
        raise ValueError("Replay requires reference checkpoints, which may explicitly have missing observations")
    return {"raw": raw, "dataset_version": "graph-replay-" + content_hash(raw), "weights": weights,
            "decisions": decisions, "actions": actions, "responses": responses, "checkpoints": checkpoints,
            "expense_manifest": expense_manifest, "shared_expense_ids": shared_expense_ids,
            "observation_unit": unit, "support_catalog": catalog, "checkpoint_scope": checkpoint_scope}


def partition_details(observations):
    """Partition [0,1] using actual support; older arrivals cannot roll back newer data.

    Equal-collection-time contradictory categories are unknown on their overlap.
    Unobserved fractions stay unknown; nothing extends to a whole edge implicitly.
    """
    bounds = sorted({0., 1.} | {row[field] for row in observations for field in ("start_fraction", "end_fraction")})
    result = []
    for start, end in zip(bounds, bounds[1:]):
        middle = (start + end) / 2
        covered = [row for row in observations if row["start_fraction"] <= middle < row["end_fraction"]]
        if not covered:
            result.append({"start_fraction": start, "end_fraction": end, "raw_speed_level": None,
                           "collected_at": None, "freshness_at": None})
            continue
        latest = max(freshness_at(row) for row in covered)
        current = [row for row in covered if freshness_at(row) == latest]
        levels = {row["raw_speed_level"] for row in current}
        # Prefer documented source semantics; repeated equal-source fetches retain
        # their first available observation and cannot reset the source age.
        representative = min(current, key=lambda row: (
            not row.get("source_observation_time_verified", False), row["available_at"], row["collected_at"]))
        result.append({**{key: representative.get(key) for key in CLOCK_FIELDS},
                       "collected_at": representative["collected_at"], "freshness_at": latest,
                       "freshness_basis": time_basis(representative), "start_fraction": start, "end_fraction": end,
                       "raw_speed_level": next(iter(levels)) if len(levels) == 1 else None})
    return result


def partition(observations):
    return [(row["start_fraction"], row["end_fraction"], row["raw_speed_level"], row["freshness_at"])
            for row in partition_details(observations)]


class Cache:
    def __init__(self, weights, observation_unit="directed_edge"):
        self.weights = weights
        self.observation_unit = observation_unit
        self.observations = defaultdict(list)

    def reveal(self, observations, at):
        for row in observations:
            if ("section_id" in row) != (self.observation_unit == "road_section"):
                raise ValueError("Cache observation unit mismatch")
            if row["available_at"] > at:
                raise ValueError("Unavailable observations cannot enter policy cache")
            key = observation_id(row)
            if key in self.weights:
                self.observations[key].append(row)

    def ranges(self, edge_id):
        return partition(self.observations.get(edge_id, []))

    def details(self, edge_id):
        return partition_details(self.observations.get(edge_id, []))

    def priorities(self, at, unknown_age):
        result = dict.fromkeys(self.weights, unknown_age)
        for edge_id in self.observations:
            result[edge_id] = math.fsum((end - start) * (unknown_age if level is None else
                max(0., (at - collected).total_seconds() / 60)) for start, end, level, collected in self.ranges(edge_id))
        return {edge: value * self.weights[edge] for edge, value in result.items()}


def select_actions(actions, cache, at, pending, available, policy, cursor, unknown_age,
                   priority_provider=None, sentinel_due=False, max_actions=None):
    """Policy sees only static action metadata and its own selected observations."""
    if policy not in {"fixed_rotation", "oldest_first", "learned"}:
        raise ValueError("Unknown replay policy")
    if available <= 0:
        return [], cursor
    if policy == "fixed_rotation":
        chosen = []
        for _ in range(len(actions)):
            action = actions[cursor]
            cursor = (cursor + 1) % len(actions)
            if action["query_id"] not in pending and action["cost_units"] <= available:
                chosen.append(action)
                available -= action["cost_units"]
            if available == 0:
                break
        return chosen, cursor
    priorities = (priority_provider(cache, at, unknown_age) if policy == "learned"
                  else cache.priorities(at, unknown_age))
    if any(edge not in cache.weights or not math.isfinite(value) or value < 0 for edge, value in priorities.items()):
        raise ValueError("Refresh priorities must be finite nonnegative target values")
    remaining = [a for a in actions if a["query_id"] not in pending]
    # Pending coverage cannot earn benefit again until its response arrives.
    covered = set().union(*(set(action_units(a)) for a in actions if a["query_id"] in pending)) if pending else set()
    chosen = []
    if policy == "learned" and sentinel_due:
        guard, _ = select_actions(actions, cache, at, pending, available, "oldest_first", cursor, unknown_age, max_actions=1)
        if guard:
            action = dict(guard[0], selection_reason="budgeted_oldest_sentinel")
            chosen.append(action)
            available -= action["cost_units"]
            covered.update(action_units(action))
            remaining = [a for a in remaining if a["query_id"] != action["query_id"]]
    while remaining:
        ranked = []
        for action in remaining:
            gain = math.fsum(priorities.get(edge, 0.) for edge in sorted(set(action_units(action)) - covered))
            if gain > 0 and action["cost_units"] <= available:
                ranked.append(((-gain / action["cost_units"], -gain, action["query_id"]), action))
        if not ranked:
            break
        _, action = min(ranked, key=lambda item: item[0])
        chosen.append(action)
        available -= action["cost_units"]
        covered.update(action_units(action))
        remaining.remove(action)
        if max_actions is not None and len(chosen) >= max_actions:
            break
    return chosen, cursor


def weighted_quantile(values, quantile):
    total = math.fsum(weight for _, weight in values)
    cumulative = 0.
    for value, weight in sorted(values):
        cumulative += weight
        if cumulative >= quantile * total:
            return value
    return None


def evaluate(cache, references, at, freshness_minutes=30):
    """Hidden reference is used here only; unobserved reference is never interpolated."""
    positive_minutes(freshness_minutes, "Freshness window")
    grouped = defaultdict(list)
    for row in references:
        key = observation_id(row)
        if key in cache.weights:
            grouped[key].append(row)
    total = math.fsum(cache.weights.values())
    unknown, supported, unknown_on_reference, disagree, known_without_reference = total, 0., 0., 0., 0.
    ages, source_ages, freshness_ages = [], [], []
    for edge in sorted(set(grouped) | set(cache.observations)):
        cached, truth = cache.ranges(edge), partition(grouped[edge])
        details = cache.details(edge)
        bounds = sorted({point for rows in (cached, truth) for row in rows for point in row[:2]})
        for start, end in zip(bounds, bounds[1:]):
            middle, weight = (start + end) / 2, cache.weights[edge] * (end - start)
            current = next(row for row in cached if row[0] <= middle < row[1])
            reference = next(row for row in truth if row[0] <= middle < row[1])
            if current[2] is not None:
                unknown -= weight
                timing = next(row for row in details if row["start_fraction"] <= middle < row["end_fraction"])
                ages.append((max(0., (at - timing["collected_at"]).total_seconds() / 60), weight))
                freshness_ages.append((max(0., (at - current[3]).total_seconds() / 60), weight))
                if timing.get("source_observation_time_verified"):
                    source_ages.append((max(0., (at - current[3]).total_seconds() / 60), weight))
                if reference[2] is None:
                    known_without_reference += weight
            if reference[2] is not None:
                supported += weight
                if current[2] is None:
                    unknown_on_reference += weight
                elif current[2] != reference[2]:
                    disagree += weight
    unknown = max(0., unknown)
    known = max(0., total - unknown)
    return {"at": at.isoformat(), "target_length_m": total, "reference_supported_length_m": supported,
        "reference_supported_fraction": supported / total, "reference_gap_fraction": max(0., 1 - supported / total),
        "policy_unknown_fraction": unknown / total, "known_disagree_length_m": disagree,
        "unknown_on_reference_length_m": unknown_on_reference,
        "reference_conditioned_unknown_or_disagree_fraction": (unknown_on_reference + disagree) / supported if supported else None,
        "whole_target_unknown_or_disagree_lower_fraction": (unknown + disagree) / total,
        "whole_target_unknown_or_disagree_upper_fraction": min(1., (unknown + disagree + known_without_reference) / total),
        "known_length_m": known,
        "mean_collection_age_minutes": math.fsum(age * weight for age, weight in ages) / known if known else None,
        "p95_collection_age_minutes": weighted_quantile(ages, .95),
        "collected_within_60min_fraction": math.fsum(weight for age, weight in ages if age <= 60) / total,
        "source_timed_known_fraction": math.fsum(weight for _, weight in source_ages) / total,
        "source_observed_within_60min_fraction": math.fsum(weight for age, weight in source_ages if age <= 60) / total,
        "freshness_within_60min_fraction": math.fsum(weight for age, weight in freshness_ages if age <= 60) / total,
        "freshness_window_minutes": freshness_minutes,
        "fresh_target_fraction": math.fsum(weight for age, weight in freshness_ages if age <= freshness_minutes) / total,
        "source_fresh_target_fraction": math.fsum(weight for age, weight in source_ages if age <= freshness_minutes) / total,
        "freshness_basis": "verified source observation time, otherwise explicitly labeled collection proxy"}


def replay(dataset, budget, policy, priority_provider=None, freshness_minutes=30,
           maximum_reference_gap_minutes=60, change_reference=None):
    integer(budget, "Replay budget")
    positive_minutes(freshness_minutes, "Freshness window")
    positive_minutes(maximum_reference_gap_minutes, "Maximum reference gap")
    decisions, actions = dataset["decisions"], dataset["actions"]
    checkpoints, responses = dataset["checkpoints"], dataset["responses"]
    cache = Cache(dataset["weights"], dataset.get("observation_unit", "directed_edge"))
    pending, events, metrics, spent, cursor = {}, [], [], 0, 0
    sentinel_hour = None
    if policy == "learned" and priority_provider is None:
        raise ValueError("Learned replay requires a frozen refresh-priority provider")
    unknown_age = max(60., 2 * (max(decisions + list(checkpoints)) - min(decisions)).total_seconds() / 60)
    decision_indices = {at: i for i, at in enumerate(decisions)}

    def deliver(at):
        for query_id, (response, event) in sorted(list(pending.items()), key=lambda item: (item[1][0]["available_at"], item[0])):
            if response["available_at"] > at:
                continue
            event.update(status=response["status"], available_at=response["available_at"].isoformat(),
                         reported_cost_units=response.get("reported_cost_units"),
                         returned_fragments=len(response["observations"]))
            if response["status"] == "SUCCEEDED":
                cache.reveal(response["observations"], at)
            del pending[query_id]

    horizon = max(decisions + list(checkpoints))
    arrivals = {r["available_at"] for r in responses.values() if r["available_at"] <= horizon}
    for at in sorted(set(decisions) | set(checkpoints) | arrivals):
        deliver(at)
        if at in decision_indices:
            earned = (decision_indices[at] + 1) * budget // len(decisions)
            hour = at.replace(minute=0, second=0, microsecond=0)
            chosen, cursor = select_actions(actions, cache, at, pending, earned - spent, policy, cursor, unknown_age,
                                            priority_provider, sentinel_due=sentinel_hour != hour)
            if any(action.get("selection_reason") == "budgeted_oldest_sentinel" for action in chosen):
                sentinel_hour = hour
            for action in chosen:
                spent += action["cost_units"]
                event = {"policy": policy, "budget_units": budget, "query_id": action["query_id"],
                    "requested_at": at.isoformat(), "reserved_units": action["cost_units"], "cumulative_reserved_units": spent,
                    "earned_units": earned, "status": "PENDING", "reported_cost_units": None,
                    "selection_reason": action.get("selection_reason", policy),
                    "returned_fragments": 0, "available_at": None}
                events.append(event)
                response = responses.get((at, action["query_id"]))
                if response is None:
                    event["status"] = "MISSING_RECORDED_RESPONSE"
                else:
                    pending[action["query_id"]] = (response, event)
            deliver(at)
        if at in checkpoints:
            metrics.append(dict(evaluate(cache, checkpoints[at], at, freshness_minutes), policy=policy, budget_units=budget, reserved_units=spent))
    supported = math.fsum(row["reference_supported_length_m"] for row in metrics)
    error = math.fsum(row["unknown_on_reference_length_m"] + row["known_disagree_length_m"] for row in metrics)
    known = math.fsum(row["known_length_m"] for row in metrics)
    summary = {"policy": policy, "budget_units": budget, "reserved_units": spent, "unused_units": budget - spent,
        "observation_unit": dataset.get("observation_unit", "directed_edge"),
        "attempts": len(events), "attempt_status_counts": dict(Counter(event["status"] for event in events)),
        "known_reported_cost_units": sum(event["reported_cost_units"] for event in events if event["reported_cost_units"] is not None),
        "attempts_without_reported_cost": sum(event["reported_cost_units"] is None for event in events),
        "mean_reference_supported_fraction": math.fsum(row["reference_supported_fraction"] for row in metrics) / len(metrics),
        "reference_conditioned_unknown_or_disagree_fraction": error / supported if supported else None,
        "mean_policy_unknown_fraction": math.fsum(row["policy_unknown_fraction"] for row in metrics) / len(metrics),
        "mean_whole_target_unknown_or_disagree_lower_fraction": math.fsum(row["whole_target_unknown_or_disagree_lower_fraction"] for row in metrics) / len(metrics),
        "mean_whole_target_unknown_or_disagree_upper_fraction": math.fsum(row["whole_target_unknown_or_disagree_upper_fraction"] for row in metrics) / len(metrics),
        "mean_collection_age_minutes": math.fsum(row["mean_collection_age_minutes"] * row["known_length_m"] for row in metrics if row["mean_collection_age_minutes"] is not None) / known if known else None,
        "freshness_window_minutes": freshness_minutes,
        "mean_fresh_target_fraction": math.fsum(row["fresh_target_fraction"] for row in metrics) / len(metrics),
        "mean_source_fresh_target_fraction": math.fsum(row["source_fresh_target_fraction"] for row in metrics) / len(metrics)}
    changes = change_reference if change_reference is not None else reference_changes(dataset, maximum_reference_gap_minutes)
    detection, detection_rows = evaluate_detection(changes, [row for group in cache.observations.values() for row in group], cache.weights)
    cost_summary, expense_rows = replay_expenses(dataset, events)
    summary.update(detection)
    summary.update(cost_summary)
    final = {str(edge): [{key: value.isoformat() if isinstance(value, datetime) else value
                         for key, value in row.items()} for row in cache.details(edge)]
             for edge in sorted(cache.observations)}
    return {"summary": summary, "metrics": metrics, "events": events, "final_cache": final,
            "detection_events": detection_rows, "expense_rows": expense_rows}
