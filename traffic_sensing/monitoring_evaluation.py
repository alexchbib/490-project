"""Post-replay evaluation of reference-visible changes. Never supplies policy features."""
from collections import defaultdict
import math

from .observation_time import freshness_at
from .monitoring_units import observation_id


def positive_minutes(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def reference_changes(dataset, maximum_gap_minutes=60):
    """Changes on fixed reference fractions, comparing consecutive supported samples.

    A missing/conflicting sample or excessive time gap breaks continuity. Episode
    boundaries are snapshot conventions, not inferred physical onset/end times.
    """
    from .graph_replay import partition_details
    positive_minutes(maximum_gap_minutes, "Maximum reference gap")
    checkpoints, weights = dataset["checkpoints"], dataset["weights"]
    times = sorted(checkpoints)
    horizon = max(times + dataset["decisions"])
    grouped = defaultdict(lambda: defaultdict(list))
    bounds = defaultdict(lambda: {0., 1.})
    for at, observations in checkpoints.items():
        for row in observations:
            edge = observation_id(row)
            if edge in weights:
                grouped[edge][at].append(row)
                bounds[edge].update((row["start_fraction"], row["end_fraction"]))
    events, breaks = [], 0
    for edge in sorted(grouped):
        edge_times = [at for at in times if not dataset.get("checkpoint_scope") or edge in dataset["checkpoint_scope"].get(at, set())]
        snapshots = {at: partition_details(grouped[edge].get(at, [])) for at in edge_times}
        points = sorted(bounds[edge])
        for start, end in zip(points, points[1:]):
            middle, previous, active = (start + end) / 2, None, None
            for at in edge_times:
                current = next(row for row in snapshots[at] if row["start_fraction"] <= middle < row["end_fraction"])
                level = current["raw_speed_level"]
                gap = previous is not None and (at - previous[0]).total_seconds() / 60 > maximum_gap_minutes
                invalid_source_order = (previous is not None and level is not None and previous[1]["raw_speed_level"] is not None
                    and level != previous[1]["raw_speed_level"] and current.get("source_observation_time_verified")
                    and previous[1].get("source_observation_time_verified")
                    and current["freshness_at"] <= previous[1]["freshness_at"])
                if active is not None and (gap or invalid_source_order or level is None or level != active["to_level"]):
                    active.update(end_at=previous[0] if gap else at,
                                  end_reason="reference_gap" if gap or invalid_source_order or level is None else "next_observed_change")
                    events.append(active)
                    active = None
                if gap or invalid_source_order or level is None:
                    breaks += 1
                if (previous is not None and not gap and not invalid_source_order and level is not None
                        and previous[1]["raw_speed_level"] is not None and level != previous[1]["raw_speed_level"]):
                    active = {"event_id": f"edge:{edge}:{start!r}:{end!r}:{at.isoformat()}",
                              ("section_id" if dataset.get("observation_unit") == "road_section" else "edge_id"): edge,
                              "start_fraction": start, "end_fraction": end,
                              "length_m": weights[edge] * (end - start), "first_reference_at": at,
                              "previous_reference_at": previous[0], "previous_observation_at": previous[1]["freshness_at"],
                              "from_level": previous[1]["raw_speed_level"], "to_level": level,
                              "reference_time_basis": "source_observation" if current.get("source_observation_time_verified")
                                  and previous[1].get("source_observation_time_verified") else "collection_proxy"}
                previous = (at, current)
            if active is not None:
                active.update(end_at=horizon, end_reason="horizon_end")
                events.append(active)
    return {"events": events, "continuity_breaks": breaks, "maximum_reference_gap_minutes": maximum_gap_minutes,
            "basis": "Changes between consecutive reference-supported snapshots; no events inferred across gaps or before first support"}


def evaluate_detection(reference, selected_observations, weights):
    """Earliest usable matching observation, with partial detection and censoring.

    Only observations actually delivered to this policy are passed here. A cached
    coincidentally matching old category cannot detect a later change. Availability
    before the first new reference is reported separately, without negative delays.
    """
    by_edge = defaultdict(list)
    for row in selected_observations:
        by_edge[observation_id(row)].append(row)
    rows, all_delays = [], []
    fully, partly, undetected = 0, 0, 0
    for event in reference["events"]:
        first, end_at = event["first_reference_at"], event["end_at"]
        candidates = [row for row in by_edge[observation_id(event)]
            if min(row["end_fraction"], event["end_fraction"]) > max(row["start_fraction"], event["start_fraction"])
            and (row["available_at"] <= end_at if event["end_reason"] == "horizon_end" else row["available_at"] < end_at)
            and freshness_at(row) > event["previous_observation_at"]]
        boundaries = sorted({event["start_fraction"], event["end_fraction"]} |
            {max(event["start_fraction"], row["start_fraction"]) for row in candidates} |
            {min(event["end_fraction"], row["end_fraction"]) for row in candidates})
        detected_parts = []
        for start, end in zip(boundaries, boundaries[1:]):
            middle = (start + end) / 2
            covering = sorted([row for row in candidates if row["start_fraction"] <= middle < row["end_fraction"]],
                              key=lambda row: row["available_at"])
            arrivals = defaultdict(list)
            for row in covering:
                arrivals[row["available_at"]].append(row)
            available, detected_at = [], None
            for at, batch in sorted(arrivals.items()):
                available.extend(batch)
                latest = max(freshness_at(row) for row in available)
                levels = {row["raw_speed_level"] for row in available if freshness_at(row) == latest}
                if levels == {event["to_level"]}:
                    detected_at = at
                    break
            status = ("observed_before_reference" if detected_at is not None and detected_at < first else
                      "detected" if detected_at is not None else
                      "missed_before_next_change" if event["end_reason"] == "next_observed_change" else "right_censored_undetected")
            delay = (detected_at - first).total_seconds() / 60 if status == "detected" else None
            weight = weights[observation_id(event)] * (end - start)
            if delay is not None:
                all_delays.append((delay, weight))
            detected_parts.append(detected_at is not None)
            rows.append({**{key: value.isoformat() if hasattr(value, "isoformat") else value for key, value in event.items()},
                         "start_fraction": start, "end_fraction": end, "length_m": weight,
                         "status": status, "detected_at": detected_at.isoformat() if detected_at else None,
                         "delay_from_first_reference_minutes": delay,
                         "observable_followup_minutes": max(0., (end_at - first).total_seconds() / 60)})
        if all(detected_parts):
            fully += 1
        elif any(detected_parts):
            partly += 1
        else:
            undetected += 1
    def length(statuses):
        return math.fsum(row["length_m"] for row in rows if row["status"] in statuses)
    total = math.fsum(event["length_m"] for event in reference["events"])
    detected = length({"detected", "observed_before_reference"})
    delayed_weight = math.fsum(weight for _, weight in all_delays)
    cumulative, p95 = 0., None
    for delay, weight in sorted(all_delays):
        cumulative += weight
        if cumulative >= .95 * delayed_weight:
            p95 = delay
            break
    summary = {"reference_change_count": len(reference["events"]), "fully_detected_change_count": fully,
               "partly_detected_change_count": partly, "undetected_change_count": undetected,
               "reference_changed_length_m": total, "detected_changed_length_m": detected,
               "detected_change_length_fraction": detected / total if total else None,
               "missed_before_next_change_length_m": length({"missed_before_next_change"}),
               "right_censored_undetected_length_m": length({"right_censored_undetected"}),
               "observed_before_reference_length_m": length({"observed_before_reference"}),
               "mean_detection_delay_minutes": math.fsum(delay * weight for delay, weight in all_delays) / delayed_weight if delayed_weight else None,
               "p95_detection_delay_minutes": p95,
               "maximum_reference_gap_minutes": reference["maximum_reference_gap_minutes"],
               "reference_continuity_breaks": reference["continuity_breaks"],
               "detection_basis": "Selected observation availability relative to first new reference snapshot; early observations and censoring separate"}
    return summary, rows
