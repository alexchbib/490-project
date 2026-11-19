"""Offline graph matching/review of saved actual traffic intervals. Never scrapes or trains."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random

from shapely.geometry import box, shape

from .apify_fetch import ACTORS
from .collect_region import check_capture, inspect_footprint
from .collected import normalize_traffic, read_capture, timestamp
from .observation_time import CLOCK_FIELDS, clocks, freshness_at
from .map_matching import GeometryMatcher, MatchSettings, SectionMatcher, union_length
from .region import DEFAULT_REGION, load_region, tile_bounds, tile_xy
from .road_graph import DEFAULT_GRAPH, load_road_graph
from .route_candidates import target_polygon, write_csv

ALGORITHM = "local_geometry_fragment_candidates_v1"
REVIEW_FIELDS = ["match_version", "segment_id", "decision", "edge_id", "reviewer", "direction_evidence", "section_id", "match_evidence"]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def capture_features(path):
    """Import a historical area capture without pretending a new A→B acquired it."""
    path = Path(path)
    raw, metadata, _, _ = read_capture(path)
    if metadata.get("actor") != ACTORS["traffic"] or metadata.get("status") != "SUCCEEDED" or not metadata.get("run_id") or metadata.get("client_error_type"):
        raise ValueError("Requires a completed traffic capture with a run ID and no client error")
    payload = metadata["input"]
    zoom, radius = payload["zoom"], payload["radius"]
    if type(zoom) is not int or not 10 <= zoom <= 20 or type(radius) is not int or not 0 <= radius <= 5:
        raise ValueError("Invalid saved zoom/radius")
    x, y = tile_xy(float(payload["lat"]), float(payload["lon"]), zoom)
    left, _, _, north = tile_bounds(x - radius, y - radius, zoom)
    _, south, right, _ = tile_bounds(x + radius, y + radius, zoom)
    request = {"actor_input": payload, "center_tile": [x, y], "bounds": [left, south, right, north],
               "tile_units": (2 * radius + 1) ** 2, "max_charge_usd": metadata["max_charge_usd"]}
    footprint = inspect_footprint(path, request)
    check_capture(metadata, footprint, request)
    rows, report = normalize_traffic(raw, metadata)
    context = box(*footprint["context_envelope_bounds"])
    retained = [row for row in rows if shape(json.loads(row["geometry"])).intersects(context)]
    report["outside_context_intervals"] = len(rows) - len(retained)
    raw_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    features = [{"type": "Feature", "geometry": json.loads(row["geometry"]), "properties": {
        "run_id": metadata["run_id"], "interval_id": row["interval_id"],
        "collection_started_at": row["request_started_at"], "collected_at": row["capture_at"],
        **{key: row.get(key) for key in CLOCK_FIELDS},
        "raw_speed_level": row["speed_level"], "source": row["source"], "direction": "unverified",
        "raw_capture_sha256": raw_digest}} for row in retained]
    return features, report


def load_records(network, captures=None, intervals=None):
    features, reports = [], []
    if intervals is not None:
        payload = json.loads(Path(intervals).read_text())
        if payload.get("type") != "FeatureCollection" or payload.get("metadata", {}).get("graph_version") != network.graph_version:
            raise ValueError("Normalized intervals must declare this exact graph version")
        features = payload["features"]
        if any(feature.get("properties", {}).get("graph_version") != network.graph_version for feature in features):
            raise ValueError("Interval graph version mismatch")
        source_digest = hashlib.sha256(Path(intervals).read_bytes()).hexdigest()
        for feature in features:
            feature["properties"]["source_payload_sha256"] = source_digest
        reports.append({"file": str(intervals), "accepted_intervals": len(features)})
    else:
        for path in sorted(map(Path, captures or [])):
            try:
                rows, report = capture_features(path)
                features.extend(rows)
                reports.append({"file": str(path), "accepted_intervals": len(rows), **report})
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
                reports.append({"file": str(path), "skipped": str(error)})
    records, duplicates = {}, 0
    for feature in features:
        properties = feature["properties"]
        started, available = timestamp(properties["collection_started_at"]), timestamp(properties["available_at"])
        if available < started:
            raise ValueError("Observation availability precedes collection")
        collected = timestamp(properties.get("collected_at", properties.get("response_received_at") or started))
        timing = clocks(properties, collected)
        level = properties["raw_speed_level"]
        if type(level) is not int or level not in {1, 2, 3, 4, 6} or not properties.get("run_id"):
            raise ValueError("Interval requires a source-native traffic category and run ID")
        record = {"geometry": feature["geometry"], "interval_id": properties["interval_id"],
            "run_id": properties["run_id"], "collection_started_at": started.isoformat(),
            "collected_at": collected.isoformat(), **timing, "raw_speed_level": level,
            "source": properties.get("source"),
            "source_payload_sha256": properties.get("source_payload_sha256", properties.get("raw_capture_sha256")),
            "direction": "unverified"}
        identifier = "observation-" + digest(record)
        if identifier in records:
            duplicates += 1
        records[identifier] = {"record_id": identifier, **record}
    return sorted(records.values(), key=lambda row: row["record_id"]), {"sources": reports,
        "duplicate_observations_removed": duplicates, "usable_input_observations": len(records)}


def match_records(matcher, records):
    version = "graph-matches-" + digest({"algorithm": matcher.algorithm, "graph_version": matcher.network.graph_version,
        "settings": asdict(matcher.settings), "records": records})
    segments, rejected, cache = [], [], {}
    for record in records:
        try:
            key = digest(record["geometry"])
            if key not in cache:
                cache[key] = matcher.match(record["geometry"])
            for row in deepcopy(cache[key]):
                row.update({name: value for name, value in record.items() if name != "geometry"})
                if matcher.observation_unit == "road_section":
                    row["direction"] = "unspecified"
                row["segment_id"] = f"{record['record_id']}:{row['part_index']}:{row['piece_index']}"
                row["match_version"] = version
                row["graph_version"] = matcher.network.graph_version
                segments.append(row)
        except (ValueError, KeyError, TypeError) as error:
            rejected.append({"record_id": record["record_id"], "reason": str(error)})
    return version, segments, rejected


def apply_reviews(segments, match_version, path=None):
    """Version-bound spatial reviews create sections; directed labels also require direction evidence."""
    result = deepcopy(segments)
    lookup = {row["segment_id"]: row for row in result}
    if path is not None:
        import csv
        seen = set()
        with Path(path).open(newline="") as file:
            for review in csv.DictReader(file):
                if review.get("match_version") != match_version:
                    raise ValueError("Review version differs from this graph/input/settings run")
                identifier = review["segment_id"]
                if identifier not in lookup or identifier in seen:
                    raise ValueError("Review contains unknown or duplicate segment IDs")
                seen.add(identifier)
                decision = review["decision"].strip().lower()
                if decision in {"", "pending"}:
                    continue
                if decision not in {"accept", "reject", "uncertain"} or not review.get("reviewer", "").strip():
                    raise ValueError("Review decision must be accept/reject/uncertain with a named reviewer")
                row = lookup[identifier]
                if decision == "accept":
                    if row.get("observation_unit") == "road_section":
                        section_id = int(review.get("section_id", ""))
                        candidate = next((c for c in row["candidates"] if c["section_id"] == section_id), None)
                        if candidate is None:
                            raise ValueError("Accepted section must be an eligible spatial candidate")
                        if not review.get("match_evidence", "").strip():
                            raise ValueError("Accepting a road section requires spatial match evidence")
                        if review.get("edge_id", "").strip():
                            raise ValueError("Section review cannot select a directed edge")
                        row.update(section_id=section_id, usable_section_observation=True,
                            reviewed_match=deepcopy(candidate), match_evidence=review["match_evidence"])
                    else:
                        edge_id = int(review["edge_id"])
                        candidate = next((c for c in row["candidates"] if c["edge_id"] == edge_id), None)
                        if candidate is None or candidate["topology_orientation"] == "topology_orientation_unverified":
                            raise ValueError("Accepted edge must be an eligible candidate with known topology orientation")
                        if not review.get("direction_evidence", "").strip():
                            raise ValueError("Accepting a directed observation requires traffic-direction evidence")
                        row.update(edge_id=edge_id, usable_directed_observation=True, reviewed_match=deepcopy(candidate))
                row.update(review_status=decision, reviewer=review["reviewer"],
                           direction_evidence=review.get("direction_evidence", ""))
    # Even reviewed fragments cannot override contradictory simultaneous categories.
    groups = defaultdict(list)
    for row in result:
        if row["usable_directed_observation"]:
            groups[("directed_edge", row["edge_id"], freshness_at(row))].append(row)
        elif row.get("usable_section_observation"):
            groups[("road_section", row["section_id"], freshness_at(row))].append(row)
    conflicts = set()
    for group in groups.values():
        ordered = sorted(group, key=lambda row: row["reviewed_match"]["edge_start_m"])
        for i, a in enumerate(ordered):
            for b in ordered[i + 1:]:
                if b["reviewed_match"]["edge_start_m"] >= a["reviewed_match"]["edge_end_m"]:
                    break
                if a["raw_speed_level"] != b["raw_speed_level"]:
                    conflicts.update((a["segment_id"], b["segment_id"]))
    for identifier in conflicts:
        row = lookup[identifier]
        row.update(edge_id=None, usable_directed_observation=False, review_status="conflicting_categories")
        if row.get("observation_unit") == "road_section":
            row.update(section_id=None, usable_section_observation=False)
    return result


def summarize(network, region, settings, match_version, segments, rejected, inputs, observation_unit=None):
    polygon = target_polygon(region)
    target_ids = {edge_id for edge_id, location in network.edge_index.items()
                  if polygon.intersects(network.graph.edges[location]["geometry"])}
    confirmed = [row for row in segments if row["usable_directed_observation"]]
    confirmed_sections = [row for row in segments if row.get("usable_section_observation")]
    unit = observation_unit or (segments[0].get("observation_unit", "directed_edge") if segments else "directed_edge")
    target_sections = {int(network.graph.edges[network.edge_index[e]]["section_id"]) for e in target_ids
                       if "section_id" in network.graph.edges[network.edge_index[e]]}
    source_length = math.fsum(row["source_length_m"] for row in segments)
    supported = math.fsum(row["source_length_m"] for row in segments if row["candidates"])
    return {"matching_schema_version": 2 if unit == "road_section" else 1,
        "algorithm": SectionMatcher.algorithm if unit == "road_section" else ALGORITHM,
        "observation_unit": unit, "match_version": match_version,
        "graph_version": network.graph_version, "region_version": "region-" + digest(region),
        "settings": asdict(settings), "input": inputs, "rejected_observations": rejected,
        "segments": len(segments), "spatial_status_counts": dict(Counter(row["spatial_status"] for row in segments)),
        "review_status_counts": dict(Counter(row["review_status"] for row in segments)),
        "manually_reviewed_fragments": sum(row["review_status"] != "pending" for row in segments),
        "source_length_m": source_length, "source_length_with_candidate_fraction": supported / source_length if source_length else 0.,
        "confirmed_directed_fragments": len(confirmed),
        "confirmed_edges_with_partial_observations": len({row["edge_id"] for row in confirmed}),
        "confirmed_target_edges_with_partial_observations": len({row["edge_id"] for row in confirmed} & target_ids),
        "fixed_target_directed_edge_count": len(target_ids), "network_requests": 0, "trained_model": False,
        "confirmed_section_fragments": len(confirmed_sections),
        "confirmed_sections_with_partial_observations": len({r["section_id"] for r in confirmed_sections}),
        "fixed_target_section_count": len(target_sections),
        "limitations": ["Spatial candidate rates are diagnostics, not matching accuracy or monitored road coverage.",
            "Traffic direction is unverified in source captures; coordinate order, nearest-road distance and route intent do not verify it.",
            "Only version-bound reviews with independent direction evidence produce directed fragments.",
            "Road-section reviews require spatial evidence only; section categories have unspecified direction and are never copied to directed edges.",
            "Fragments are partial edge observations; their categories are not copied to whole roads or missing directions.",
            "Local equirectangular geometry uses approximate metres within 100 km, with uncalibrated distance/angle tolerances.",
            "No trajectory, road-level/bridge/tunnel identifier or physical traffic ground truth is available to resolve all ambiguities.",
            "These captures are historical. Collection age and provider observation time are distinct.",
            "Graph omissions, including Nahr el Kalb, remain unknown; no source roads are invented."]}


def sample_segments(segments, maximum=12, seed=42):
    groups = defaultdict(list)
    for row in sorted(segments, key=lambda row: row["segment_id"]):
        groups[row["spatial_status"]].append(row)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    chosen = []
    while len(chosen) < maximum and any(groups.values()):
        for status in sorted(groups):
            if groups[status] and len(chosen) < maximum:
                chosen.append(groups[status].pop())
    return chosen


def export_matches(network, region, matcher, report, segments, output, plot=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, indent=2))
    features, observations, section_observations = [], [], []
    for row in segments:
        features.append({"type": "Feature", "geometry": row["geometry"],
                         "properties": {key: value for key, value in row.items() if key != "geometry"}})
        if row["usable_directed_observation"]:
            observations.append({key: row[key] for key in ("match_version", "graph_version", "segment_id", "record_id",
                "interval_id", "run_id", "source", "edge_id", "raw_speed_level", "collection_started_at", "available_at",
                "source_observed_at", "reviewer", "direction_evidence")} | {
                    **{key: row.get(key) for key in CLOCK_FIELDS},
                    "collected_at": row.get("collected_at", row["collection_started_at"]),
                    "source_payload_sha256": row.get("source_payload_sha256"),
                    "scope": "partial_edge_fragment", "edge_start_m": row["reviewed_match"]["edge_start_m"],
                    "edge_end_m": row["reviewed_match"]["edge_end_m"],
                    "edge_geometry_length_m": row["reviewed_match"]["edge_geometry_length_m"]})
        if row.get("usable_section_observation"):
            match = row["reviewed_match"]
            section_observations.append({key: row.get(key) for key in (
                "graph_version", "match_version", "segment_id", "record_id", "interval_id", "run_id", "source",
                "section_id", "raw_speed_level", "collection_started_at", "collected_at", "source_payload_sha256",
                "reviewer", "match_evidence")} | {**{key: row.get(key) for key in CLOCK_FIELDS},
                "scope": "partial_section_fragment", "observation_unit": "road_section", "direction": "unspecified",
                "section_key": match["section_key"], "osm_way_ids": json.loads(match["osm_way_ids"]),
                "section_start_m": match["section_start_m"], "section_end_m": match["section_end_m"],
                "section_geometry_length_m": match["section_geometry_length_m"], "geometry": row["geometry"]})
    (output / "matches.geojson").write_text(json.dumps({"type": "FeatureCollection", "metadata": {
        "match_version": report["match_version"], "graph_version": network.graph_version,
        "observation_unit": report.get("observation_unit", "directed_edge"),
        "note": "Candidates require review. Section observations never establish directed traffic."},
        "features": features}, separators=(",", ":")))
    (output / "directed_observations.json").write_text(json.dumps({"graph_version": network.graph_version,
        "match_version": report["match_version"], "scope": "partial_edge_fragments", "observations": observations}, indent=2))
    (output / "section_observations.json").write_text(json.dumps({"graph_version": network.graph_version,
        "match_version": report["match_version"], "observation_unit": "road_section", "direction": "unspecified",
        "scope": "partial_section_fragments", "observations": section_observations}, indent=2))
    template = [{"match_version": report["match_version"], "segment_id": row["segment_id"], "decision": "pending",
                 "edge_id": "", "reviewer": "", "direction_evidence": "", "section_id": "", "match_evidence": ""} for row in segments]
    write_csv(output / "review_template.csv", REVIEW_FIELDS, template)
    sample = sample_segments(segments)
    write_csv(output / "review_sample.csv", ["segment_id", "record_id", "spatial_status", "candidate_edge_ids", "raw_speed_level"],
              [{"segment_id": row["segment_id"], "record_id": row["record_id"], "spatial_status": row["spatial_status"],
                "candidate_edge_ids": json.dumps([c["edge_id"] for c in row["candidates"]]),
                "raw_speed_level": row["raw_speed_level"]} for row in sample])
    ranges = defaultdict(list)
    for row in observations:
        ranges[row["edge_id"]].append((row["edge_start_m"], row["edge_end_m"]))
    write_csv(output / "reviewed_fragment_coverage.csv", ["edge_id", "covered_geometry_length_m", "note"],
              [{"edge_id": edge_id, "covered_geometry_length_m": union_length(pieces),
                "note": "Union across selected dates; not instantaneous/full-edge traffic coverage"} for edge_id, pieces in sorted(ranges.items())])
    section_ranges = defaultdict(list)
    for row in section_observations:
        section_ranges[row["section_id"]].append((row["section_start_m"], row["section_end_m"]))
    write_csv(output / "reviewed_section_coverage.csv", ["section_id", "covered_geometry_length_m", "note"],
        [{"section_id": s, "covered_geometry_length_m": union_length(pieces),
          "note": "Union across captures; partial unspecified-direction source observations, not whole-road traffic"}
         for s, pieces in sorted(section_ranges.items())])
    if plot:
        draw_review(matcher, sample, output / "review_samples.png")


def draw_review(matcher, sample, path):
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/traffic-sensing-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(4, 3, figsize=(15, 16))
    for axis, row in zip(axes.flat, sample):
        line = matcher.projection.line(row["geometry"]["coordinates"])
        center = line.interpolate(.5, normalized=True)
        indices = matcher.tree.query(center.buffer(60))
        candidates = {c["edge_id"] for c in row["candidates"]}
        for index in indices:
            road, edge_id = matcher.lines[index], matcher.edge_ids[index]
            axis.plot(*road.xy, color="#3d668c" if edge_id in candidates else "#ccd0d3", linewidth=2 if edge_id in candidates else 1)
            if edge_id in candidates:
                point = road.interpolate(road.project(center))
                axis.annotate(str(edge_id), (point.x, point.y), xytext=(4, 5 + 9 * (edge_id % 3)),
                              textcoords="offset points", fontsize=7)
        axis.plot(*line.xy, color="#e58a20", linewidth=3, alpha=.8)
        axis.set(xlim=(center.x - 60, center.x + 60), ylim=(center.y - 60, center.y + 60))
        axis.set_aspect("equal")
        axis.set_title(row["spatial_status"] + "\n" + row["segment_id"][-25:], fontsize=8)
        axis.tick_params(labelsize=6)
    for axis in list(axes.flat)[len(sample):]:
        axis.axis("off")
    figure.suptitle("Review sample — orange: source fragment; blue: candidate edges; grey: nearby graph\n"
                    "Local approximate metres. Geometry does not establish traffic direction or vertical road level.", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, .96))
    figure.savefig(path, dpi=140)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--captures", type=Path, help="Directory of raw captures and sidecars")
    mode.add_argument("--capture", type=Path, nargs="+", help="Specific raw capture files with sidecars")
    mode.add_argument("--intervals", type=Path, help="route_acquisition normalized/intervals.geojson")
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--region", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--output", type=Path, default=Path("outputs/graph_matching"))
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--observation-unit", choices=("road_section", "directed_edge"),
        help="Defaults to road_section for original monitoring snapshots, directed_edge for legacy graphs")
    parser.add_argument("--max-intervals", type=int, default=0, help="Seeded observation subset; 0 means all accepted observations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--distance-m", type=float, default=12.)
    parser.add_argument("--angle-degrees", type=float, default=25.)
    parser.add_argument("--ambiguity-margin-m", type=float, default=3.)
    parser.add_argument("--segment-m", type=float, default=15.)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.max_intervals < 0:
        parser.error("Maximum intervals must be nonnegative")
    if args.output.exists():
        parser.error("Output directory already exists; keep reviews/results and choose a new directory")
    try:
        network, region = load_road_graph(args.graph), load_region(args.region)
        settings = MatchSettings(args.distance_m, args.angle_degrees, args.ambiguity_margin_m, args.segment_m)
        settings.validate()
        captures = ([p.with_name(p.name.replace(".metadata.json", ".json")) for p in args.captures.glob("*.metadata.json")]
                    if args.captures else args.capture)
        records, inputs = load_records(network, captures, args.intervals)
        if args.max_intervals and len(records) > args.max_intervals:
            records = sorted(random.Random(args.seed).sample(records, args.max_intervals), key=lambda row: row["record_id"])
        inputs.update(selected_observations=len(records), subset=bool(args.max_intervals and len(records) < inputs["usable_input_observations"]), seed=args.seed)
        print(f"Matching {len(records)} actual observations against {len(network.edge_index)} directed graph edges...", flush=True)
        unit = args.observation_unit or ("road_section" if network.graph.graph.get("monitoring_schema_version") == 1 else "directed_edge")
        matcher = SectionMatcher(network, settings) if unit == "road_section" else GeometryMatcher(network, settings)
        version, segments, rejected = match_records(matcher, records)
        segments = apply_reviews(segments, version, args.reviews)
        report = summarize(network, region, settings, version, segments, rejected, inputs, unit)
        export_matches(network, region, matcher, report, segments, args.output, not args.no_plot)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        parser.exit(1, f"Graph matching failed: {error}\n")
    print(f"{len(segments)} fragments; {len(rejected)} rejected observations; {report['source_length_with_candidate_fraction']:.1%} of valid source length has spatial candidates.")
    print(f"Confirmed directed fragments: {report['confirmed_directed_fragments']}; candidate rate is not matching accuracy.")
    print(f"Observation unit: {unit}; confirmed road-section fragments: {report['confirmed_section_fragments']}.")
    print(f"Files: {args.output.resolve()}. No provider requests, training or live-map changes.")


if __name__ == "__main__":
    main()
