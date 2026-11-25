"""Audit saved Mapbox leg geometry offline. Never calls a provider."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path
import subprocess

from shapely.geometry import LineString, Point
from shapely.ops import substring

from .beirut_corridors import DEFAULT_CORRIDORS_PATH
from .road_graph import DEFAULT_GRAPH, load_road_graph

AUDIT_KEYS = ["corridors_version", "provider", "snapshot_id", "corridor_id", "leg_id"]
AUDIT_FIELDS = AUDIT_KEYS + [
    "graph_version", "request_started_at", "available_at", "route_status", "reason",
    "expected_overlap", "returned_overlap", "endpoint_offset_m", "backtrack_m",
]
PATH_TOLERANCE_M = 25.0
WAYPOINT_TOLERANCE_M = 35.0
METRES_PER_DEGREE = 111_195
LON_SCALE = METRES_PER_DEGREE * math.cos(math.radians(33.9))


def _read_text_from_git_or_dir(
    filename: str, data_dir: Path | None, git_ref: str | None,
    git_subdir: str = "data/beirut_corridors_live",
) -> str | None:
    if git_ref:
        proc = subprocess.run(
            ["git", "show", f"{git_ref}:{git_subdir}/{filename}"],
            capture_output=True, text=True, encoding="utf-8",
        )
        return proc.stdout if proc.returncode == 0 else None
    if data_dir is None:
        raise ValueError("Provide either --data-dir or --git-ref")
    path = Path(data_dir) / filename
    return path.read_text(encoding="utf-8") if path.is_file() else None


def _xy(lon, lat):
    lon, lat = float(lon), float(lat)
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError("Invalid WGS84 coordinates")
    return lon * LON_SCALE, lat * METRES_PER_DEGREE


def _decode_route(encoded: str) -> LineString:
    """Decode Mapbox polyline6, which stores signed latitude/longitude deltas."""
    values = []
    value = shift = 0
    for char in encoded:
        digit = ord(char) - 63
        if not 0 <= digit <= 63 or shift > 30:
            raise ValueError("Invalid polyline6 geometry")
        value |= (digit & 31) << shift
        if digit & 32:
            shift += 5
        else:
            values.append(~(value >> 1) if value & 1 else value >> 1)
            value = shift = 0
    if shift or len(values) < 4 or len(values) % 2:
        raise ValueError("Incomplete polyline6 geometry")
    lat = lon = 0
    coords = []
    for dlat, dlon in zip(values[::2], values[1::2]):
        lat += dlat
        lon += dlon
        coords.append(_xy(lon / 1e6, lat / 1e6))
    return LineString(coords)


def _expected_leg(network, leg):
    coords = []
    for index, edge_id in enumerate(leg["edge_ids"]):
        u, v, key = network.edge_index[edge_id]
        geom = network.graph.edges[u, v, key]["geometry"]
        points = [_xy(*p) for p in geom.coords]
        source = Point(_xy(network.graph.nodes[u]["lon"], network.graph.nodes[u]["lat"]))
        dest = Point(_xy(network.graph.nodes[v]["lon"], network.graph.nodes[v]["lat"]))
        first, last = Point(points[0]), Point(points[-1])
        if first.distance(source) + last.distance(dest) > last.distance(source) + first.distance(dest):
            points.reverse()
        line = LineString(points)
        start = line.project(Point(_xy(leg["start_lon"], leg["start_lat"]))) if index == 0 else 0.0
        end = (line.project(Point(_xy(leg["end_lon"], leg["end_lat"])))
               if index == len(leg["edge_ids"]) - 1 else line.length)
        if end <= start:
            raise ValueError(f"Invalid configured direction for {leg['leg_id']}")
        if coords and Point(coords[-1]).distance(Point(points[0])) > PATH_TOLERANCE_M:
            raise ValueError(f"Disconnected configured edges for {leg['leg_id']}")
        coords.extend(substring(line, start, end).coords)
    return LineString(coords)


def _returned_legs(response, count):
    route = response["routes"][0]
    if len(route["legs"]) != count or len(response["waypoints"]) != count + 1:
        raise ValueError("Missing returned legs or checkpoints")
    line = _decode_route(route["geometry"])
    points = [Point(_xy(*w["location"])) for w in response["waypoints"]]
    positions = [line.project(p) for p in points]
    if (line.length <= 0 or any(a >= b for a, b in zip(positions, positions[1:]))
            or any(line.distance(p) > 5 for p in points)
            or positions[0] > 5 or line.length - positions[-1] > 5):
        raise ValueError("Returned checkpoints do not follow the route in order")
    return [substring(line, start, end) for start, end in zip(positions, positions[1:])]


def _compare_leg(expected, returned):
    a, b = Point(expected.coords[0]), Point(expected.coords[-1])
    c, d = Point(returned.coords[0]), Point(returned.coords[-1])
    offset = max(a.distance(c), b.distance(d))
    forward = a.distance(c) + b.distance(d)
    reverse = a.distance(d) + b.distance(c)
    if reverse + max(1.0, min(PATH_TOLERANCE_M, 0.1 * expected.length)) < forward:
        return {"route_status": "diverted", "reason": "reversed_endpoints", "endpoint_offset_m": round(offset, 1)}

    # Measure both directions so omitted portions and added detours both count.
    expected_overlap = min(1.0, expected.intersection(returned.buffer(PATH_TOLERANCE_M)).length / expected.length)
    returned_overlap = min(1.0, returned.intersection(expected.buffer(PATH_TOLERANCE_M)).length / returned.length)
    backtrack = 0.0
    furthest = 0.0
    sample_count = max(2, math.ceil(returned.length / PATH_TOLERANCE_M))
    for i in range(sample_count + 1):
        position = expected.project(returned.interpolate(i / sample_count, normalized=True))
        backtrack = max(backtrack, furthest - position)
        furthest = max(furthest, position)
    if min(expected_overlap, returned_overlap) < 0.8 or backtrack > 2 * PATH_TOLERANCE_M:
        status, reason = "diverted", "path_overlap_or_direction"
    elif min(expected_overlap, returned_overlap) < 0.95 or offset > WAYPOINT_TOLERANCE_M:
        status, reason = "uncertain", "borderline_overlap_or_checkpoint_offset"
    else:
        status, reason = "usable", "path_and_direction_match"
    return dict(route_status=status, reason=reason, expected_overlap=round(expected_overlap, 4),
                returned_overlap=round(returned_overlap, 4), endpoint_offset_m=round(offset, 1),
                backtrack_m=round(backtrack, 1))


def audit_saved_routes(config_path, graph_path, output, *, data_dir=None, git_ref=None):
    """Write one audit row per recorded leg in the selected configuration."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    version = config["corridors_version"]
    graph_version = config["graph_version"]
    network = load_road_graph(graph_path, expected_version=graph_version)
    corridors = {c["corridor_id"]: c["legs"] for c in config["corridors"]}
    expected = {leg["leg_id"]: _expected_leg(network, leg) for legs in corridors.values() for leg in legs}

    def read(name):
        return _read_text_from_git_or_dir(name, data_dir, git_ref)

    obs_text, runs_text = read("observations.csv"), read("runs.jsonl")
    if not obs_text or not runs_text:
        raise FileNotFoundError("An audit needs observations.csv, runs.jsonl and their saved raw files")
    observations = [row for row in csv.DictReader(io.StringIO(obs_text))
                    if row["corridors_version"] == version]
    if not observations:
        raise ValueError(f"No observations for {version}")
    checks = {}
    raw_snapshots = 0
    for entry in map(json.loads, filter(str.strip, runs_text.splitlines())):
        if entry["corridors_version"] != version or entry["provider"] != "mapbox":
            continue
        filename = entry["raw_file"]
        if Path(filename).name != filename:
            raise ValueError("Unexpected raw filename in run ledger")
        text = read(f"raw/{filename}")
        if not text:
            continue
        raw = json.loads(text)
        sid = entry["snapshot_id"]
        if (raw.get("corridors_version"), raw.get("snapshot_id"), raw.get("provider")) != (version, sid, "mapbox"):
            raise ValueError(f"Raw response identity disagrees with run ledger for {sid}")
        raw_snapshots += 1
        for item in raw["results"]:
            cid = item["corridor_id"]
            legs = corridors[cid]
            try:
                actual = _returned_legs(item["response"], len(legs))
            except (KeyError, IndexError, ValueError, TypeError):
                for leg in legs:
                    checks[sid, cid, leg["leg_id"]] = dict(route_status="uncertain", reason="unusable_raw_geometry")
                continue
            for leg, line in zip(legs, actual):
                leg_id = leg["leg_id"]
                checks[sid, cid, leg_id] = _compare_leg(expected[leg_id], line)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=AUDIT_FIELDS)
        writer.writeheader()
        for obs in observations:
            check = checks.get((obs["snapshot_id"], obs["corridor_id"], obs["leg_id"])) if obs["provider"] == "mapbox" else None
            if check is None:
                reason = "missing_raw_leg" if obs["provider"] == "mapbox" else "unsupported_provider"
                check = dict(route_status="uncertain", reason=reason)
            writer.writerow({
                **{key: obs[key] for key in AUDIT_KEYS + ["request_started_at", "available_at"]},
                "graph_version": graph_version, **check,
            })
            counts[check["route_status"]] += 1
    return {"corridors_version": version, "raw_snapshots": raw_snapshots, "route_status_counts": dict(counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path)
    source.add_argument("--git-ref")
    parser.add_argument("--config", type=Path, default=DEFAULT_CORRIDORS_PATH)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = audit_saved_routes(args.config, args.graph, args.output,
                                    data_dir=args.data_dir, git_ref=args.git_ref)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Corridor audit error: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
