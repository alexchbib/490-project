"""Build a local, clickable matching review and optional cached-OSM diagnostic. No scraping."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

from shapely.geometry import box
from shapely.strtree import STRtree

from .map_matching import GeometryMatcher, MatchSettings, SectionMatcher
from .road_graph import DEFAULT_GRAPH, load_road_graph

ROOT = Path(__file__).resolve().parent.parent


def cached_ways(path, projection, envelope):
    payload = json.loads(Path(path).read_text())
    elements = payload.get("elements", [])
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in elements if e.get("type") == "node"}
    features, lines = [], []
    for element in elements:
        tags = element.get("tags", {})
        if element.get("type") != "way" or not tags.get("highway"):
            continue
        coordinates = [nodes.get(n) for n in element.get("nodes", [])]
        if len(coordinates) < 2 or any(p is None for p in coordinates):
            continue
        line = projection.line(coordinates)
        if not line.intersects(envelope):
            continue
        lines.append(line)
        features.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": coordinates},
            "properties": {"osm_way_id": element["id"], **{k: tags.get(k) for k in (
                "name", "highway", "oneway", "access", "motor_vehicle", "bridge", "tunnel", "layer")}}})
    return features, lines


def alignment(piece, line):
    """Same three-point/axial diagnostics as the matcher; no directional inference."""
    samples = [piece.interpolate(f, normalized=True) for f in (0, .5, 1)]
    distances = [p.distance(line) for p in samples]
    positions = [line.project(p) for p in samples]
    before = line.interpolate(max(0, positions[1] - 1))
    after = line.interpolate(min(line.length, positions[1] + 1))
    dx, dy = piece.coords[-1][0] - piece.coords[0][0], piece.coords[-1][1] - piece.coords[0][1]
    ex, ey = after.x - before.x, after.y - before.y
    denominator = math.hypot(dx, dy) * math.hypot(ex, ey)
    angle = math.degrees(math.acos(min(1., abs((dx * ex + dy * ey) / denominator)))) if denominator else 90.
    return {"mean_distance_m": sum(distances) / 3, "max_distance_m": max(distances),
            "axial_angle_degrees": angle, "projected_span_m": max(positions) - min(positions)}


def diagnose(features, matcher, raw_features, raw_lines):
    tree = STRtree(raw_lines) if raw_lines else None
    counts, diagnostics = Counter(), []
    for feature in features:
        p = feature["properties"]
        if p["spatial_status"] != "unmatched":
            continue
        piece = matcher.projection.line(feature["geometry"]["coordinates"])
        graph_index = int(matcher.tree.nearest(piece.interpolate(.5, normalized=True)))
        nearest = {"edge_id": matcher.edge_ids[graph_index], **alignment(piece, matcher.lines[graph_index])}
        raw_candidates = []
        if tree is not None:
            for index in tree.query(piece.buffer(matcher.settings.distance_m)):
                metrics = alignment(piece, raw_lines[index])
                if (metrics["max_distance_m"] <= matcher.settings.distance_m
                        and metrics["axial_angle_degrees"] <= matcher.settings.angle_degrees
                        and metrics["projected_span_m"] >= .5 * piece.length):
                    raw_candidates.append({**raw_features[index]["properties"], **metrics})
        raw_candidates.sort(key=lambda r: (r["mean_distance_m"], r["osm_way_id"]))
        status = ("cache_alignment_only" if raw_candidates else "no_cache_alignment") if tree is not None else "cache_not_supplied"
        diagnostic = {"segment_id": p["segment_id"], "diagnostic": status,
                      "nearest_graph": nearest, "cache_candidates": raw_candidates}
        p["diagnostic"] = diagnostic
        diagnostics.append(diagnostic)
        counts[status] += 1
    return diagnostics, dict(counts)


def build_review(matches_dir, output, graph=DEFAULT_GRAPH, osm_cache=None):
    matches_dir, output = Path(matches_dir), Path(output)
    if output.exists():
        raise ValueError("Output exists; use a new directory to preserve review files")
    report = json.loads((matches_dir / "report.json").read_text())
    payload = json.loads((matches_dir / "matches.geojson").read_text())
    network = load_road_graph(graph, expected_version=report["graph_version"])
    for key in ("graph_version", "match_version"):
        if payload["metadata"][key] != report[key] or any(
                f["properties"][key] != report[key] for f in payload["features"]):
            raise ValueError(f"Matching artifact {key} mismatch")
    features = payload["features"]
    if not features:
        raise ValueError("No fragments to review")
    section_mode = report.get("observation_unit") == "road_section"
    matcher_type = SectionMatcher if section_mode else GeometryMatcher
    matcher = matcher_type(network, MatchSettings(**report["settings"]))
    points = [matcher.projection.xy(c) for f in features for c in f["geometry"]["coordinates"]]
    envelope = box(min(p[0] for p in points), min(p[1] for p in points),
                   max(p[0] for p in points), max(p[1] for p in points)).buffer(150)
    indices = set(map(int, matcher.tree.query(envelope)))
    # Include every eligible candidate even if its geometry lies beyond the local envelope.
    candidate_ids = {c["edge_id"] for f in features for c in f["properties"]["candidates"]}
    indices.update(i for i, edge_id in enumerate(matcher.edge_ids) if edge_id in candidate_ids)
    roads = []
    for i in sorted(indices):
        edge_id = matcher.edge_ids[i]
        u, v, key = network.edge_index[edge_id]
        attrs = network.graph.edges[u, v, key]
        # GeometryMatcher orients eligible lines u→v; unknown orientation stays explicitly unknown.
        roads.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": [
            matcher.projection.lonlat(p) for p in matcher.lines[i].coords]}, "properties": {
                "edge_id": edge_id, "u": u, "v": v, "name": attrs.get("name", ""),
                "topology_orientation": "not_applicable_undirected_section" if section_mode else matcher.orientation[edge_id],
                "section_id": matcher.section_by_edge[edge_id] if section_mode else None}})
    raw_features, raw_lines = cached_ways(osm_cache, matcher.projection, envelope) if osm_cache else ([], [])
    diagnostics, counts = diagnose(features, matcher, raw_features, raw_lines)
    summary = {"graph_version": network.graph_version, "match_version": report["match_version"],
        "observation_unit": report.get("observation_unit", "directed_edge"),
        "fragments": len(features), "status_counts": report["spatial_status_counts"],
        "unmatched_diagnostics": counts, "cache": str(osm_cache) if osm_cache else None,
        "cache_sha256": hashlib.sha256(Path(osm_cache).read_bytes()).hexdigest() if osm_cache else None,
        "network_requests": 0, "note": "Cache alignment suggests missing/shifted processed geometry, not a verified road match, driving access, or traffic direction. Nearest graph is selected by fragment midpoint; distances sample start/middle/end."}
    data = {"summary": summary, "features": features, "roads": roads, "cached_ways": raw_features}
    output.mkdir(parents=True)
    for name in ("index.html", "app.mjs", "model.mjs", "style.css"):
        shutil.copyfile(ROOT / "map_viewer/review" / name, output / name)
    shutil.copytree(ROOT / "map_viewer/dist/vendor", output / "vendor")
    (output / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    (output / "diagnostics.json").write_text(json.dumps({**summary, "unmatched": diagnostics}, indent=2))
    with (output / "unmatched_diagnostics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["segment_id", "diagnostic", "nearest_graph_edge_id",
            "nearest_graph_max_distance_m", "nearest_graph_angle_degrees", "cache_way_ids"])
        writer.writeheader()
        for row in diagnostics:
            writer.writerow({"segment_id": row["segment_id"], "diagnostic": row["diagnostic"],
                "nearest_graph_edge_id": row["nearest_graph"]["edge_id"],
                "nearest_graph_max_distance_m": row["nearest_graph"]["max_distance_m"],
                "nearest_graph_angle_degrees": row["nearest_graph"]["axial_angle_degrees"],
                "cache_way_ids": json.dumps([c["osm_way_id"] for c in row["cache_candidates"]])})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--osm-cache", type=Path, help="Existing Overpass JSON, never downloaded")
    args = parser.parse_args()
    try:
        summary = build_review(args.matches, args.output, args.graph, args.osm_cache)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"Review map failed: {error}\n")
    print(json.dumps(summary, indent=2))
    print(f"Serve locally: python3 -m http.server 8001 --bind 127.0.0.1 --directory {args.output}")
    print("Open http://localhost:8001 — no provider requests; original captures and graph unchanged.")


if __name__ == "__main__":
    main()
