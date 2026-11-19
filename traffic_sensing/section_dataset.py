"""Build recorded section events from reviewed fragments and saved acquisition journals. Offline only."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

from shapely.geometry import box
from shapely.strtree import STRtree

from .apify_fetch import ACTORS
from .collected import read_capture
from .cost_accounting import capture_manifest, validate_manifest
from .graph_replay import content_hash, utc, validate_dataset
from .match_traffic import capture_features
from .monitoring_units import support_catalog
from .observation_time import CLOCK_FIELDS
from .region import DEFAULT_REGION, load_region
from .road_graph import DEFAULT_GRAPH, load_road_graph


def acquisitions(directories):
    """Keep scheduled missing slots; never substitute a fresh request for a missed job."""
    rounds, captures, requests, expense_rows = defaultdict(dict), {}, {}, {}
    sources = []
    for directory in map(Path, directories):
        plan = json.loads((directory / "plan.json").read_text())
        journal = json.loads((directory / "execution.json").read_text())
        reference = plan.get("kind") == "independent_reference_campaign"
        patches = plan["patches"] if reference else plan["requests"]
        by_patch = {p["patch_id"]: p for p in patches}
        for patch_id, patch in by_patch.items():
            contract = {k: patch[k] for k in ("actor_input", "bounds", "tile_units")}
            if patch_id in requests and requests[patch_id] != contract:
                raise ValueError("A patch ID has different acquisition geometry/settings")
            requests[patch_id] = contract
        attempts = journal.get("attempts", [])
        if reference:
            jobs = {job["job_id"]: job for job in plan["jobs"] if job["source"] == "traffic"}
            known_slots = {a["job_id"] for a in attempts} | set(journal.get("missed_jobs", []))
            for job_id, job in jobs.items():
                if job_id in known_slots:
                    rounds[utc(job["scheduled_at"])].setdefault(job["patch_id"], None)
            paths = [(directory / "captures" / (a["job_id"] + ".json"), jobs[a["job_id"]]["patch_id"],
                      utc(jobs[a["job_id"]]["scheduled_at"])) for a in attempts
                     if a.get("status") == "SUCCEEDED" and a["job_id"] in jobs]
        else:
            paths = [(Path(a["output"]), a["patch_id"], None) for a in attempts if a.get("status") == "SUCCEEDED"]
            if not paths:
                raise ValueError("Regional collection has no completed captures")
        batch_at = None
        validated = []
        for path, patch_id, scheduled in paths:
            raw, meta, _, _ = read_capture(path)
            if meta.get("actor") != ACTORS["traffic"] or meta.get("status") != "SUCCEEDED" or not meta.get("run_id"):
                raise ValueError("Requires completed traffic captures with provider run IDs")
            if meta.get("input") != requests[patch_id]["actor_input"]:
                raise ValueError("Capture does not match its planned patch")
            # Re-run existing footprint/source checks without paid requests or retries.
            source_features, _ = capture_features(path)
            started = utc(meta["request_started_at"])
            batch_at = min(batch_at, started) if batch_at else started
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            run = meta["run_id"]
            if run in captures and captures[run]["sha256"] != digest:
                raise ValueError("Provider run ID reused with different raw data")
            if run in captures and any(captures[run]["metadata"].get(k) != meta.get(k) for k in (
                    "input", "request_started_at", "response_received_at", "available_at", "status", "actor")):
                raise ValueError("Provider run ID reused with different source clocks or identity")
            capture = {"path": path, "metadata": meta, "sha256": digest, "patch_id": patch_id,
                       "source_intervals": {f["properties"]["interval_id"]: f["properties"] for f in source_features}}
            captures[run] = capture
            validated.append((scheduled, patch_id, capture))
        if not reference:
            for patch_id in by_patch:
                rounds[batch_at].setdefault(patch_id, None)
        for scheduled, patch_id, capture in validated:
            at = scheduled if reference else batch_at
            previous = rounds[at].get(patch_id)
            if previous is not None and previous["metadata"]["run_id"] != capture["metadata"]["run_id"]:
                raise ValueError("Two provider runs compete for one patch/decision; resolve retries explicitly")
            rounds[at][patch_id] = capture
        folders = {c["path"].parent for _, _, c in validated}
        for folder in folders:
            for row in capture_manifest(folder)["expenses"]:
                if row["kind"] != "traffic":
                    continue
                if row["expense_id"] in expense_rows:
                    old = expense_rows[row["expense_id"]]
                    if any(old[k] != row[k] for k in ("incurred_at", "reserved_usd", "reported_usd", "run_id")):
                        raise ValueError("Conflicting duplicate provider expenses")
                expense_rows[row["expense_id"]] = row
        sources.append({"directory": str(directory), "plan_sha256": hashlib.sha256((directory / "plan.json").read_bytes()).hexdigest()})
    return rounds, captures, requests, list(expense_rows.values()), sources


def reviewed_rows(paths, network, catalog, captures):
    rows, seen = defaultdict(list), {}
    for path in map(Path, paths):
        data = json.loads(path.read_text())
        if (data.get("graph_version") != network.graph_version or data.get("observation_unit") != "road_section"
                or data.get("direction") != "unspecified"):
            raise ValueError("Review export must use this graph's unspecified-direction section schema")
        for row in data["observations"]:
            if row.get("graph_version") != network.graph_version or row.get("match_version") != data["match_version"]:
                raise ValueError("Review row version differs from its export")
            if "edge_id" in row or row.get("direction") != "unspecified" or not row.get("reviewer") or not row.get("match_evidence"):
                raise ValueError("Section observations need spatial review evidence and no directed label")
            capture = captures.get(row["run_id"])
            if not capture or row.get("source_payload_sha256") != capture["sha256"]:
                raise ValueError("Reviewed row lacks matching raw-capture provenance; match original --captures inputs")
            source = capture["source_intervals"].get(row.get("interval_id"))
            if source is None or source["raw_speed_level"] != row["raw_speed_level"]:
                raise ValueError("Reviewed category/interval does not match the original source")
            if any(row.get(k) != source.get(k) for k in CLOCK_FIELDS):
                raise ValueError("Reviewed source clocks differ from normalized capture provenance")
            section = catalog.get(row["section_id"])
            if section is None or section["section_key"] != row["section_key"]:
                raise ValueError("Unknown section identity")
            meta = capture["metadata"]
            for field in ("collected_at", "available_at"):
                expected = meta["response_received_at"] if field == "collected_at" else meta.get("available_at", meta["response_received_at"])
                if utc(row[field]) != utc(expected):
                    raise ValueError("Review and source capture clocks differ")
            total, start, end = (row[k] for k in ("section_geometry_length_m", "section_start_m", "section_end_m"))
            if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (total, start, end))
                    or not math.isclose(total, section["matching_length_m"], abs_tol=.0001, rel_tol=1e-8)
                    or not 0 <= start < end <= total + .000001):
                raise ValueError("Reviewed section bounds/geometry length are invalid")
            identity = (row["run_id"], row["segment_id"])
            if identity in seen:
                if seen[identity] != content_hash(row):
                    raise ValueError("Conflicting duplicate reviews; resolve them explicitly")
                continue
            seen[identity] = content_hash(row)
            rows[row["run_id"]].append({k: row.get(k) for k in ("section_id", "section_key", "raw_speed_level",
                "source_payload_sha256", "reviewer", "match_evidence", "collected_at")} | {
                **{k: row.get(k) for k in CLOCK_FIELDS}, "observation_unit": "road_section", "direction": "unspecified",
                "start_fraction": start / total, "end_fraction": min(1., end / total)})
    return rows


def build_dataset(network, region, collections, reviews, target_scope="region"):
    catalog = support_catalog(network, "road_section")
    rounds, captures, requests, expenses, sources = acquisitions(collections)
    if not rounds:
        raise ValueError("No reference decision slots")
    reviewed = reviewed_rows(reviews, network, catalog, captures)
    keys = sorted(catalog)
    tree = STRtree([catalog[key]["geometry"] for key in keys])
    actions = []
    fetched_cells = set()
    from .region import tile_xy
    for patch_id, patch in sorted(requests.items()):
        inp = patch["actor_input"]
        x, y = tile_xy(float(inp["lat"]), float(inp["lon"]), inp["zoom"])
        cells = {(inp["zoom"], x + dx, y + dy) for dx in range(-inp["radius"], inp["radius"] + 1)
                 for dy in range(-inp["radius"], inp["radius"] + 1)}
        if fetched_cells & cells or len(cells) != patch["tile_units"]:
            raise ValueError("Actions must be disjoint physical patches; deduplicate overlapping purchases before building events")
        fetched_cells.update(cells)
        geometry = box(*patch["bounds"])
        expected = sorted(keys[i] for i in tree.query(geometry, predicate="intersects"))
        actions.append({"query_id": patch_id, "kind": "tile_patch", "expected_section_ids": expected,
                        "cost_units": patch["tile_units"], "bounds": patch["bounds"], "actor_input": inp})
    lookup = {a["query_id"]: a for a in actions}
    responses, checkpoints = [], {}
    for at, patches in sorted(rounds.items()):
        for patch_id, capture in sorted(patches.items()):
            if capture is None:
                checkpoint = checkpoints.setdefault(at.isoformat(), {"at": at.isoformat(), "observations": [], "attempted_section_ids": []})
                checkpoint["attempted_section_ids"] = sorted(set(checkpoint["attempted_section_ids"]) |
                    set(lookup[patch_id]["expected_section_ids"]))
                continue
            meta = capture["metadata"]
            rows = reviewed.get(meta["run_id"], [])
            ready = meta.get("available_at", meta["response_received_at"])
            responses.append({"query_id": patch_id, "requested_at": at.isoformat(), "available_at": ready,
                "status": "SUCCEEDED", "reported_cost_units": None, "provider": "apify", "provider_run_id": meta["run_id"],
                "expense_id": "apify:" + meta["run_id"], "observations": rows})
            collected = meta["response_received_at"]
            checkpoint = checkpoints.setdefault(collected, {"at": collected, "observations": [], "attempted_section_ids": []})
            checkpoint["observations"].extend(rows)
            # Returned buffered fragments can lie beyond expected acquisition geometry.
            checkpoint["attempted_section_ids"] = sorted(set(checkpoint["attempted_section_ids"]) |
                set(lookup[patch_id]["expected_section_ids"]) | {r["section_id"] for r in rows})
    if not responses:
        raise ValueError("No successful saved captures for reference checkpoints")
    horizon = max(utc(r["available_at"]) for r in responses)
    checkpoints.setdefault(horizon.isoformat(), {"at": horizon.isoformat(), "observations": [], "attempted_section_ids": []})
    manifest = validate_manifest({"schema_version": 1, "currency": "USD", "data_mode": "recorded_expenses",
                                  "coverage_complete": False, "expenses": expenses})
    raw = {"schema_version": 2, "observation_unit": "road_section", "data_mode": "recorded_reviewed",
        "target_scope": target_scope,
        "graph_version": network.graph_version, "region_version": "region-" + content_hash(region),
        "query_version": "section-patches-" + content_hash(actions), "cost_unit": "fetched_tile_units",
        "decision_times": [at.isoformat() for at in sorted(rounds)], "actions": actions, "responses": responses,
        "reference_checkpoints": sorted(checkpoints.values(), key=lambda c: utc(c["at"])), "expense_manifest": manifest,
        "pools": {"optimized": [a["query_id"] for a in actions]},
        "reference_acquisition_expense": {"usd": None, "note": "Unreconciled provider event charges; reported usage is not an all-in invoice"},
        "provenance": sources, "limitations": ["Counterfactual requests at round start retain actual response availability, including original queue delay.",
            "Missing scheduled responses and unreviewed support remain unknown; no interpolation.",
            "Monitoring scores compare source categories, not independently measured physical traffic.",
            "Reference costs are separate from projected operating cost. Sparse slots do not establish 24/7 savings."]}
    dataset = validate_dataset(network, region, raw)
    days = len({at.astimezone(ZoneInfo('Asia/Beirut')).date() for at in rounds})
    report = {"graph_version": network.graph_version, "observation_unit": "road_section", "decision_slots": len(rounds),
        "target_scope": target_scope,
        "observed_local_days": days, "actions": len(actions), "successful_recorded_responses": len(responses),
        "missing_action_slots": len(rounds) * len(actions) - len(responses),
        "reviewed_fragments": sum(map(len, reviewed.values())), "target_sections": len(dataset["weights"]),
        "network_requests": 0, "trained_model": False,
        "note": "Training still requires repeated labels, chronological partitions, sufficient days and both classes."}
    return raw, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collections", type=Path, nargs="+", required=True, help="Saved regional batches or reference campaign directories")
    parser.add_argument("--reviews", type=Path, nargs="+", required=True, help="Reviewed section_observations.json exports")
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--region", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--target-scope", choices=("region", "planned_patches"), default="region",
                        help="Predeclared evaluation population; never select roads based on successful labels")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Choose a new output directory")
        raw, report = build_dataset(load_road_graph(args.graph), load_region(args.region), args.collections, args.reviews, args.target_scope)
        args.output.mkdir(parents=True)
        (args.output / "dataset.json").write_text(json.dumps(raw, separators=(",", ":")))
        (args.output / "report.json").write_text(json.dumps(report, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Section dataset failed: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
