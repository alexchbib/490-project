"""Preview a regional traffic sweep; --execute starts a sequential, capped batch."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN
import json
import math
import os
from pathlib import Path
import tempfile

from .apify_fetch import ACTORS
from .apify_runtime import run_dataset, utc_now
from .map_feed import publish_latest
from .region import DEFAULT_REGION, candidate_tiles, load_region, tile_bounds, tile_xy


def build_plan(region, zoom=16, radius=2, max_tiles=1000, max_total_charge_usd="2.00"):
    """Partition into disjoint squares; prioritize landmarks, then spread partial coverage.

    Target coverage counts intersecting grid cells, not measured roads or returned data.
    Every fetched cell counts against the allowance, including boundary/empty cells.
    """
    if not isinstance(radius, int) or not 0 <= radius <= 5:
        raise ValueError("Radius must be an integer between 0 and 5")
    if not isinstance(zoom, int) or not 10 <= zoom <= 18:
        raise ValueError("Zoom must be an integer between 10 and 18")
    if not isinstance(max_tiles, int) or max_tiles < 1:
        raise ValueError("Tile allowance must be a positive integer")
    try:
        budget = Decimal(str(max_total_charge_usd))
    except InvalidOperation:
        raise ValueError("Batch charge cap must be a finite positive dollar amount") from None
    if not budget.is_finite() or budget <= 0:
        raise ValueError("Batch charge cap must be a finite positive dollar amount")
    side = 2 * radius + 1
    units = side ** 2
    if max_tiles < units:
        raise ValueError(f"One radius-{radius} request needs {units} tile units; increase --max-tiles or reduce --radius")
    tiles = candidate_tiles(region, zoom)
    blocks = {}
    for tile in tiles:
        key = (tile["tile_x"] // side, tile["tile_y"] // side)
        block = blocks.setdefault(key, {"target_tiles": [], "landmarks": []})
        block["target_tiles"].append(tile["tile_id"])
    for feature in region["features"]:
        if feature.get("properties", {}).get("role") != "landmark":
            continue
        lon, lat = feature["geometry"]["coordinates"]
        x, y = tile_xy(lat, lon, zoom)
        key = (x // side, y // side)
        if key in blocks:
            blocks[key]["landmarks"].append(feature["id"])
    selected = []
    remaining = dict(blocks)
    while remaining and len(selected) < max_tiles // units:
        # Landmarks first; after that choose geographically dispersed blocks for a
        # truncated pilot. This deterministic discovery heuristic is not a learned optimum.
        def priority(key):
            distance = min(((key[0] - old[0]) ** 2 + (key[1] - old[1]) ** 2
                            for old in selected), default=0)
            return (bool(remaining[key]["landmarks"]), distance,
                    len(remaining[key]["target_tiles"]), -key[0], -key[1])
        key = max(remaining, key=priority)
        selected.append(key)
        del remaining[key]
    per_run = (budget / len(selected)).quantize(Decimal("0.000001"), rounding=ROUND_DOWN)
    if per_run <= 0:
        raise ValueError("Batch cap is too small to allocate a positive cap to each request")
    requests = []
    for gx, gy in selected:
        x, y = gx * side + radius, gy * side + radius
        if min(x - radius, y - radius) < 0 or max(x + radius, y + radius) >= 2 ** zoom:
            raise ValueError("Patch crosses Web Mercator bounds; reduce radius")
        w, s, e, n = tile_bounds(x, y, zoom)
        left, _, _, north = tile_bounds(x - radius, y - radius, zoom)
        _, south, right, _ = tile_bounds(x + radius, y + radius, zoom)
        requests.append({"patch_id": f"{zoom}_{x}_{y}_r{radius}",
            "actor_input": {"lat": str((s + n) / 2), "lon": str((w + e) / 2),
                            "zoom": zoom, "radius": radius, "seconds": -1},
            "center_tile": [x, y], "bounds": [left, south, right, north],
            "tile_units": units, "target_tiles": blocks[(gx, gy)]["target_tiles"],
            "landmarks": blocks[(gx, gy)]["landmarks"], "max_charge_usd": float(per_run)})
    covered = sum(len(request["target_tiles"]) for request in requests)
    return {"actor": ACTORS["traffic"], "zoom": zoom, "radius": radius,
        "target_tile_count": len(tiles), "planned_target_tile_count": covered,
        "target_grid_coverage_fraction": covered / len(tiles),
        "full_extent_planned": covered == len(tiles), "request_count": len(requests),
        "planned_tile_units": len(requests) * units,
        "full_sweep_tile_units": len(blocks) * units, "max_tiles": max_tiles,
        "max_total_charge_usd": str(budget),
        "sum_requested_run_caps_usd": str(per_run * len(requests)),
        "per_run_cap_usd": str(per_run), "requests": requests,
        "limitations": ["Grid coverage is planned geography, not measured road or traffic coverage.",
            "Boundary patches include sea/empty/outside cells; all count as fetched tiles.",
            "Zoom 16 is a discovery starting point; verify road detail against zoom 17 captures.",
            "Requested run caps sum to at most the batch cap; provider enforcement and final billing must be verified.",
            "One sequential sweep is not a continuously fresh citywide monitor or a proven optimal schedule."]}


def save_json(path, value):
    """Replace journal atomically so interruption cannot expose half a JSON document."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".batch-", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            json.dump(value, file, indent=2)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def patch_geojson(plan):
    features = []
    for index, request in enumerate(plan["requests"], 1):
        w, s, e, n = request["bounds"]
        features.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [
            [[w, s], [e, s], [e, n], [w, n], [w, s]]]},
            "properties": {"order": index, "patch_id": request["patch_id"],
                "tile_units": request["tile_units"], "landmarks": request["landmarks"],
                "status": "planned, not collected"}})
    return {"type": "FeatureCollection", "features": features}


def inspect_footprint(output, request):
    """Validate request metadata; feature tile IDs may describe buffered road data.

    The Actor chunks large results into FeatureCollections with repeated run-wide
    metadata. Neither chunk counts nor feature tile IDs are billable fetch counts.
    """
    data = json.loads(Path(output).read_text())
    collections = data if isinstance(data, list) else [data]
    reported, feature_tiles, mismatches = [], set(), []
    geometry_bounds = []
    collection_count, complete_metadata = 0, True
    payload = request["actor_input"]
    for collection in collections:
        if not isinstance(collection, dict) or collection.get("type") != "FeatureCollection":
            continue
        collection_count += 1
        metadata = collection.get("metadata") or {}
        complete_metadata = complete_metadata and all(field in metadata for field in (
            "center_lat", "center_lon", "zoom", "tile_radius", "seconds_in_week"))
        count = metadata.get("tiles_fetched")
        if type(count) is int:
            reported.append(count)
        for field, expected in (("center_lat", float(payload["lat"])),
                                ("center_lon", float(payload["lon"])),
                                ("zoom", payload["zoom"]), ("tile_radius", payload["radius"]),
                                ("seconds_in_week", payload["seconds"])):
            if field in metadata:
                try:
                    matches = abs(float(metadata[field]) - expected) < 1e-7
                except (TypeError, ValueError):
                    matches = False
                if not matches:
                    mismatches.append(field)
        for feature in collection.get("features", []):
            properties = feature.get("properties") or {}
            x, y = properties.get("tile_x"), properties.get("tile_y")
            if isinstance(x, int) and isinstance(y, int):
                feature_tiles.add((x, y))
            geometry = feature.get("geometry") or {}
            lines = ([geometry.get("coordinates", [])] if geometry.get("type") == "LineString"
                     else geometry.get("coordinates", []) if geometry.get("type") == "MultiLineString" else [])
            points = [point for line in lines for point in line
                      if isinstance(point, list) and len(point) >= 2
                      and all(isinstance(v, (int, float)) and math.isfinite(v) for v in point[:2])]
            if points:
                geometry_bounds.append((min(p[0] for p in points), min(p[1] for p in points),
                                        max(p[0] for p in points), max(p[1] for p in points)))
    x, y = request["center_tile"]
    radius = request["actor_input"]["radius"]
    outside_count = sum(abs(tx - x) > radius or abs(ty - y) > radius for tx, ty in feature_tiles)
    # Repeated identical run-wide totals are one report, not additive chunks.
    fetched = reported[0] if reported and len(set(reported)) == 1 else None
    w, s, e, n = request["bounds"]
    intersecting = sum(left <= e and right >= w and bottom <= n and top >= s
                       for left, bottom, right, top in geometry_bounds)
    # A bounded compatibility envelope, not a provider footprint guarantee. A
    # coastal patch can return only nearby roads beyond its acquisition square.
    # Allow one patch-width of context on each side, never arbitrary distant data.
    width, height = e - w, n - s
    context_bounds = [w - width, s - height, e + width, n + height]
    nearby = any(left <= e + width and right >= w - width
                 and bottom <= n + height and top >= s - height
                 for left, bottom, right, top in geometry_bounds)
    return {"provider_reported_tiles_fetched": fetched,
            "tiles_with_returned_features": len(feature_tiles),
            "feature_tiles_outside_requested_square": outside_count,
            "features_outside_requested_tile_square": outside_count > 0,
            "metadata_chunk_count": len(reported),
            "inconsistent_reported_fetch_counts": len(set(reported)) > 1,
            "request_metadata_mismatches": sorted(set(mismatches)),
            "request_metadata_complete": bool(collection_count) and complete_metadata and len(reported) == collection_count,
            "geometry_disjoint_from_requested_patch": bool(geometry_bounds) and not intersecting,
            "raw_feature_bounds_intersecting_requested_patch": intersecting,
            "nearby_geometry_available": nearby,
            "context_only_geometry": bool(geometry_bounds) and not intersecting and nearby,
            "context_envelope_bounds": context_bounds,
            "incomplete_reported_fetch": fetched is not None and fetched < request["tile_units"],
            "note": "Feature footprints can extend beyond requested fetch tiles; extra returned geometry is diagnostic, not proof of extra requests."}


def check_capture(metadata, footprint, request):
    usage = metadata.get("reported_usage_usd")
    if usage is not None:
        try:
            usage = Decimal(str(usage))
            valid = usage.is_finite() and 0 <= usage <= Decimal(str(request["max_charge_usd"]))
        except InvalidOperation:
            valid = False
        if not valid:
            raise RuntimeError("Reported usage exceeded its requested cap or was invalid; inspect provider billing before further runs")
    reasons = []
    if footprint.get("incomplete_reported_fetch"):
        reasons.append(f"provider reported {footprint.get('provider_reported_tiles_fetched')} of {request['tile_units']} requested tiles")
    if footprint.get("inconsistent_reported_fetch_counts"):
        reasons.append("output chunks report conflicting fetch counts")
    if footprint.get("request_metadata_mismatches"):
        reasons.append("request metadata differs: " + ", ".join(footprint["request_metadata_mismatches"]))
    if footprint.get("geometry_disjoint_from_requested_patch"):
        context_allowed = (footprint.get("context_only_geometry") and footprint.get("request_metadata_complete")
                           and footprint.get("provider_reported_tiles_fetched") == request["tile_units"])
        if not context_allowed:
            reasons.append("returned roads do not intersect the requested patch; " + (
                "roads are also outside its nearby context envelope" if not footprint.get("nearby_geometry_available")
                else "complete matching request metadata is required for nearby-only output"))
    if reasons:
        raise RuntimeError("Capture does not match requested patch: " + "; ".join(reasons)
                           + ". Inspect saved data before further runs")


def load_resume(directory):
    """Read-only audit. Resume only a known-successful prefix, never an uncertain run."""
    directory = Path(directory)
    plan = json.loads((directory / "plan.json").read_text())
    journal = json.loads((directory / "execution.json").read_text())
    attempts = journal.get("attempts", [])
    requests = plan["requests"]
    caps = [Decimal(str(request["max_charge_usd"])) for request in requests]
    if (any(not cap.is_finite() or cap <= 0 for cap in caps)
            or sum(caps) != Decimal(plan["sum_requested_run_caps_usd"])
            or sum(caps) > Decimal(plan["max_total_charge_usd"])
            or sum(caps) != Decimal(journal["reserved_cap_usd"])
            or sum(request["tile_units"] for request in requests) != journal["reserved_tile_units"]):
        raise ValueError("Saved plan and budget reservations disagree; resume refused")
    if (journal.get("status") not in {"STOPPED", "COMPLETED"}
            or journal.get("completed_requests") != len(attempts) or not attempts
            or len(attempts) > len(requests)):
        raise ValueError("Batch has an uncertain/incomplete execution state; inspect Console and capture metadata before recovery")
    folders, audits = set(), []
    for index, attempt in enumerate(attempts):
        request = requests[index]
        if (attempt.get("status") != "SUCCEEDED" or attempt.get("index") != index + 1
                or attempt.get("patch_id") != request["patch_id"]
                or Decimal(str(attempt["max_charge_usd"])) != caps[index]):
            raise ValueError("Resume requires a matching successful prefix; uncertain attempts are never retried")
        output = Path(attempt["output"])
        metadata = json.loads(output.with_suffix(".metadata.json").read_text())
        if (metadata.get("status") != "SUCCEEDED" or metadata.get("client_error_type")
                or metadata.get("input") != request["actor_input"]
                or metadata.get("actor") != plan["actor"]
                or Decimal(str(metadata.get("max_charge_usd", "NaN"))) != caps[index]
                or not attempt.get("run_id") or metadata.get("run_id") != attempt["run_id"]):
            raise ValueError("Saved capture is not a verified successful result for this request; resume refused")
        footprint = inspect_footprint(output, request)
        check_capture(metadata, footprint, request)
        folders.add(output.resolve().parent)
        audits.append({"index": index + 1, "footprint": footprint})
    if len(folders) != 1:
        raise ValueError("Capture folders disagree; resume refused")
    return plan, journal, folders.pop(), audits


def execute_plan(plan, batch_directory, captures, token, run_timeout=240, resume=False):
    directory = Path(batch_directory)
    lock = directory / ".execution.lock"
    try:
        lock.mkdir()
    except FileExistsError:
        raise ValueError("Batch execution lock exists; another process may be collecting. Inspect it before recovery") from None
    try:
        return _execute_plan(plan, directory, captures, token, run_timeout, resume)
    finally:
        lock.rmdir()


def _execute_plan(plan, batch_directory, captures, token, run_timeout, resume):
    """Execute once; reserve all caps upfront and stop on any uncertain collection.

    A failed/unknown request keeps its reservation. No resumption or paid retry is
    automatic. Concurrent execution of the same batch directory is refused.
    """
    batch_directory, captures = Path(batch_directory), Path(captures)
    journal_path = batch_directory / "execution.json"
    journal = {"status": "RESERVED", "started_at": utc_now(),
        "reserved_cap_usd": plan["sum_requested_run_caps_usd"],
        "reserved_tile_units": plan["planned_tile_units"],
        "completed_requests": 0, "attempts": [], "billing_note": "Reservations are not finalized charges."}
    if resume:
        saved_plan, journal, saved_captures, audits = load_resume(batch_directory)
        if saved_plan != plan or saved_captures != captures.resolve():
            raise ValueError("Resume must retain the original plan and capture folder")
        journal.setdefault("resume_events", []).append({"at": utc_now(), "audited_captures": audits,
            "previous_stop_reason": journal.get("stop_reason"), "skipped_requests": len(journal["attempts"])})
        save_json(journal_path, journal)
    else:
        # Exclusive creation before any provider call prevents accidental reruns.
        with journal_path.open("x") as file:
            json.dump(journal, file, indent=2)
    start = journal["completed_requests"]
    try:
        for index, request in enumerate(plan["requests"][start:], start + 1):
            output = captures / f"traffic_{batch_directory.name}_{request['patch_id']}.json"
            attempt = {"index": index, "patch_id": request["patch_id"], "output": str(output.resolve()),
                "max_charge_usd": request["max_charge_usd"], "status": "STARTING"}
            journal["attempts"].append(attempt)
            journal["status"] = "RUNNING"
            save_json(journal_path, journal)
            print(f"[{index}/{len(plan['requests'])}] Fetching {request['patch_id']} ({request['tile_units']} tiles)", flush=True)
            metadata = run_dataset(plan["actor"], request["actor_input"], output, token,
                                   request["max_charge_usd"], run_timeout)
            attempt.update(status="SUCCEEDED", run_id=metadata.get("run_id"),
                           reported_usage_usd=metadata.get("reported_usage_usd"))
            attempt["footprint"] = inspect_footprint(output, request)
            journal["completed_requests"] += 1
            save_json(journal_path, journal)
            check_capture(metadata, attempt["footprint"], request)
            try:
                feed = publish_latest(captures)
                print(f"  Local map updated: {len(feed['features'])} collected intervals.", flush=True)
            except (ValueError, OSError) as error:
                attempt["map_publication_error"] = str(error)
                save_json(journal_path, journal)
                print("  Capture saved; map publication failed. Rebuild locally with python3 -m traffic_sensing.map_feed.", flush=True)
            if attempt["footprint"].get("context_only_geometry"):
                print("  Nearby roads only; no road geometry intersects this requested patch. Recorded without claiming in-patch coverage.", flush=True)
            elif attempt["footprint"].get("features_outside_requested_tile_square"):
                print("  Returned roads extend beyond the requested square; recorded as a footprint diagnostic.", flush=True)
        journal["status"] = "COMPLETED"
        journal["finished_at"] = utc_now()
        save_json(journal_path, journal)
    except (Exception, KeyboardInterrupt) as error:
        journal["status"] = "STOPPED"
        journal["stopped_at"] = utc_now()
        journal["stop_reason"] = str(error) or type(error).__name__
        if journal["attempts"] and journal["attempts"][-1]["status"] == "STARTING":
            journal["attempts"][-1]["status"] = "ERROR_OR_UNCERTAIN"
        save_json(journal_path, journal)
        raise
    return journal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--zoom", type=int, choices=range(10, 19), default=16)
    parser.add_argument("--radius", type=int, choices=range(6), default=2)
    parser.add_argument("--max-tiles", type=int, default=1000)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--max-total-charge-usd",
                        help="Shared batch cap in USD, divided between planned runs; not an estimated bill")
    mode.add_argument("--resume", type=Path, help="Audit an existing batch and continue its unattempted requests with --execute")
    parser.add_argument("--run-timeout", type=int, default=240)
    parser.add_argument("--output", type=Path, help="New directory for this plan and its execution journal")
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.run_timeout < 1:
        parser.error("Timeout must be positive")
    if args.resume:
        if args.output or args.captures:
            parser.error("Resume retains the original batch and capture directories")
        try:
            plan, journal, captures, audits = load_resume(args.resume)
        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
            parser.error(str(error))
        skipped = len(journal["attempts"])
        remaining = plan["requests"][skipped:]
        print(f"Audited {skipped} successful saved captures; they will not be fetched again.")
        print(f"Remaining: {len(remaining)} requests, {sum(r['tile_units'] for r in remaining)} tile units; "
              f"requested caps total ${sum(Decimal(str(r['max_charge_usd'])) for r in remaining)}.")
        print(f"Original batch cap remains ${plan['max_total_charge_usd']}; existing reservations are retained.")
        context_only = [audit['index'] for audit in audits if audit['footprint'].get('context_only_geometry')]
        if context_only:
            print(f"Nearby-only saved output at requests {context_only}; no in-patch road coverage claimed for those captures.")
        if not remaining:
            print("No unattempted requests remain.")
            return
        if not args.execute:
            print("Dry resume audit only; no files changed or provider requests. Add --execute to continue.")
            return
        token = os.environ.get("APIFY_TOKEN")
        if not token:
            parser.error("Set APIFY_TOKEN privately in the environment")
        try:
            execute_plan(plan, args.resume, captures, token, args.run_timeout, resume=True)
        except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as error:
            parser.exit(1, f"Batch stopped: {error}. Inspect {args.resume / 'execution.json'}. No automatic retry.\n")
        print("Batch completed; local map feed updated after each successful capture.")
        return
    try:
        plan = build_plan(load_region(args.region), args.zoom, args.radius,
                          args.max_tiles, args.max_total_charge_usd)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = args.output or Path("outputs/regional_batches") / stamp
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("Batch directory exists; inspect its journal before creating another batch")
    (directory / "plan.json").write_text(json.dumps(plan, indent=2))
    (directory / "planned_patches.geojson").write_text(json.dumps(patch_geojson(plan), indent=2))
    print(f"Plan: {directory.resolve() / 'plan.json'}")
    print(f"{plan['request_count']} requests; {plan['planned_tile_units']} fetched tile units "
          f"(including boundary cells); zoom {args.zoom}.")
    print(f"Planned target grid: {plan['planned_target_tile_count']}/{plan['target_tile_count']} "
          f"({plan['target_grid_coverage_fraction']:.1%}); full sweep needs {plan['full_sweep_tile_units']} tile units.")
    print(f"Sum of requested run caps: ${plan['sum_requested_run_caps_usd']} <= batch cap ${plan['max_total_charge_usd']}; "
          f"${plan['per_run_cap_usd']} per run. This is not an estimated bill.")
    if not plan["full_extent_planned"]:
        print("PARTIAL SWEEP: the tile limit leaves parts of the region uncollected.")
    if not args.execute:
        print("Dry run only; no provider request or charge. Add --execute to collect with APIFY_TOKEN set privately.")
        return
    token = os.environ.get("APIFY_TOKEN")
    if not token:
        parser.error("Set APIFY_TOKEN privately in the environment")
    try:
        journal = execute_plan(plan, directory, args.captures or Path("outputs/captures"), token, args.run_timeout)
    except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as error:
        parser.exit(1, f"Batch stopped: {error}. Inspect {directory / 'execution.json'} and capture metadata. "
                       "No automatic retry; a run may still be active.\n")
    print(f"Completed {journal['completed_requests']} requests. Open map auto-loads each published capture.")


if __name__ == "__main__":
    main()
