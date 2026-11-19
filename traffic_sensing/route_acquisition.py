"""Plan tile-backed A→B corridors, or normalize their captures. Paid runs need --execute."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN
import hashlib
import json
from numbers import Integral
import os
from pathlib import Path

from shapely.geometry import box, shape

from .acquisition_patches import line_tiles
from .apify_fetch import ACTORS
from .collect_region import (check_capture, execute_plan, inspect_footprint, load_resume,
                             patch_geojson, save_json)
from .collected import normalize_traffic, timestamp
from .observation_time import CLOCK_FIELDS
from .optimize_routes import load_pool
from .region import DEFAULT_REGION, load_region, tile_bounds
from .road_graph import DEFAULT_GRAPH, load_road_graph

BACKEND = "apify_tile_corridor"
SCHEMA_VERSION = 1


def fingerprint(plan):
    content = {key: value for key, value in plan.items() if key != "plan_version"}
    encoded = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return "route-acquisition-" + hashlib.sha256(encoded).hexdigest()


def selected_queries(pool, selection, allowance):
    if (selection.get("graph_version") != pool["graph_version"]
            or selection.get("query_version") != pool["query_version"]):
        raise ValueError("Selection graph/query versions differ from the candidate pool")
    rows = selection["selections"].get(str(allowance))
    if rows is None:
        raise ValueError(f"Selection has no saved allowance {allowance}")
    known, chosen, seen = {row["query_id"]: row for row in pool["queries"]}, [], set()
    for row in rows:
        query_id = row["query_id"]
        if query_id not in known or query_id in seen:
            raise ValueError("Selection contains unknown or duplicate query IDs")
        original = known[query_id]
        for field in ("origin_node", "destination_node", "expected_edge_ids", "target_edge_ids"):
            if row.get(field) != original[field]:
                raise ValueError("Selected query path/endpoints differ from the saved candidate")
        chosen.append(deepcopy(original))
        seen.add(query_id)
    return chosen


def build_corridor_plan(network, pool, selection, allowance=20, zoom=16, radius=2,
                        max_tiles=1000, max_total_charge_usd="2"):
    """Translate already selected routes into disjoint, shared tile patches.

    This is an acquisition adapter, not a reoptimization using tile costs. Reject
    an over-limit selection as a whole; never silently drop pieces of a route.
    """
    for value, name, lower, upper in ((zoom, "Zoom", 10, 18), (radius, "Radius", 0, 5),
                                      (max_tiles, "Tile allowance", 0, 100000),
                                      (allowance, "Selection allowance", 0, 1000000000)):
        if isinstance(value, bool) or not isinstance(value, Integral) or not lower <= value <= upper:
            raise ValueError(f"{name} must be an integer between {lower} and {upper}")
    try:
        cap = Decimal(str(max_total_charge_usd))
    except InvalidOperation:
        raise ValueError("Batch charge cap must be finite and positive") from None
    if not cap.is_finite() or cap <= 0:
        raise ValueError("Batch charge cap must be finite and positive")
    if pool["graph_version"] != network.graph_version:
        raise ValueError("Graph version differs from the candidate pool")
    shared = selection.get("cost_model", {}).get("mode") == "shared_patch_union"
    if shared and any(selection["cost_model"].get(key) != value for key, value in (("zoom", zoom), ("radius", radius))):
        raise ValueError("Shared-patch selection grid differs from requested zoom/radius; reoptimize")
    queries = selected_queries(pool, selection, allowance)
    side, units = 2 * radius + 1, (2 * radius + 1) ** 2
    edge_tiles, blocks, all_tiles, query_blocks = {}, {}, set(), {}
    for query in queries:
        tiles = set()
        for edge_id in query["expected_edge_ids"]:
            if edge_id not in edge_tiles:
                road = network.graph.edges[network.edge_index[edge_id]]
                edge_tiles[edge_id] = line_tiles(road["geometry"], zoom)
            tiles.update(edge_tiles[edge_id])
        all_tiles.update(tiles)
        keys = {(x // side, y // side) for x, y in tiles}
        query_blocks[query["query_id"]] = keys
        for key in keys:
            block = blocks.setdefault(key, {"query_ids": set(), "tiles": set()})
            block["query_ids"].add(query["query_id"])
        for x, y in tiles:
            blocks[(x // side, y // side)]["tiles"].add((x, y))
    needed = len(blocks) * units
    if needed > max_tiles:
        raise ValueError(f"Complete selected corridors need {needed} fetched tile units, exceeding {max_tiles}; "
                         "reduce the selected allowance, change zoom/radius, or raise the tile limit")
    try:
        per_run = ((cap / len(blocks)).quantize(Decimal("0.000001"), rounding=ROUND_DOWN)
                   if blocks else Decimal(0))
    except InvalidOperation:
        raise ValueError("Batch cap cannot be allocated at six-decimal dollar precision") from None
    if blocks and per_run <= 0:
        raise ValueError("Batch cap is too small to allocate a positive cap to every request")
    requests = []
    for gx, gy in sorted(blocks):
        x, y = gx * side + radius, gy * side + radius
        if x + radius >= 2 ** zoom or y + radius >= 2 ** zoom:
            raise ValueError("A requested patch crosses Web Mercator bounds")
        w, s, e, n = tile_bounds(x, y, zoom)
        left, _, _, north = tile_bounds(x - radius, y - radius, zoom)
        _, south, right, _ = tile_bounds(x + radius, y + radius, zoom)
        block = blocks[(gx, gy)]
        requests.append({"patch_id": f"{zoom}_{x}_{y}_r{radius}",
            "actor_input": {"lat": str((s + n) / 2), "lon": str((w + e) / 2),
                            "zoom": zoom, "radius": radius, "seconds": -1},
            "center_tile": [x, y], "bounds": [left, south, right, north], "tile_units": units,
            "target_tiles": [f"{zoom}/{tx}/{ty}" for tx, ty in sorted(block["tiles"])],
            "query_ids": sorted(block["query_ids"]), "landmarks": [], "max_charge_usd": float(per_run)})
    for query in queries:
        query["requested_patch_ids"] = [request["patch_id"] for request in requests
                                         if query["query_id"] in request["query_ids"]]
        for role in ("origin", "destination"):
            node = network.graph.nodes[query[f"{role}_node"]]
            query[f"intended_{role}"] = {"node_id": query[f"{role}_node"],
                                         "latitude": node["lat"], "longitude": node["lon"]}
    purchase_ids = ({row["query_id"] for row in selection["patch_selection_results"][str(allowance)]["choices"]}
                    if shared else set(query_blocks))
    standalone = sum(len(keys) * units for key, keys in query_blocks.items() if key in purchase_ids)
    if shared:
        saved = selection["patch_selection_results"][str(allowance)]
        if (saved["patch_ids"] != sorted(row["patch_id"] for row in requests)
                or saved["planned_tile_units"] != needed
                or selection["cost_model"]["unit"] == "fetched_tile_units" and needed > allowance):
            raise ValueError("Shared-patch selection and acquisition footprint/cost disagree")
    plan = {"acquisition_schema_version": SCHEMA_VERSION, "backend": BACKEND,
        "actor": ACTORS["traffic"], "graph_version": pool["graph_version"],
        "region_version": pool["region_version"], "query_version": pool["query_version"],
        "selection_allowance": allowance, "selection_cost_model": deepcopy(selection["cost_model"]),
        "zoom": zoom, "radius": radius, "queries": queries, "selected_query_count": len(queries),
        "purchase_bundle_count": len(purchase_ids), "already_supplied_query_count": len(queries) - len(purchase_ids),
        "requests": requests, "request_count": len(requests), "planned_tile_units": needed,
        "corridor_unique_tile_count": len(all_tiles), "noncorridor_fetched_tile_units": needed - len(all_tiles),
        "sum_standalone_corridor_tile_units": standalone, "shared_tile_units_saved": standalone - needed,
        "max_tiles": max_tiles, "max_total_charge_usd": str(cap), "per_run_cap_usd": str(per_run),
        "sum_requested_run_caps_usd": str(per_run * len(requests)),
        "expected_coverage_only": True, "executed": False,
        "limitations": ["Tile-backed corridors, not literal A-to-B provider requests or confirmed route observations.",
            ("Selection allowance uses the declared patch cost unit; the USD reservation remains independent."
             if shared else "The prior selector's abstract request allowance is distinct from fetched tile units and dollar caps."),
            ("Endpoints were selected using shared patch marginal costs on this exact grid."
             if shared else "Legacy additive route selection: adapter deduplication does not reoptimize endpoints."),
            "Full paths, including roads outside the monitoring polygon, contribute to acquisition cost.",
            "Requested caps are reservations, not estimated or finalized bills; empty cells and run overhead still matter.",
            "Returned roads can extend beyond corridors. Only actual validated intervals enter normalization.",
            "Graph matching, traffic direction, provider observation time and ML-use feasibility remain unverified."]}
    plan["plan_version"] = fingerprint(plan)
    return plan


def load_plan(directory):
    plan = json.loads((Path(directory) / "plan.json").read_text())
    if (plan.get("backend") != BACKEND or plan.get("acquisition_schema_version") != SCHEMA_VERSION
            or plan.get("plan_version") != fingerprint(plan)):
        raise ValueError("Saved corridor plan content/version mismatch")
    return plan


def normalize_batch(directory):
    """Offline import of this plan's execution journal and actual saved responses.

    A failed, uncertain or rejected response never creates a free-flow observation.
    No expected edge is marked observed: B07 must map actual geometry first.
    """
    directory = Path(directory)
    plan = load_plan(directory)
    journal_path = directory / "execution.json"
    journal = json.loads(journal_path.read_text()) if journal_path.exists() else {"attempts": [], "status": "NOT_EXECUTED"}
    attempts = journal["attempts"]
    if journal_path.exists() and (Decimal(str(journal["reserved_cap_usd"])) != Decimal(plan["sum_requested_run_caps_usd"])
                                  or journal["reserved_tile_units"] != plan["planned_tile_units"]):
        raise ValueError("Journal and corridor plan reservations disagree")
    if len(attempts) > len(plan["requests"]):
        raise ValueError("Journal contains more attempts than the plan")
    records, features = [], []
    for index, request in enumerate(plan["requests"]):
        attempt = attempts[index] if index < len(attempts) else None
        if attempt is not None and (attempt.get("index") != index + 1 or attempt.get("patch_id") != request["patch_id"]):
            raise ValueError("Journal attempt does not match its planned patch")
        record = {"attempt_id": f"{plan['plan_version']}:{request['patch_id']}",
            "patch_id": request["patch_id"], "query_ids": request["query_ids"],
            "status": "NOT_ATTEMPTED" if attempt is None else "ERROR_OR_UNCERTAIN",
            "run_id": None, "collection_started_at": None, "request_started_at": None,
            "response_received_at": None, "available_at": None, "source_observed_at": None,
            "source_observation_time_verified": False, "actual_graph_edge_ids": None,
            "graph_matching_status": "not_performed", "returned_interval_count": 0,
            "requested_input": request["actor_input"], "requested_cap_usd": str(request["max_charge_usd"]),
            "reserved_tile_units": request["tile_units"], "reported_usage_usd": None,
            "charged_event_counts": None, "capture_sha256": None}
        records.append(record)
        if attempt is None:
            continue
        output = Path(attempt["output"])
        metadata_path = output.with_suffix(".metadata.json")
        if not metadata_path.exists():
            record["error"] = "Capture metadata unavailable; request may still be active"
            continue
        try:
            metadata = json.loads(metadata_path.read_text())
            if (metadata.get("actor") != plan["actor"] or metadata.get("input") != request["actor_input"]
                    or Decimal(str(metadata.get("max_charge_usd", "NaN"))) != Decimal(str(request["max_charge_usd"]))):
                raise ValueError("Capture actor, input or cap differs from the planned request")
            if attempt.get("run_id") and metadata.get("run_id") != attempt["run_id"]:
                raise ValueError("Capture run ID differs from the journal")
            record.update(run_id=metadata.get("run_id"),
                          charged_event_counts=metadata.get("charged_event_counts"))
            usage = metadata.get("reported_usage_usd")
            if usage is not None:
                amount = Decimal(str(usage))
                if not amount.is_finite() or amount < 0:
                    raise ValueError("Reported usage must be finite and nonnegative")
                record["reported_usage_usd"] = str(amount)
            started = timestamp(metadata["request_started_at"])
            record["collection_started_at"] = started.isoformat()
            record["request_started_at"] = started.isoformat()
            if metadata.get("response_received_at"):
                available = timestamp(metadata["response_received_at"])
                if available < started:
                    raise ValueError("Capture availability precedes collection")
                record["response_received_at"] = available.isoformat()
                ready = timestamp(metadata.get("available_at", metadata["response_received_at"]))
                if ready < available:
                    raise ValueError("Capture availability precedes receipt")
                record["available_at"] = ready.isoformat()
            record["provider_status"] = metadata.get("status")
            if (attempt.get("status") != "SUCCEEDED" or metadata.get("status") != "SUCCEEDED"
                    or metadata.get("client_error_type") or not record["available_at"]):
                record["error"] = "Failed/incomplete attempt; no intervals accepted and reservation retained"
                continue
            if not record["run_id"]:
                raise ValueError("Successful capture requires a saved run ID")
            raw_bytes = output.read_bytes()
            record["capture_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
            footprint = inspect_footprint(output, request)
            check_capture(metadata, footprint, request)
            intervals, report = normalize_traffic(json.loads(raw_bytes), metadata)
            context = box(*footprint["context_envelope_bounds"])
            accepted = [row for row in intervals if shape(json.loads(row["geometry"])).intersects(context)]
            report["outside_context_intervals"] = len(intervals) - len(accepted)
            record.update(status="SUCCEEDED" if accepted else "SUCCEEDED_EMPTY", footprint=footprint,
                          normalization=report, returned_interval_count=len(accepted))
            for row in accepted:
                features.append({"type": "Feature", "geometry": json.loads(row["geometry"]), "properties": {
                    "attempt_id": record["attempt_id"], "run_id": record["run_id"],
                    "interval_id": row["interval_id"], "query_ids": request["query_ids"],
                    "source": row["source"], "raw_speed_level": row["speed_level"],
                    "collection_started_at": row["request_started_at"], "collected_at": row["capture_at"],
                    **{key: row.get(key) for key in CLOCK_FIELDS}, "direction": "unverified",
                    "graph_version": plan["graph_version"], "edge_id": None, "matching_status": "unmatched"}})
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, InvalidOperation) as error:
            record.update(status="REJECTED_CAPTURE", error=str(error))
    usage = [Decimal(row["reported_usage_usd"]) for row in records if row["reported_usage_usd"] is not None]
    report = {"acquisition_schema_version": SCHEMA_VERSION, "backend": BACKEND,
        "plan_version": plan["plan_version"], "graph_version": plan["graph_version"],
        "region_version": plan["region_version"], "query_version": plan["query_version"],
        "queries": plan["queries"], "execution_status": journal["status"], "attempts": records,
        "returned_interval_count": len(features), "confirmed_graph_edge_count": 0,
        "reserved_cap_usd": plan["sum_requested_run_caps_usd"],
        "reserved_tile_units": plan["planned_tile_units"], "known_reported_usage_usd": str(sum(usage, Decimal(0))),
        "attempted_requests": len(attempts),
        "attempted_requests_without_usage": sum(row["reported_usage_usd"] is None for row in records[:len(attempts)]),
        "billing_note": "Known usage is a potentially incomplete preliminary subtotal, not a final bill or released reservation.",
        "note": "Associated queries explain acquisition intent. No returned interval has been matched to a directed graph edge."}
    output = directory / "normalized"
    output.mkdir(exist_ok=True)
    save_json(output / "acquisitions.json", report)
    save_json(output / "intervals.geojson", {"type": "FeatureCollection", "metadata": {
        "plan_version": plan["plan_version"], "graph_version": plan["graph_version"],
        "matching_status": "unmatched", "traffic_direction": "unverified"}, "features": features})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selection", type=Path, help="Optimizer selected_routes.json to translate into a new corridor batch")
    mode.add_argument("--resume", type=Path, help="Audit an existing corridor batch; --execute continues only unattempted requests")
    mode.add_argument("--normalize-batch", type=Path, help="Read saved responses locally, without collection")
    parser.add_argument("--candidates", type=Path, default=Path("outputs/expanded_route_candidates/candidates.json"))
    parser.add_argument("--allowance", type=int, default=20)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--region", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--zoom", type=int, default=16)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--max-tiles", type=int, default=1000)
    parser.add_argument("--max-total-charge-usd", help="Required for a new plan; shared requested cap, not an estimated bill")
    parser.add_argument("--run-timeout", type=int, default=240)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--execute", action="store_true", help="Start potentially billable tile requests")
    args = parser.parse_args()
    if args.run_timeout < 1:
        parser.error("Timeout must be positive")
    if args.normalize_batch:
        if args.execute or args.output or args.captures or args.max_total_charge_usd:
            parser.error("Normalization reads its saved plan only and cannot execute collection")
        try:
            report = normalize_batch(args.normalize_batch)
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.exit(1, f"Capture normalization failed: {error}\n")
        print(f"Normalized {report['returned_interval_count']} actual intervals; 0 confirmed graph edges. No provider requests.")
        return
    try:
        if args.resume:
            if args.output or args.captures or args.max_total_charge_usd:
                parser.error("Resume retains original plan, captures and caps")
            directory = args.resume
            plan = load_plan(directory)
            saved, journal, captures, _ = load_resume(directory)
            if saved != plan:
                raise ValueError("Resume plan mismatch")
            print(f"Audited {len(journal['attempts'])} successful captures; original reservations retained.")
            if len(journal["attempts"]) == len(plan["requests"]):
                normalize_batch(directory)
                print("Batch already complete; normalized locally without new collection.")
                return
        else:
            if not args.max_total_charge_usd:
                parser.error("A new corridor plan requires --max-total-charge-usd")
            network, region = load_road_graph(args.graph), load_region(args.region)
            pool, _ = load_pool(args.candidates, network, region)
            plan = build_corridor_plan(network, pool, json.loads(args.selection.read_text()), args.allowance,
                                       args.zoom, args.radius, args.max_tiles, args.max_total_charge_usd)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            directory = args.output or Path("outputs/route_batches") / stamp
            directory.mkdir(parents=True, exist_ok=False)
            save_json(directory / "plan.json", plan)
            patches = patch_geojson(plan)
            for feature, request in zip(patches["features"], plan["requests"]):
                feature["properties"].update(query_ids=request["query_ids"], backend=BACKEND)
            save_json(directory / "planned_patches.geojson", patches)
            captures = args.captures or Path("outputs/captures")
        print(f"Plan: {directory.resolve() / 'plan.json'}")
        print(f"{plan['selected_query_count']} A→B corridors → {plan['request_count']} shared tile requests; "
              f"{plan['planned_tile_units']} fetched tile units, {plan['shared_tile_units_saved']} saved by overlap deduplication.")
        if plan.get("already_supplied_query_count"):
            print(f"{plan['purchase_bundle_count']} purchase bundles; {plan['already_supplied_query_count']} additional "
                  "candidate routes reuse those patches without new requests. Deduplication savings exclude these aliases.")
        print(f"Requested caps total ${plan['sum_requested_run_caps_usd']} <= ${plan['max_total_charge_usd']}. This is not an estimated bill.")
        if not args.execute:
            print("Dry run only; no provider requests. These are tile-backed corridors, not literal A→B requests.")
            return
        if not plan["requests"]:
            print("Empty selection; nothing to collect.")
            return
        token = os.environ.get("APIFY_TOKEN")
        if not token:
            parser.error("Set APIFY_TOKEN privately before --execute")
        try:
            execute_plan(plan, directory, captures, token, args.run_timeout, resume=bool(args.resume))
        finally:
            # A local normalization failure must never restart a billable request.
            try:
                normalize_batch(directory)
            except (OSError, ValueError, KeyError, TypeError) as error:
                print(f"Local normalization failed: {error}. Retry --normalize-batch without scraping.")
        print("Batch completed. Actual intervals saved separately; graph matching remains pending.")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, KeyboardInterrupt) as error:
        parser.exit(1, f"Corridor batch stopped: {error}. No automatic retry; inspect the saved plan/journal.\n")


if __name__ == "__main__":
    main()
