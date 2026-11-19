"""Offline A→B selection by shared patch cost and partial expected road coverage."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path

from .acquisition_patches import build_patch_catalog, range_size, union_ranges
from .optimize_routes import load_pool
from .region import DEFAULT_REGION, load_region
from .road_graph import DEFAULT_GRAPH, load_road_graph


def merged_support(patch_ids, patches):
    result = defaultdict(list)
    for patch_id in sorted(patch_ids):
        for edge, ranges in patches[patch_id]["expected_support"].items():
            result[edge].extend(ranges)
    return {edge: union_ranges(ranges) for edge, ranges in result.items()}


def marginal_gain(support, covered, weights):
    return math.fsum(weights[edge] * max(0., range_size(covered.get(edge, []) + ranges)
                                        - range_size(covered.get(edge, [])))
                     for edge, ranges in support.items())


def choose_shared_patches(routes, patches, query_patches, weights, budget, costs=None):
    """Greedy bundle gain/marginal cost, with best-single-bundle guard. No optimality claim."""
    if type(budget) is not int or budget < 0:
        raise ValueError("Shared-patch allowance must be a nonnegative integer")
    ids = [row["query_id"] for row in routes]
    if len(ids) != len(set(ids)) or set(query_patches) != set(ids):
        raise ValueError("Query/patch catalog must specify unique candidate IDs")
    costs = costs if costs is not None else {key: row["tile_units"] for key, row in patches.items()}
    if set(costs) != set(patches) or any(type(c) is not int or c <= 0 for c in costs.values()):
        raise ValueError("Every patch requires a positive integer cost")
    if any(not p or not p <= set(patches) for p in query_patches.values()):
        raise ValueError("Candidate requires an empty or unknown patch bundle")
    if any(not math.isfinite(value) or value < 0 for value in weights.values()):
        raise ValueError("Target weights must be finite and nonnegative")
    for patch in patches.values():
        for edge, ranges in patch["expected_support"].items():
            if edge not in weights or any(not 0 <= a < b <= 1 for a, b in ranges):
                raise ValueError("Patch support requires known edges and valid partial fractions")
    selected, covered, purchased, remaining = [], {}, set(), budget
    while True:
        ranked, memo = [], {}
        for query_id in sorted(ids):
            extra = frozenset(query_patches[query_id] - purchased)
            if not extra:
                continue  # Already supplied; never divide by zero or count benefit twice.
            cost = sum(costs[key] for key in extra)
            if cost > remaining:
                continue
            if extra not in memo:
                support = merged_support(extra, patches)
                memo[extra] = marginal_gain(support, covered, weights)
            gain = memo[extra]
            if gain > 0:
                ranked.append(((-gain / cost, -gain, cost, query_id), query_id, extra, cost, gain))
        if not ranked:
            break
        _, query_id, extra, cost, gain = min(ranked)
        selected.append({"query_id": query_id, "marginal_cost_units": cost,
                         "marginal_expected_length_m": gain, "new_patch_ids": sorted(extra)})
        purchased.update(extra)
        remaining -= cost
        covered = merged_support(purchased, patches)
    value = marginal_gain(covered, {}, weights)
    singles = []
    for query_id in sorted(ids):
        bundle = query_patches[query_id]
        cost = sum(costs[key] for key in bundle)
        if cost <= budget:
            gain = marginal_gain(merged_support(bundle, patches), {}, weights)
            singles.append((-gain, cost, query_id))
    if singles:
        negative, cost, query_id = min(singles)
        if -negative > value:
            purchased = set(query_patches[query_id])
            selected = [{"query_id": query_id, "marginal_cost_units": cost,
                         "marginal_expected_length_m": -negative, "new_patch_ids": sorted(purchased)}]
            remaining, value = budget - cost, -negative
    return {"choices": selected, "patch_ids": sorted(purchased), "used_cost_units": budget - remaining,
            "expected_covered_length_m": value,
            "supported_query_ids": [key for key in sorted(ids) if query_patches[key] <= purchased]}


def optimize(network, region, pool, weights, budgets, output, zoom=16, radius=2, cost_file=None):
    directory = Path(output)
    if directory.exists():
        raise ValueError("Output directory exists; choose a new directory")
    if not budgets or any(type(value) is not int or value < 0 for value in budgets):
        raise ValueError("Provide nonnegative integer patch allowances")
    patches, query_patches = build_patch_catalog(network, pool["queries"], weights, zoom, radius)
    costs = {key: row["tile_units"] for key, row in patches.items()}
    cost_model = {"mode": "shared_patch_union", "unit": "fetched_tile_units", "zoom": zoom, "radius": radius,
                  "note": "Geometric fetched units, including empty/outside cells; not a USD estimate or bill."}
    if cost_file:
        supplied = json.loads(Path(cost_file).read_text())
        if (not isinstance(supplied.get("unit"), str) or not supplied["unit"].strip()
                or supplied["unit"] == "fetched_tile_units" or not supplied.get("provenance")):
            raise ValueError("Calibrated patch costs need a distinct unit label and provenance")
        costs = supplied["patch_costs"]
        cost_model.update(unit=supplied["unit"], provenance=supplied["provenance"],
                          note="Supplied additive patch estimates; shared patches charged once. Not a final bill.")
    lookup = {row["query_id"]: row for row in pool["queries"]}
    results, selections = {}, {}
    for budget in sorted(set(budgets)):
        result = choose_shared_patches(pool["queries"], patches, query_patches, weights, budget, costs)
        result["planned_tile_units"] = sum(patches[key]["tile_units"] for key in result["patch_ids"])
        result["whole_target_expected_length_fraction"] = result["expected_covered_length_m"] / math.fsum(weights.values())
        choices = {row["query_id"]: row for row in result["choices"]}
        order = [row["query_id"] for row in result["choices"]]
        order += [key for key in result["supported_query_ids"] if key not in choices]
        selections[str(budget)] = [{**deepcopy(lookup[key]), **choices.get(key, {
            "marginal_cost_units": 0, "marginal_expected_length_m": 0., "new_patch_ids": []}),
            "requested_patch_ids": sorted(query_patches[key])} for key in order]
        results[str(budget)] = result
    payload = {"graph_version": network.graph_version, "query_version": pool["query_version"],
               "cost_model": cost_model, "expected_coverage_only": True, "executed": False,
               "selections": selections, "patch_selection_results": results}
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "selected_routes.json").write_text(json.dumps(payload, indent=2))
    catalog = {"graph_version": network.graph_version, "query_version": pool["query_version"],
               "zoom": zoom, "radius": radius, "patches": patches,
               "query_patches": {key: sorted(value) for key, value in query_patches.items()}}
    (directory / "patch_catalog.json").write_text(json.dumps(catalog, separators=(",", ":")))
    (directory / "summary.json").write_text(json.dumps({"cost_model": cost_model, "results": results,
        "method": "greedy_shared_patch_bundle_gain_per_marginal_cost_with_best_single_guard",
        "expected_coverage_only": True, "network_requests": 0,
        "limitations": ["Heuristic within the candidate/grid pool, not globally optimal endpoints or billing.",
            "All intersecting target roads contribute only their within-patch fractions, including off-route roads.",
            "Geometry-length fractions approximate source metric length; opposing edges remain separate.",
            "Potential coverage is not returned traffic, verified direction, freshness or physical accuracy."]}, indent=2))
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--region", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--candidates", type=Path, default=Path("outputs/expanded_route_candidates/candidates.json"))
    parser.add_argument("--budgets", type=int, nargs="+", default=[0, 100, 250, 500])
    parser.add_argument("--zoom", type=int, default=16)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--patch-costs", type=Path, help="Optional calibrated integer patch costs, unit and provenance JSON")
    parser.add_argument("--output", type=Path, default=Path("outputs/shared_patch_optimization"))
    args = parser.parse_args()
    try:
        network, region = load_road_graph(args.graph), load_region(args.region)
        pool, weights = load_pool(args.candidates, network, region)
        payload = optimize(network, region, pool, weights, args.budgets, args.output, args.zoom, args.radius, args.patch_costs)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Shared-patch optimization failed: {error}\n")
    for budget, result in payload["patch_selection_results"].items():
        print(f"Allowance {budget} {payload['cost_model']['unit']}: {len(result['patch_ids'])} patches, "
              f"{result['planned_tile_units']} fetched tiles; "
              f"{result['whole_target_expected_length_fraction']:.1%} potential target length.")
    print(f"Saved {args.output / 'selected_routes.json'}. Offline only; no provider requests.")


if __name__ == "__main__":
    main()
