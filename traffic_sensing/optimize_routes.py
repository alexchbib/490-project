"""Select A→B query subsets and benchmark static coverage. Offline, no ML or billing."""
import argparse
import csv
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
import random
from statistics import fmean

from shapely.geometry import mapping

from .region import DEFAULT_REGION, load_region
from .road_graph import DEFAULT_GRAPH, haversine_m, load_road_graph
from .route_candidates import QUERY_SCHEMA_VERSION, candidate_version, target_polygon, write_csv


def validate_problem(routes, weights, costs, budget):
    if isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 0:
        raise ValueError("Budget must be a nonnegative integer cost allowance")
    ids = [route["query_id"] for route in routes]
    if len(ids) != len(set(ids)):
        raise ValueError("Candidate query IDs must be unique")
    if set(costs) != set(ids):
        raise ValueError("Costs must specify exactly one entry for every candidate query")
    for value in costs.values():
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError("Query costs must be positive integer units")
    if any(not math.isfinite(value) or value < 0 for value in weights.values()):
        raise ValueError("Target weights must be finite and nonnegative")
    target_ids = set(weights)
    if any(not set(route["target_edge_ids"]) <= target_ids for route in routes):
        raise ValueError("Candidate target coverage contains an unknown target edge")


def coverage(routes):
    return set().union(*(set(route["target_edge_ids"]) for route in routes)) if routes else set()


def weighted_value(edges, weights):
    return math.fsum(weights[edge] for edge in sorted(edges))


def choose_routes(routes, weights, costs, budget):
    """Greedy marginal weighted coverage/cost, guarded by the best single query.

    The single-query guard avoids a cheap early choice blocking a more useful
    affordable query. This remains a heuristic, not an exact knapsack solver.
    """
    validate_problem(routes, weights, costs, budget)
    remaining, selected, observed, left = list(routes), [], set(), budget
    while remaining:
        ranked = []
        for route in remaining:
            query_id = route["query_id"]
            if costs[query_id] <= left:
                gain = weighted_value(set(route["target_edge_ids"]) - observed, weights)
                if gain > 0:
                    ranked.append(((-gain / costs[query_id], -gain, costs[query_id], query_id), route))
        if not ranked:
            break
        _, best = min(ranked, key=lambda item: item[0])
        selected.append(best)
        left -= costs[best["query_id"]]
        observed.update(best["target_edge_ids"])
        remaining.remove(best)
    affordable = [route for route in routes if costs[route["query_id"]] <= budget]
    if affordable:
        best_single = min(affordable, key=lambda route: (
            -weighted_value(set(route["target_edge_ids"]), weights), costs[route["query_id"]], route["query_id"]))
        if weighted_value(set(best_single["target_edge_ids"]), weights) > weighted_value(observed, weights):
            selected = [best_single]
            left = budget - costs[best_single["query_id"]]
    return selected, left


def selection_metrics(selected, weights, coverable, costs, budget):
    included = coverage(selected)
    length = weighted_value(included, weights)
    total, ceiling = weighted_value(set(weights), weights), weighted_value(coverable, weights)
    return {"allowed_units": budget, "used_units": sum(costs[route["query_id"]] for route in selected),
        "selected_queries": len(selected), "covered_target_edges": len(included),
        "covered_directed_length_m": length, "whole_target_length_fraction": length / total if total else 0.,
        "candidate_coverable_length_fraction": length / ceiling if ceiling else 0.}


def benchmark(routes, weights, costs, budgets, trials=100, seed=42):
    if not isinstance(trials, int) or trials < 1:
        raise ValueError("Random trial count must be positive")
    if not budgets:
        raise ValueError("Provide at least one budget")
    coverable = coverage(routes)
    rows, selections = [], {}
    # Same seeded orders at every allowance isolate the budget effect.
    rng = random.Random(seed)
    permutations = [rng.sample(routes, len(routes)) for _ in range(trials)]
    for budget in sorted(set(budgets)):
        chosen, _ = choose_routes(routes, weights, costs, budget)
        selected = selection_metrics(chosen, weights, coverable, costs, budget)
        random_metrics = []
        for order in permutations:
            left, sample = budget, []
            for route in order:
                cost = costs[route["query_id"]]
                if cost <= left:
                    sample.append(route)
                    left -= cost
            random_metrics.append(selection_metrics(sample, weights, coverable, costs, budget))
        rows.append({**selected,
            "random_mean_used_units": fmean(item["used_units"] for item in random_metrics),
            "random_mean_selected_queries": fmean(item["selected_queries"] for item in random_metrics),
            "random_mean_whole_target_length_fraction": fmean(item["whole_target_length_fraction"] for item in random_metrics),
            "random_min_whole_target_length_fraction": min(item["whole_target_length_fraction"] for item in random_metrics),
            "random_max_whole_target_length_fraction": max(item["whole_target_length_fraction"] for item in random_metrics)})
        selections[str(budget)] = [route["query_id"] for route in chosen]
    return rows, selections


def load_pool(path, network, region):
    pool = json.loads(Path(path).read_text())
    if pool.get("schema_version") != QUERY_SCHEMA_VERSION or "region_version" not in pool:
        raise ValueError("Regenerate candidates with python3 -m traffic_sensing.route_candidates")
    region_version = "region-" + hashlib.sha256(json.dumps(region, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if pool["graph_version"] != network.graph_version or pool["region_version"] != region_version:
        raise ValueError("Graph/region version mismatch; regenerate the candidate pool")
    version = candidate_version(pool["graph_version"], pool["region_version"], pool["settings"],
                                pool["anchors"], pool["queries"], pool["unreachable_pairs"])
    if pool["query_version"] != version:
        raise ValueError("Candidate content/version mismatch; regenerate rather than edit the pool")
    if not pool["queries"]:
        raise ValueError("No reachable candidate queries; revise endpoints before optimization")
    polygon = target_polygon(region)
    weights = {edge_id: network.graph.edges[location]["length_m"] for edge_id, location in network.edge_index.items()
               if polygon.intersects(network.graph.edges[location]["geometry"])}
    source_ids, target_ids = set(network.edge_index), set(weights)
    for route in pool["queries"]:
        edges = route["expected_edge_ids"]
        if not edges or not set(edges) <= source_ids:
            raise ValueError("Candidate contains an empty or unknown expected road path")
        locations = [network.edge_index[edge] for edge in edges]
        if (locations[0][0] != route["origin_node"] or locations[-1][1] != route["destination_node"]
                or route["origin_node"] == route["destination_node"]
                or any(a[1] != b[0] for a, b in zip(locations, locations[1:]))):
            raise ValueError("Candidate path disagrees with its directed endpoints/topology")
        if set(route["target_edge_ids"]) != set(edges) & target_ids:
            raise ValueError("Candidate target coverage disagrees with the fixed monitoring target")
    return pool, weights


def load_costs(routes, path=None, unit=None):
    if path is None:
        if unit:
            raise ValueError("Unit-query assumptions cannot be relabeled; provide --costs for a custom cost model")
        return dict.fromkeys((route["query_id"] for route in routes), 1), {
            "mode": "unit_query_assumption", "unit": "hypothetical_route_requests",
            "note": "One abstract request per A→B; not measured charges, USD, or current Apify tile units."}
    if not unit or not unit.strip():
        raise ValueError("Custom --costs requires an explicit --cost-unit")
    costs = {}
    with Path(path).open(newline="") as file:
        for row in csv.DictReader(file):
            query_id = row["query_id"]
            if query_id in costs:
                raise ValueError(f"Duplicate cost entry: {query_id}")
            try:
                costs[query_id] = int(row["cost_units"])
            except (ValueError, TypeError):
                raise ValueError("Cost CSV requires integer cost_units") from None
    return costs, {"mode": "provided_additive_cost_units", "unit": unit.strip(), "source": str(Path(path).resolve()),
                   "note": "Provided positive integer costs; no shared-tile marginal-cost deduplication or invoice validation."}


def geographic_report(network, region, weights, selected):
    landmarks = [feature for feature in region["features"] if feature.get("properties", {}).get("role") == "landmark"]
    if not landmarks:
        return {"method": "no_landmarks", "catchments": []}
    groups = {feature["id"]: {"landmark": feature["id"], "target_length_m": 0., "selected_length_m": 0.}
              for feature in landmarks}
    chosen = coverage(selected)
    for edge_id, length in weights.items():
        center = network.graph.edges[network.edge_index[edge_id]]["geometry"].interpolate(.5, normalized=True)
        nearest = min(landmarks, key=lambda feature: (
            haversine_m((center.x, center.y), feature["geometry"]["coordinates"]), feature["id"]))
        groups[nearest["id"]]["target_length_m"] += length
        if edge_id in chosen:
            groups[nearest["id"]]["selected_length_m"] += length
    for item in groups.values():
        item["selected_fraction"] = item["selected_length_m"] / item["target_length_m"] if item["target_length_m"] else None
    gaps = []
    for feature in landmarks:
        distance = min(haversine_m(feature["geometry"]["coordinates"], (data["lon"], data["lat"]))
                       for _, data in network.graph.nodes(data=True))
        if distance > 1000:
            gaps.append({"landmark": feature["id"], "nearest_graph_node_distance_m": distance})
    return {"method": "nearest landmark to each edge midpoint; heuristic catchments, not administrative areas",
            "scope": "only exported target roads; omitted source roads are unknown", "catchments": list(groups.values()),
            "landmarks_without_node_within_1000m": gaps}


def export_optimization(network, region, pool, weights, costs, cost_model, rows, selections, directory,
                        map_budget, trials, seed, plot=True):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lookup = {route["query_id"]: route for route in pool["queries"]}
    coverable = coverage(pool["queries"])
    chosen = [lookup[query_id] for query_id in selections[str(map_budget)]]
    total_length, reachable_length = weighted_value(set(weights), weights), weighted_value(coverable, weights)
    summary = {"graph_version": network.graph_version, "region_version": pool["region_version"],
        "query_version": pool["query_version"], "candidate_queries": len(lookup),
        "method": "greedy_marginal_length_per_cost_with_best_single_query_guard",
        "budget_scope": "one virtual acquisition round, not a persistent daily scheduler", "cost_model": cost_model,
        "target_edges": len(weights), "target_directed_full_edge_length_m": total_length,
        "candidate_coverable_edges": len(coverable), "candidate_coverable_length_m": reachable_length,
        "pool_length_ceiling_fraction": reachable_length / total_length if total_length else 0.,
        "random_trials": trials, "random_seed": seed, "results": rows,
        "selected_query_ids_by_budget": selections, "map_budget": map_budget,
        "geographic_balance_at_map_budget": geographic_report(network, region, weights, chosen),
        "executed": False, "network_requests": 0, "traffic_observed": False,
        "limitations": ["Static expected-path coverage, not monitoring accuracy, freshness, ML benefit, or measured savings",
            "Greedy selection and the single-query guard do not prove global optimality",
            "The full exported target stays in the denominator; pool-relative coverage is reported separately",
            "The graph can omit real roads, including the known Nahr el Kalb gap",
            "Full directed edge lengths include boundary-crossing portions and opposing flows separately",
            "Random ranges describe sampled query subsets, not confidence intervals for future traffic",
            "Candidate discovery, shared tile costs and provider route changes require a validated acquisition backend"]}
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    write_csv(directory / "coverage_by_budget.csv", list(rows[0]), rows)
    detailed = {}
    for budget, query_ids in selections.items():
        included, details = set(), []
        for order, query_id in enumerate(query_ids, 1):
            route = lookup[query_id]
            gain = weighted_value(set(route["target_edge_ids"]) - included, weights)
            included.update(route["target_edge_ids"])
            details.append({**route, "order": order, "cost_units": costs[query_id], "marginal_length_m": gain})
        detailed[budget] = details
    (directory / "selected_routes.json").write_text(json.dumps({"graph_version": network.graph_version,
        "query_version": pool["query_version"], "cost_model": cost_model, "expected_coverage_only": True,
        "executed": False, "selections": detailed}, separators=(",", ":")))
    chosen_edges = coverage(chosen)
    features = []
    for edge_id, location in sorted(network.edge_index.items()):
        category = ("outside_target" if edge_id not in weights else "selected" if edge_id in chosen_edges
                    else "candidate_only" if edge_id in coverable else "outside_candidate_pool")
        features.append({"type": "Feature", "id": f"{network.graph_version}:{edge_id}",
            "geometry": mapping(network.graph.edges[location]["geometry"]), "properties": {
                "edge_id": edge_id, "graph_version": network.graph_version, "planning_status": category}})
    (directory / "selection_coverage.geojson").write_text(json.dumps({"type": "FeatureCollection",
        "metadata": {"query_version": pool["query_version"], "expected_coverage_only": True,
                     "allowance": map_budget, "cost_model": cost_model}, "features": features}, separators=(",", ":")))
    if plot:
        draw_optimization(network, region, pool, weights, rows, detailed[str(map_budget)], summary, directory)
    return summary


def draw_optimization(network, region, pool, weights, rows, selected, summary, directory):
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/traffic-sensing-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    budgets = [row["allowed_units"] for row in rows]
    ceiling = summary["pool_length_ceiling_fraction"]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, denominator, title in zip(axes, (1., ceiling), ("Whole exported target", "Candidate-coverable subset only")):
        factor = 100 / denominator if denominator else 0.
        axis.plot(budgets, [factor * row["whole_target_length_fraction"] for row in rows], "o-", label="Greedy + single-query guard")
        axis.plot(budgets, [factor * row["random_mean_whole_target_length_fraction"] for row in rows], "o--", label="Random queries (mean)")
        axis.fill_between(budgets, [factor * row["random_min_whole_target_length_fraction"] for row in rows],
                          [factor * row["random_max_whole_target_length_fraction"] for row in rows],
                          color="tab:orange", alpha=.12, label=f"Random min–max ({summary['random_trials']} trials)")
        axis.axhline(100 * ceiling / denominator if denominator else 0, color="#a32828", linestyle=":", label="Candidate pool ceiling")
        axis.set(title=title, xlabel="Allowed " + summary["cost_model"]["unit"], ylabel="Directed target road length covered (%)", ylim=(0, 103))
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    figure.suptitle("Offline endpoint selection — static expected paths, no traffic accuracy claim")
    figure.tight_layout()
    figure.savefig(directory / "coverage_by_budget.png", dpi=160)
    plt.close(figure)
    figure, (axis, bars) = plt.subplots(1, 2, figsize=(14, 9), gridspec_kw={"width_ratios": [1.5, 1]})
    coverable, chosen = coverage(pool["queries"]), coverage(selected)
    colors = {"outside": "#e1e5e8", "unreachable": "#b8c1c8", "available": "#ddb15f", "chosen": "#285f8f"}
    groups = {key: [] for key in colors}
    for edge_id, location in network.edge_index.items():
        key = ("outside" if edge_id not in weights else "chosen" if edge_id in chosen
               else "available" if edge_id in coverable else "unreachable")
        groups[key].append(list(network.graph.edges[location]["geometry"].coords))
    for key, lines in groups.items():
        axis.add_collection(LineCollection(lines, colors=colors[key], linewidths=.7 if key == "chosen" else .4))
    polygon = target_polygon(region)
    x, y = polygon.exterior.xy
    axis.plot(x, y, "--", color="#16a5a5", linewidth=1.)
    endpoint_nodes = {route[field] for route in selected for field in ("origin_node", "destination_node")}
    for anchor in pool["anchors"]:
        if anchor["node_id"] in endpoint_nodes:
            axis.scatter(anchor["longitude"], anchor["latitude"], color="#a53f36", s=16)
            axis.annotate(str(anchor["anchor_id"]), (anchor["longitude"], anchor["latitude"]),
                          xytext=(3, 3), textcoords="offset points", fontsize=7)
    for gap in summary["geographic_balance_at_map_budget"].get("landmarks_without_node_within_1000m", []):
        feature = next(f for f in region["features"] if f.get("id") == gap["landmark"])
        x, y = feature["geometry"]["coordinates"]
        axis.scatter(x, y, marker="x", color="#a32828", s=30)
        axis.annotate(gap["landmark"] + " (graph gap)", (x, y), fontsize=7)
    axis.autoscale()
    axis.set_aspect(1 / math.cos(math.radians(polygon.centroid.y)))
    axis.set(title=f"Selected A→B queries at allowance {summary['map_budget']}", xlabel="Longitude", ylabel="Latitude")
    axis.legend(handles=[Line2D([0], [0], color=colors[key], label=label) for key, label in (
        ("chosen", "Selected expected roads"), ("available", "Other candidate roads"),
        ("unreachable", "Target outside candidate pool"))], loc="lower right", fontsize=7)
    labels = [f"{route['order']}. A{route['origin_anchor']} → A{route['destination_anchor']}" for route in selected]
    bars.barh(labels, [route["marginal_length_m"] / 1000 for route in selected], color="#285f8f")
    bars.invert_yaxis()
    bars.set(title="Chosen ordered pairs", xlabel="Additional directed target length (km)")
    bars.grid(axis="x", alpha=.2)
    figure.suptitle("Static planning selection — no acquisitions executed")
    figure.tight_layout()
    figure.savefig(directory / "selected_routes.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--region", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--candidates", type=Path, default=Path("outputs/route_candidates/candidates.json"))
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 5, 10, 20, 40, 80])
    parser.add_argument("--costs", type=Path, help="CSV: query_id,cost_units; positive integer additive costs")
    parser.add_argument("--cost-unit", help="Required descriptive unit for --costs; does not establish provider billing")
    parser.add_argument("--random-trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--map-budget", type=int, help="One of --budgets; defaults to the middle allowance")
    parser.add_argument("--output", type=Path, default=Path("outputs/route_optimization"))
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    try:
        network = load_road_graph(args.graph)
        region = load_region(args.region)
        pool, weights = load_pool(args.candidates, network, region)
        costs, model = load_costs(pool["queries"], args.costs, args.cost_unit)
        rows, selections = benchmark(pool["queries"], weights, costs, args.budgets, args.random_trials, args.seed)
        map_budget = args.map_budget if args.map_budget is not None else rows[len(rows) // 2]["allowed_units"]
        if map_budget not in {row["allowed_units"] for row in rows}:
            raise ValueError("--map-budget must be one of --budgets")
        summary = export_optimization(network, region, pool, weights, costs, model, rows, selections,
                                      args.output, map_budget, args.random_trials, args.seed, not args.no_plot)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Route optimization failed: {error}\n")
    print(f"Cost model: {model['unit']} ({model['mode']}); no provider charges measured.")
    print(f"All-candidate ceiling: {summary['pool_length_ceiling_fraction']:.1%} of exported target road length.")
    for row in rows:
        print(f"Allowance {row['allowed_units']}: selected {row['selected_queries']} queries / {row['used_units']} units; "
              f"whole target {row['whole_target_length_fraction']:.1%}; pool-relative {row['candidate_coverable_length_fraction']:.1%}; "
              f"random mean whole target {row['random_mean_whole_target_length_fraction']:.1%}.")
    print(f"Files: {args.output.resolve()}. No collection, model inference or network requests.")


if __name__ == "__main__":
    main()
