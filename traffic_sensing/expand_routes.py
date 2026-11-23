"""Expand a saved A→B pool around uncovered roads. No network or traffic inputs."""
import argparse
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import json
import math
from numbers import Integral
from pathlib import Path

import networkx as nx

from .optimize_routes import (benchmark, coverage, export_optimization, load_costs, load_pool, weighted_value)
from .region import DEFAULT_REGION, load_region
from .road_graph import DEFAULT_GRAPH, haversine_m, load_road_graph
from .route_candidates import (export_candidates, package_candidates, route_record, routing_projection, write_csv)


def expand_candidates(network, region, baseline, baseline_summary, weights, max_added=1000,
                      max_focus=5000, target_fraction=.8, min_new_length_m=0., progress=None):
    """Preserve every parent query; add only genuine shortest paths covering a focus road.

    Propose the local u→v pair plus inbound/outbound links to the nearest and farthest
    ORIGINAL anchor. Longer probes can connect local roads to useful corridors.
    Never concatenate forced segments, create a second path for an existing pair,
    or claim a bypassed road was covered. Work limits bound path-search effort.
    """
    for value, name in ((max_added, "Maximum added routes"), (max_focus, "Maximum focus roads")):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(name + " must be a nonnegative integer")
    if not math.isfinite(target_fraction) or not 0 <= target_fraction <= 1:
        raise ValueError("Target coverage fraction must be finite and between 0 and 1")
    if not math.isfinite(min_new_length_m) or min_new_length_m < 0:
        raise ValueError("Minimum added road length must be finite and nonnegative")
    if (baseline["graph_version"] != network.graph_version
            or baseline_summary["query_version"] != baseline["query_version"]
            or baseline_summary["region_version"] != baseline["region_version"]):
        raise ValueError("Baseline graph, region and summary versions must agree")
    anchors, routes, unreachable = map(deepcopy, (baseline["anchors"], baseline["queries"], baseline["unreachable_pairs"]))
    if not anchors:
        raise ValueError("Expansion requires baseline endpoints")
    target_ids = set(weights)
    covered = coverage(routes)
    if not covered <= target_ids:
        raise ValueError("Baseline coverage contains roads outside the fixed target")
    graph = routing_projection(network, baseline["settings"]["path_weight"])
    originals = {anchor["node_id"]: anchor for anchor in baseline["anchors"]}
    endpoints = {anchor["node_id"]: anchor["anchor_id"] for anchor in anchors}
    lookup = {(route["origin_node"], route["destination_node"]): route for route in routes}
    failed_pairs = {(row["origin_node"], row["destination_node"]) for row in unreachable}
    initial_count = len(routes)
    baseline_length = weighted_value(covered, weights)
    total = weighted_value(target_ids, weights)
    if total <= 0:
        raise ValueError("Expansion requires positive target road length")
    stats = {"focus_roads_examined": 0, "shortest_path_searches": 0, "added_routes": 0}
    growth = [{"added_routes": 0, "total_queries": initial_count, "covered_target_edges": len(covered),
               "covered_target_length_m": baseline_length, "whole_target_length_fraction": baseline_length / total}]
    outcomes = []

    @lru_cache(maxsize=4096)
    def shortest(start, end):
        if (start, end) in lookup:
            route = lookup[(start, end)]
            edge_ids = tuple(route["expected_edge_ids"])
            nodes = (start,) + tuple(network.edge_index[edge][1] for edge in edge_ids)
            return route["path_weight_value"], nodes, edge_ids, frozenset(route["target_edge_ids"])
        if (start, end) in failed_pairs:
            return None
        stats["shortest_path_searches"] += 1
        try:
            distance, nodes = nx.bidirectional_dijkstra(graph, start, end, weight="cost")
        except nx.NetworkXNoPath:
            failed_pairs.add((start, end))
            unreachable.append({"query_id": f"od:{start}:{end}", "origin_node": start,
                                "destination_node": end, "reason": "no_directed_path"})
            return None
        edge_ids = tuple(graph[u][v]["edge_id"] for u, v in zip(nodes, nodes[1:]))
        return distance, tuple(nodes), edge_ids, frozenset(edge_ids) & target_ids

    def endpoint(node):
        if node not in endpoints:
            identifier = max(endpoints.values(), default=0) + 1
            data = network.graph.nodes[node]
            endpoints[node] = identifier
            anchors.append({"anchor_id": identifier, "node_id": node, "longitude": data["lon"],
                            "latitude": data["lat"], "selection_reason": "coverage_expansion"})
        return endpoints[node]

    stop_reason = "focus_roads_exhausted"
    focus_order = sorted(target_ids - covered, key=lambda edge: (-weights[edge], edge))
    for edge_id in focus_order:
        if growth[-1]["whole_target_length_fraction"] >= target_fraction:
            stop_reason = "target_fraction_reached"
            break
        if stats["added_routes"] >= max_added:
            stop_reason = "max_added_routes"
            break
        if stats["focus_roads_examined"] >= max_focus:
            stop_reason = "max_focus_roads"
            break
        if edge_id in covered:
            continue
        stats["focus_roads_examined"] += 1
        u, v, _ = network.edge_index[edge_id]
        outcome = {"focus_edge_id": edge_id, "length_m": weights[edge_id]}
        if u == v:
            outcomes.append({**outcome, "status": "self_loop_not_a_distinct_endpoint_shortest_path"})
            continue
        if graph[u][v]["edge_id"] != edge_id:
            outcomes.append({**outcome, "status": "parallel_edge_omitted_by_static_routing_projection"})
            continue
        direct = shortest(u, v)
        if direct is not None and direct[0] < graph[u][v]["cost"] - 1e-9:
            outcomes.append({**outcome, "status": "lower_cost_bypass_under_current_static_weight"})
            continue
        center = network.graph.edges[network.edge_index[edge_id]]["geometry"].interpolate(.5, normalized=True)
        possible = [node for node in originals if node not in (u, v)]
        ordered = sorted(possible, key=lambda node: (haversine_m((center.x, center.y),
            (originals[node]["longitude"], originals[node]["latitude"])), node))
        pairs = [(u, v)]
        if ordered:
            for node in dict.fromkeys((ordered[0], ordered[-1])):
                pairs.extend(((u, node), (node, v)))
        ranked = []
        for start, end in dict.fromkeys(pairs):
            if start == end or (start, end) in lookup:
                continue
            path = shortest(start, end)
            if path is None or edge_id not in path[2]:
                continue
            gain = weighted_value(set(path[3]) - covered, weights)
            if gain > min_new_length_m:
                ranked.append(((-gain, path[0], start, end), start, end, path, gain))
        if not ranked:
            outcomes.append({**outcome, "status": "no_novel_proposed_shortest_path_containing_focus"})
            continue
        _, start, end, path, gain = min(ranked, key=lambda item: item[0])
        route = route_record(network, graph, start, end, path[1], path[0], target_ids, endpoint(start), endpoint(end))
        route.update(generation_reason="coverage_expansion", focus_edge_id=edge_id,
                     new_pool_length_m_at_generation=gain)
        routes.append(route)
        lookup[(start, end)] = route
        covered.update(route["target_edge_ids"])
        stats["added_routes"] += 1
        outcomes.append({**outcome, "status": "added", "query_id": route["query_id"], "new_pool_length_m": gain})
        growth.append({"added_routes": stats["added_routes"], "total_queries": len(routes),
            "covered_target_edges": len(covered), "covered_target_length_m": weighted_value(covered, weights),
            "whole_target_length_fraction": weighted_value(covered, weights) / total})
        if progress and (stats["added_routes"] == 1 or stats["added_routes"] % 100 == 0):
            progress(stats["added_routes"], growth[-1]["whole_target_length_fraction"])
    # Also classify termination if the final iteration hit a requested bound/goal.
    if growth[-1]["whole_target_length_fraction"] >= target_fraction:
        stop_reason = "target_fraction_reached"
    elif stats["added_routes"] >= max_added:
        stop_reason = "max_added_routes"
    elif stats["focus_roads_examined"] >= max_focus:
        stop_reason = "max_focus_roads"
    settings = deepcopy(baseline["settings"])
    settings["expansion"] = {"algorithm": "uncovered_edge_local_and_seed_anchor_shortest_paths_v1",
        "parent_query_version": baseline["query_version"], "max_added_routes": max_added,
        "max_focus_roads": max_focus, "target_length_fraction": target_fraction,
        "min_new_length_m": min_new_length_m, "local_endpoints_ignore_seed_spacing": True}
    anchor_report = deepcopy(baseline_summary["anchor_selection"])
    anchor_report.update(selected_anchors=len(anchors), baseline_endpoints=len(baseline["anchors"]),
                         added_endpoints=len(anchors) - len(baseline["anchors"]),
                         endpoint_pool="original_anchors_plus_local_road_endpoints")
    result = package_candidates(network, region, anchors, anchor_report, routes, unreachable, settings, target_ids)
    result["summary"]["pair_generation"] = "sparse_expansion; not all combinations of additional endpoints"
    result["summary"]["expansion"] = {**stats, "parent_query_version": baseline["query_version"],
        "baseline_queries": initial_count, "baseline_target_length_fraction": baseline_length / total,
        "requested_target_length_fraction": target_fraction, "target_fraction_reached": growth[-1]["whole_target_length_fraction"] >= target_fraction,
        "stop_reason": stop_reason, "focus_outcome_counts": dict(Counter(row["status"] for row in outcomes))}
    result["summary"]["limitations"].extend([
        "All parent queries are preserved; extra endpoints are local proposals, not an exhaustive endpoint search",
        "Additional paths must actually contain their focus edge under the same static shortest-path weight",
        "Self-loops, omitted parallels and cheaper bypasses may remain unqueryable under this path model",
        "The requested coverage fraction is a stopping goal, not a guarantee or a provider-confirmed observation"])
    if not result["summary"]["expansion"]["target_fraction_reached"]:
        result["summary"]["warnings"].append("Requested coverage goal was not reached within the expansion work limits")
    result.update(growth=growth, focus_outcomes=outcomes)
    return result


def compare_pools(network, region, baseline, expanded, weights, directory, budgets, trials=100, seed=42, plot=True):
    directory = Path(directory)
    reports = {}
    for label, pool in (("baseline", baseline), ("expanded", expanded)):
        costs, model = load_costs(pool["queries"])
        rows, selections = benchmark(pool["queries"], weights, costs, budgets, trials, seed)
        reports[label] = export_optimization(network, region, pool, weights, costs, model, rows, selections,
            directory / label, rows[len(rows) // 2]["allowed_units"], trials, seed, plot)
    comparisons = []
    for old, new in zip(reports["baseline"]["results"], reports["expanded"]["results"]):
        comparisons.append({"allowed_hypothetical_route_requests": old["allowed_units"],
            "baseline_used_units": old["used_units"], "expanded_used_units": new["used_units"],
            "baseline_whole_target_fraction": old["whole_target_length_fraction"],
            "expanded_whole_target_fraction": new["whole_target_length_fraction"],
            "coverage_difference_percentage_points": 100 * (new["whole_target_length_fraction"] - old["whole_target_length_fraction"]),
            "baseline_random_mean_fraction": old["random_mean_whole_target_length_fraction"],
            "expanded_random_mean_fraction": new["random_mean_whole_target_length_fraction"]})
    output = {"graph_version": network.graph_version, "region_version": baseline["region_version"],
        "baseline_query_version": baseline["query_version"], "expanded_query_version": expanded["query_version"],
        "baseline_pool_ceiling_fraction": reports["baseline"]["pool_length_ceiling_fraction"],
        "expanded_pool_ceiling_fraction": reports["expanded"]["pool_length_ceiling_fraction"],
        "cost_assumption": "one hypothetical route request per query in both pools; no measured charges",
        "same_fixed_target": True, "results": comparisons, "executed": False,
        "note": "Greedy is heuristic: a larger feasible pool need not improve its chosen subset at every allowance."}
    (directory / "comparison.json").write_text(json.dumps(output, indent=2))
    write_csv(directory / "comparison.csv", list(comparisons[0]), comparisons)
    if plot:
        draw_comparison(output, directory / "coverage_comparison.png")
    return output


def draw_comparison(report, path):
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/traffic-sensing-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(9, 5))
    budgets = [row["allowed_hypothetical_route_requests"] for row in report["results"]]
    for label, color in (("baseline", "#44688d"), ("expanded", "#279069")):
        axis.plot(budgets, [100 * row[f"{label}_whole_target_fraction"] for row in report["results"]],
                  "o-", color=color, label=label.capitalize() + " pool: selected coverage")
        axis.axhline(100 * report[f"{label}_pool_ceiling_fraction"], color=color, linestyle=":",
                     label=label.capitalize() + " pool: all-candidate ceiling")
    axis.set(xlabel="Allowed hypothetical route requests per round", ylabel="Exported target road length covered (%)",
             ylim=(0, 100), title="Same graph, target and request allowances\nStatic expected paths — no traffic accuracy or billing claim")
    axis.legend(fontsize=8)
    axis.grid(alpha=.2)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def draw_expansion(network, region, baseline, result, path):
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/traffic-sensing-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from .route_candidates import target_polygon

    figure, (axis, curve) = plt.subplots(1, 2, figsize=(14, 9), gridspec_kw={"width_ratios": [1.3, 1]})
    original, expanded = coverage(baseline["queries"]), coverage(result["routes"])
    colors = {"outside": "#e0e4e7", "uncovered": "#acb7c0", "baseline": "#44688d", "new": "#279069"}
    groups = {key: [] for key in colors}
    for edge_id, location in network.edge_index.items():
        key = ("outside" if edge_id not in result["target_edge_ids"] else "baseline" if edge_id in original
               else "new" if edge_id in expanded else "uncovered")
        groups[key].append(list(network.graph.edges[location]["geometry"].coords))
    for key, lines in groups.items():
        axis.add_collection(LineCollection(lines, colors=colors[key], linewidths=.45))
    polygon = target_polygon(region)
    x, y = polygon.exterior.xy
    axis.plot(x, y, "--", color="#159fa7", linewidth=1.)
    source_anchors = len(baseline["anchors"])
    for subset, color, size in ((result["anchors"][:source_anchors], "#a53f36", 12),
                                 (result["anchors"][source_anchors:], "#69589b", 2)):
        axis.scatter([a["longitude"] for a in subset], [a["latitude"] for a in subset], c=color, s=size, zorder=4)
    for item in result["summary"]["anchor_selection"]["landmarks"]:
        if item["status"] == "outside_snap_radius":
            x, y = item["coordinates"]
            axis.scatter(x, y, marker="x", c="#a32828", s=30)
            axis.annotate(item["id"] + " (graph gap)", (x, y), fontsize=7)
    axis.autoscale()
    axis.set_aspect(1 / math.cos(math.radians(polygon.centroid.y)))
    axis.set(title="Expected pool coverage after local endpoint expansion", xlabel="Longitude", ylabel="Latitude")
    axis.legend(handles=[Line2D([0], [0], color=colors[key], label=label) for key, label in (
        ("baseline", "Covered by original pool"), ("new", "Newly covered by expanded pool"),
        ("uncovered", "Target still outside pool"))], fontsize=8, loc="lower right")
    curve.plot([r["added_routes"] for r in result["growth"]],
               [100 * r["whole_target_length_fraction"] for r in result["growth"]], color="#279069")
    curve.axhline(100 * result["summary"]["expansion"]["requested_target_length_fraction"], color="#a32828", linestyle=":", label="Requested stopping goal")
    curve.set(xlabel="Additional candidate queries generated (not executed)",
              ylabel="Exported target directed road length covered (%)", ylim=(0, 103),
              title="Candidate pool coverage growth")
    curve.grid(alpha=.2)
    curve.legend(fontsize=8)
    figure.suptitle("Offline local A→B expansion — expected geometry, no traffic observations")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--region", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--baseline", type=Path, default=Path("outputs/route_candidates"), help="Directory containing baseline candidates.json and summary.json")
    parser.add_argument("--output", type=Path, default=Path("outputs/expanded_route_candidates"))
    parser.add_argument("--max-added", type=int, default=1000)
    parser.add_argument("--max-focus", type=int, default=5000)
    parser.add_argument("--target-coverage", type=float, default=.8)
    parser.add_argument("--min-new-length-m", type=float, default=0.)
    parser.add_argument("--benchmark", action="store_true", help="Compare both pools at the same hypothetical unit-query allowances")
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 5, 10, 20, 40, 80])
    parser.add_argument("--random-trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.output.resolve() == args.baseline.resolve():
        parser.error("Expansion output must differ from baseline; keep the original pool for comparison")
    if args.benchmark and (args.random_trials < 1 or any(budget < 0 for budget in args.budgets)):
        parser.error("Benchmark needs positive random trials and nonnegative request allowances")
    try:
        network, region = load_road_graph(args.graph), load_region(args.region)
        baseline, weights = load_pool(args.baseline / "candidates.json", network, region)
        baseline_summary = json.loads((args.baseline / "summary.json").read_text())
        print(f"Expanding {len(baseline['queries'])} baseline queries with at most {args.max_added} additional queries...", flush=True)
        result = expand_candidates(network, region, baseline, baseline_summary, weights,
            args.max_added, args.max_focus, args.target_coverage, args.min_new_length_m,
            progress=lambda count, fraction: print(f"Added {count} queries; expected target length coverage {fraction:.1%}", flush=True))
        export_candidates(network, region, result, args.output, plot=False)
        write_csv(args.output / "growth.csv", list(result["growth"][0]), result["growth"])
        write_csv(args.output / "focus_outcomes.csv", ["focus_edge_id", "length_m", "status", "query_id", "new_pool_length_m"], result["focus_outcomes"])
        if not args.no_plot:
            draw_expansion(network, region, baseline, result, args.output / "expansion_overview.png")
        stats = result["summary"]["expansion"]
        print(f"Pool coverage: {stats['baseline_target_length_fraction']:.1%} → {result['summary']['candidate_target_length_fraction']:.1%}; "
              f"added {stats['added_routes']} queries. Stop: {stats['stop_reason']}.", flush=True)
        if args.benchmark:
            expanded, expanded_weights = load_pool(args.output / "candidates.json", network, region)
            if expanded_weights != weights:
                raise ValueError("Expanded pool changed the fixed evaluation target")
            print("Benchmarking both pools at equal hypothetical unit-query allowances...", flush=True)
            compared = compare_pools(network, region, baseline, expanded, weights, args.output / "comparison",
                                     args.budgets, args.random_trials, args.seed, not args.no_plot)
            for row in compared["results"]:
                print(f"Allowance {row['allowed_hypothetical_route_requests']}: baseline "
                      f"{row['baseline_whole_target_fraction']:.1%}, expanded {row['expanded_whole_target_fraction']:.1%}", flush=True)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Route expansion failed: {error}\n")
    print(f"Files: {args.output.resolve()}. No source graph changes, provider requests or traffic collection.")


if __name__ == "__main__":
    main()
