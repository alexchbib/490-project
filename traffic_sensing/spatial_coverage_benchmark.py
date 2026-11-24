"""Benchmark hypothetical query coverage on a saved directed road graph."""

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import random
from statistics import fmean

import networkx as nx

from .optimize_routes import choose_routes, coverage, weighted_value
from .road_graph import DEFAULT_GRAPH, load_road_graph
from .route_candidates import routing_projection, write_csv
from .spatial_coverage_waypoints import (
    DEFAULT_CORRIDORS, GUIDE_RADIUS_M, INTERMEDIATE_WAYPOINTS, generate_waypoint_variant,
    load_configured_corridors, route_edges,
)

DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "outputs" / "spatial_coverage_benchmark"
COMMON_BUDGETS = (5, 10, 20, 30)
DEFAULT_BUDGETS = (1, *COMMON_BUDGETS, 40, 80)
DEFAULT_SEEDS = (11, 22, 33, 44, 55)
PATH_WEIGHT = "free_flow_time_sec"
ARTERIAL_MULTIPLIERS = {"motorway": 4, "trunk": 4, "primary": 3, "secondary": 2}
FIXED_PAIR_STRATEGY = "waypoint_direct_greedy_pairs"
COMPARISONS = {
    ("single_edges", "naive_single_edge"): "Naive single edge",
    ("uniform_endpoints", "random_corridor"): "Random · uniform endpoints",
    ("uniform_endpoints", "greedy_corridor"): "Greedy · uniform endpoints",
    ("arterial_endpoints", "random_corridor"): "Random · arterial endpoints",
    ("arterial_endpoints", "greedy_corridor"): "Greedy · arterial endpoints",
    ("uniform_waypoints", "random_corridor"): "Random · uniform + waypoints",
    ("uniform_waypoints", "greedy_corridor"): "Greedy · uniform + waypoints",
    ("arterial_waypoints", "random_corridor"): "Random · arterial + waypoints",
    ("arterial_waypoints", "greedy_corridor"): "Greedy · arterial + waypoints",
    ("configured_corridors", "configured_order"): "Production · config order",
    ("configured_corridors", "random_corridor"): "Random · production",
    ("configured_corridors", "greedy_corridor"): "Greedy · production",
}


def edge_priorities(network):
    lengths, priorities, arterials = {}, {}, set()
    for edge_id, location in network.edge_index.items():
        edge = network.graph.edges[location]
        highway = str(edge.get("highway", "")).strip().lower().removesuffix("_link")
        multiplier = ARTERIAL_MULTIPLIERS.get(highway, 1)
        lengths[edge_id] = edge["length_m"]
        priorities[edge_id] = lengths[edge_id] * multiplier
        if multiplier > 1:
            arterials.add(edge_id)
    return lengths, priorities, arterials


def generate_corridors(graph, endpoints, lengths, count, min_m, max_m, rng):
    """Sample distinct ordered A/B pairs and keep paths within shared length limits."""
    if len(endpoints) < 2:
        raise ValueError("Each generator needs at least two eligible endpoint nodes")
    seen, routes = set(), []
    possible_pairs = len(endpoints) * (len(endpoints) - 1)
    for _ in range(50 * count):
        if len(seen) == possible_pairs:
            break
        start, end = rng.sample(endpoints, 2)
        if (start, end) in seen:
            continue
        seen.add((start, end))
        _, nodes = nx.bidirectional_dijkstra(graph, start, end, weight="cost")
        edges = route_edges(graph, nodes)
        distance = math.fsum(lengths[edge] for edge in edges)
        if min_m <= distance <= max_m:
            routes.append({"query_id": f"od:{start}:{end}", "node_ids": nodes, "target_edge_ids": edges,
                           "distance_m": distance})
            if len(routes) == count:
                return routes
    raise ValueError(f"Generated {len(routes)} of {count} corridors within {min_m:g}–{max_m:g} m. "
                     "Reduce --pool-size or widen the route length limits.")


def measure(routes, lengths, priorities, arterials, total_arterial_m):
    visits = Counter(edge for route in routes for edge in route["target_edge_ids"])
    covered = set(visits)
    unique_m = weighted_value(covered, lengths)
    arterial_m = weighted_value(covered & arterials, lengths)
    redundant_m = math.fsum(lengths[edge] * (count - 1) for edge, count in visits.items())
    traversed_m = unique_m + redundant_m
    return {
        "calls_used": len(routes),
        "unique_km": unique_m / 1000,
        "arterial_coverage_pct": 100 * arterial_m / total_arterial_m if total_arterial_m else 0.,
        "km_per_call": unique_m / (1000 * len(routes)) if routes else 0.,
        "redundant_km": redundant_m / 1000,
        "redundant_pct": 100 * redundant_m / traversed_m if traversed_m else 0.,
        "traversed_km": traversed_m / 1000,
        "selected_mean_route_km": traversed_m / (1000 * len(routes)) if routes else 0.,
        "weighted_km": weighted_value(covered, priorities) / 1000,
    }


def run_benchmark(network, budgets, seeds, pool_size, min_m, max_m, *, waypoints=False, configured=None):
    budgets, seeds = sorted(set(budgets)), sorted(set(seeds))
    if not budgets or budgets[0] < 0 or not seeds:
        raise ValueError("Supply nonnegative call budgets and at least one seed")
    if pool_size < 1:
        raise ValueError("Pool size must be positive")
    if not all(map(math.isfinite, (min_m, max_m))) or not 0 < min_m <= max_m:
        raise ValueError("Route length limits must be finite, positive, and in ascending order")

    lengths, priorities, arterials = edge_priorities(network)
    total_arterial_m = weighted_value(arterials, lengths)
    eligible_edges = sorted(edge for edge, location in network.edge_index.items()
                            if network.graph.edges[location].get("routing_allowed", True))
    if not eligible_edges:
        raise ValueError("The graph must have routable edges")
    graph = routing_projection(network, PATH_WEIGHT)
    core = max(nx.strongly_connected_components(graph), key=lambda group: (len(group), -min(group)))
    graph = graph.subgraph(core).copy()
    arterial_nodes = set()
    for edge in arterials.intersection(eligible_edges):
        u, v, _ = network.edge_index[edge]
        if u in core and v in core:
            arterial_nodes.update((u, v))
    endpoint_pools = {"uniform_endpoints": sorted(core), "arterial_endpoints": sorted(arterial_nodes)}

    def pool_metrics(edges, size, mean_m, rerouted=0, edge_lengths=lengths, arterial_ids=arterials):
        return {"pool_size": size, "pool_unique_km": weighted_value(edges, edge_lengths) / 1000,
                "pool_arterial_coverage_pct": (100 * weighted_value(edges & arterial_ids, edge_lengths) / total_arterial_m
                                               if total_arterial_m else 0.),
                "pool_mean_query_km": mean_m / 1000, "pool_rerouted_count": rerouted}

    single_info = pool_metrics(set(eligible_edges), len(eligible_edges), fmean(lengths[e] for e in eligible_edges))
    rows = []

    def record(seed, pool, strategy, order, info, metric_edges=(lengths, priorities, arterials), limit=None):
        for budget in budgets:
            if limit is not None and budget > limit:
                continue
            metrics = measure(order[:budget], *metric_edges, total_arterial_m)
            rows.append({"seed": seed, "budget_calls": budget, "pool": pool, "strategy": strategy,
                         **metrics, **info})

    def greedy_order(routes, weights, budget):
        # With unit costs and positive edge weights, each greedy prefix is its smaller-budget result.
        costs = dict.fromkeys((route["query_id"] for route in routes), 1)
        return choose_routes(routes, weights, costs, budget)[0]

    def compare_generated(seed, pool, routes, permutation):
        info = pool_metrics(coverage(routes), len(routes), fmean(route["distance_m"] for route in routes),
                            sum(route.get("rerouted", False) for route in routes))
        record(seed, pool, "random_corridor", [routes[i] for i in permutation], info)
        greedy = greedy_order(routes, priorities, budgets[-1])
        record(seed, pool, "greedy_corridor", greedy, info)
        return greedy, info

    for seed in seeds:
        singles = random.Random(f"{seed}:edges").sample(eligible_edges, min(budgets[-1], len(eligible_edges)))
        record(seed, "single_edges", "naive_single_edge",
               [{"target_edge_ids": [edge]} for edge in singles], single_info)
        permutation = random.Random(f"{seed}:selection").sample(range(pool_size), pool_size)
        for pool, endpoints in endpoint_pools.items():
            routes = generate_corridors(graph, endpoints, lengths, pool_size, min_m, max_m,
                                        random.Random(f"{seed}:endpoints"))
            direct_greedy, _ = compare_generated(seed, pool, routes, permutation)
            if waypoints:
                rng = random.Random(f"{seed}:waypoints")
                variants = [generate_waypoint_variant(graph, route, lengths, min_m, max_m, rng) for route in routes]
                waypoint_pool = pool.replace("_endpoints", "_waypoints")
                _, info = compare_generated(seed, waypoint_pool, variants, permutation)
                variants_by_id = {route["query_id"]: route for route in variants}
                fixed_order = [variants_by_id[route["query_id"]] for route in direct_greedy]
                record(seed, waypoint_pool, FIXED_PAIR_STRATEGY, fixed_order, info)

    if configured is not None:
        count = len(configured)
        halves = {2 * edge + side: length / 2 for edge, length in lengths.items() for side in (0, 1)}
        half_priorities = {half: priorities[half // 2] / 2 for half in halves}
        half_arterials = {half for half in halves if half // 2 in arterials}
        metric_edges = (halves, half_priorities, half_arterials)
        info = pool_metrics(coverage(configured), count, fmean(route["distance_m"] for route in configured),
                            edge_lengths=halves, arterial_ids=half_arterials)
        greedy = greedy_order(configured, half_priorities, min(count, budgets[-1]))
        for seed in seeds:
            random_order = random.Random(f"{seed}:configured").sample(configured, count)
            for strategy, order in (("configured_order", configured), ("random_corridor", random_order),
                                    ("greedy_corridor", greedy)):
                record(seed, "configured_corridors", strategy, order, info, metric_edges, limit=count)

    target = {"edges": len(lengths), "km": math.fsum(lengths.values()) / 1000,
              "arterial_km": total_arterial_m / 1000, "routing_nodes": len(core),
              "arterial_endpoint_nodes": len(arterial_nodes)}
    return rows, target


def group_results(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["pool"], row["strategy"], row["budget_calls"]][row["seed"]] = row
    return groups


def write_plots(directory, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    budgets = sorted({row["budget_calls"] for row in rows})
    groups = group_results(rows)
    active = {(pool, strategy) for pool, strategy, _ in groups}
    zero_waypoint_pools = {"single_edges", "uniform_endpoints", "arterial_endpoints"}
    sections = [
        ("Original experiments", [key for key in COMPARISONS if key in active and key[0] in zero_waypoint_pools]),
        ("Multi-waypoint experiments", [key for key in COMPARISONS if key in active and key[0] not in zero_waypoint_pools]),
    ]
    sections = [(title, keys) for title, keys in sections if keys]
    for filename, title, panels in (
        ("coverage_by_budget.png", "Expected directed graph coverage",
         (("unique_km", "Unique coverage (km)"), ("arterial_coverage_pct", "Arterial coverage (%)"))),
        ("efficiency_by_budget.png", "Expected coverage efficiency and overlap",
         (("km_per_call", "Unique km per call used"), ("redundant_pct", "Redundant traversal (%)"))),
    ):
        fig = plt.figure(figsize=(12, 4.6 * len(sections)), layout="constrained")
        subfigures = fig.subfigures(len(sections), 1, squeeze=False)
        for (section, keys), (subfig,) in zip(sections, subfigures):
            subfig.suptitle(section, fontsize=12)
            grid = subfig.add_gridspec(2, 2, height_ratios=(1, .18))
            for col, (metric, label) in enumerate(panels):
                ax = subfig.add_subplot(grid[0, col])
                for pool, strategy in keys:
                    available = [budget for budget in budgets if (pool, strategy, budget) in groups]
                    samples = [[row[metric] for row in groups[pool, strategy, budget].values()] for budget in available]
                    style = "s--" if pool == "configured_corridors" else "o-"
                    line, = ax.plot(available, [fmean(values) for values in samples], style,
                                    label=COMPARISONS[pool, strategy])
                    ax.fill_between(available, [min(values) for values in samples], [max(values) for values in samples],
                                    color=line.get_color(), alpha=.10)
                upper = max(row[metric] for row in rows) * 1.07 or 1.
                ax.set(xlabel="Hypothetical call budget", ylabel=label, xticks=budgets,
                       xlim=(budgets[0] - 1, budgets[-1] + 1), ylim=(0, upper))
                ax.grid(alpha=.25)
            legend = subfig.add_subplot(grid[1, :])
            legend.axis("off")
            legend.legend(*ax.get_legend_handles_labels(), loc="center", ncol=3, frameon=False)
        fig.suptitle(title)
        fig.savefig(directory / filename, dpi=150)
        plt.close(fig)


def write_report(path, network, rows, target, pool_size, min_m, max_m, configured_info=None):
    budgets = sorted({row["budget_calls"] for row in rows})
    seeds = sorted({row["seed"] for row in rows})
    groups = group_results(rows)
    report_budgets = [budget for budget in budgets if budget in COMMON_BUDGETS] or budgets
    lines = [
        "# Greater Beirut spatial coverage benchmark", "",
        "This offline experiment measures **expected graph coverage** from static routes. Actual traffic coverage "
        "would require matching provider-returned, traffic-annotated geometry to the graph. The experiment "
        "simulated one call per directed edge or A-to-B corridor and made zero provider requests. The budget "
        "represents a virtual query allowance. Provider routing, traffic availability, and billing are unmeasured.", "",
        "## Method", "",
        "Run with `python -m traffic_sensing.spatial_coverage_benchmark`.", "",
        f"Graph snapshot `{network.source_path.name}`, SHA-256 `{network.source_sha256}`. The target is the entire "
        f"exported graph ({target['edges']:,} directed edges, {target['km']:.2f} km total, "
        f"{target['arterial_km']:.2f} arterial km). The snapshot supplies each edge's `length_m`. Opposing and "
        "parallel directed edge IDs remain distinct. Each covered ID contributes its length once.", "",
        "The greedy weight is edge length times 4 for motorway or trunk, 3 for primary, 2 for secondary, "
        "and 1 otherwise. Links inherit the corresponding road class. The arterial percentage uses the "
        "unweighted length of all motorway, trunk, primary, secondary and corresponding link edges as its denominator.", "",
        f"Budgets were {', '.join(map(str, budgets))} calls. Seeds were {', '.join(map(str, seeds))}. "
        "The single-edge baseline uniformly samples routable directed edges without replacement. Each seed "
        f"generates {pool_size} distinct ordered A-to-B pairs per corridor pool. The uniform generator samples "
        f"from the {target['routing_nodes']:,} nodes in the largest strongly connected routing component. "
        f"The arterial generator samples from the {target['arterial_endpoint_nodes']:,} nodes touching a routable "
        "arterial edge with both ends in that component.", "",
        "Both generators use the same shortest-free-flow-time routing, fastest parallel edge per node pair "
        "(ties resolve to the lowest edge ID), "
        f"{min_m / 1000:g}–{max_m / 1000:g} km path-length limits, and two graph-node endpoints. The original "
        "experiments use zero intermediate waypoints. The whole graph stays in the coverage denominator. Per seed, "
        "random selection uses the same shuffled candidate indices across generated pools. Greedy selection repeatedly takes the largest "
        "uncovered weighted length and stops at zero marginal gain. The same selection order supplies each "
        "strategy's budget prefixes. Calls used can fall below the allowance when the pool or positive gains "
        "are exhausted. Greedy is a heuristic.", "",
        "Unique km per call divides by calls used. Redundant km is total traversed km minus unique km. "
        "Selected mean route length divides total traversed km by calls used. "
        "Redundant percentage divides redundant km by total traversed km. Ratios with zero denominator "
        "are reported as zero. Plot lines show seed means and bands show the minimum and maximum seed results.", "",
    ]
    if any(pool.endswith("_waypoints") for pool, _, _ in groups):
        lines.extend([
            "Each generated multi-waypoint candidate keeps the corresponding direct candidate's ordered A-to-B endpoints. "
            f"The generator tries up to two seeded off-path guide nodes within {GUIDE_RADIUS_M} m of directed graph travel "
            "from the direct route's midpoint edge tail and uses at most one off-path guide. It joins "
            "shortest-free-flow-time paths through a guide only "
            "when the resulting path has no repeated nodes and meets the shared length limits. Otherwise the direct path "
            f"supplies the candidate. Each candidate has {INTERMEDIATE_WAYPOINTS} intermediate checkpoints in strictly "
            "increasing path order, including the guide when accepted. The other stops lie along the routed path and do not "
            "independently induce a detour. The CSV records how many candidates changed routes.", "",
            "For the isolated rerouting comparison, greedy runs once on direct routes. Each budget uses the same "
            "selected A-to-B pairs in the same order on both variants. Random selection also keeps pairs fixed "
            "through its shared permutation. The combined comparison runs greedy independently on both pools, "
            "so changing the generator can change which pairs greedy selects. Both comparisons allow route length to vary.", "",
        ])
    if configured_info is not None:
        checkpoint_counts = ", ".join(f"{count} with {waypoints} intermediate waypoints"
                                      for waypoints, count in sorted(configured_info["waypoint_counts"].items()))
        capacity = sum(configured_info["waypoint_counts"].values())
        identity = ("The graph hash matches after normalizing checkout line endings from CRLF to LF."
                    if configured_info["normalized_line_endings"] else "The graph hash matches the saved configuration.")
        lines.extend([
            f"Production candidates come from `{configured_info['filename']}` ({checkpoint_counts}, "
            f"{configured_info['legs']} legs). {identity} Each stored leg was checked for directed continuity and for "
            "matching the next checkpoint in the configured sequence. Shared checkpoint edges are stitched once. "
            "Outer checkpoints sit at edge midpoints, so each query counts half of its first and last directed edges. "
            "The two halves are tracked independently to deduplicate overlap while preserving the actual graph lengths. "
            f"The production pool is evaluated in file order and under random and greedy selection through its {capacity}-call "
            "capacity. It is a fixed, curated reference with different endpoint placement, checkpoint counts, "
            "length constraints and pool size. The generated pairs provide the controlled waypoint comparison.", "",
        ])
    lines.extend(["## Mean results", ""])
    metrics = ("calls_used", "unique_km", "arterial_coverage_pct", "km_per_call", "selected_mean_route_km",
               "traversed_km", "redundant_km", "redundant_pct")
    report_labels = {**COMPARISONS,
                     ("uniform_waypoints", FIXED_PAIR_STRATEGY): "Waypoints on direct greedy pairs · uniform",
                     ("arterial_waypoints", FIXED_PAIR_STRATEGY): "Waypoints on direct greedy pairs · arterial"}
    for budget in sorted({*report_budgets, budgets[-1]}):
        lines.extend([f"### {budget} hypothetical calls", "",
                      "| Strategy | Calls used | Unique km | Arterial % | Unique km/call | Mean selected route km | "
                      "Traversed km | Repeated km | Repeated % |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for key, label in report_labels.items():
            if (*key, budget) in groups:
                values = [f"{fmean(row[metric] for row in groups[(*key, budget)].values()):.2f}" for metric in metrics]
                lines.append(f"| {label} | {' | '.join(values)} |")
        lines.append("")

    lines.extend(["## Paired effects at common budgets", "",
                  "Each row averages the changes from the same seeds. Δ unique km equals Δ traversed km minus "
                  "Δ repeated km before rounding. Ranges show the smallest and largest paired seed effects. "
                  "Positive seeds count gains in unique km and use a 1 mm tolerance for ties.", ""])
    for title, contrasts in (
        ("Greedy selection within the same pool", [
            (label, (pool, "random_corridor"), (pool, "greedy_corridor")) for pool, label in (
                ("uniform_endpoints", "Uniform endpoints"), ("arterial_endpoints", "Arterial endpoints"),
                ("uniform_waypoints", "Uniform + waypoints"), ("arterial_waypoints", "Arterial + waypoints"),
                ("configured_corridors", "Production pool"))]),
        ("Arterial endpoint bias with the same selector", [
            (f"{label}, {kind}", (f"uniform_{suffix}", strategy), (f"arterial_{suffix}", strategy))
            for suffix, kind in (("endpoints", "direct"), ("waypoints", "multi-waypoint"))
            for strategy, label in (("random_corridor", "Random"), ("greedy_corridor", "Greedy"))]),
        ("Isolated rerouting on the same selected endpoint pairs", [
            (f"{label}, {bias} endpoints", (f"{bias}_endpoints", before), (f"{bias}_waypoints", after))
            for bias in ("uniform", "arterial")
            for before, after, label in (("random_corridor", "random_corridor", "Random pairs"),
                                         ("greedy_corridor", FIXED_PAIR_STRATEGY, "Direct greedy pairs"))]),
        ("Combined generator-and-selection effect with greedy reselection", [
            (f"{bias.capitalize()} endpoints", (f"{bias}_endpoints", "greedy_corridor"),
             (f"{bias}_waypoints", "greedy_corridor")) for bias in ("uniform", "arterial")]),
    ):
        comparison_rows = []
        for label, before, after in contrasts:
            for budget in report_budgets:
                if (*before, budget) not in groups or (*after, budget) not in groups:
                    continue
                a, b = groups[(*before, budget)], groups[(*after, budget)]
                metrics = ("traversed_km", "redundant_km", "unique_km", "arterial_coverage_pct")
                deltas = [[b[seed][metric] - a[seed][metric] for seed in seeds] for metric in metrics]
                means = " | ".join(f"{fmean(values):+.2f}" for values in deltas)
                unique = deltas[2]
                bounds = [f"{min(values):+.2f} to {max(values):+.2f}" for values in deltas[2:]]
                positive = sum(value > 1e-6 for value in unique)
                comparison_rows.append(f"| {label} | {budget} | {means} | {' | '.join(bounds)} | {positive}/{len(seeds)} |")
        if comparison_rows:
            lines.extend([f"### {title}", "", "| Comparison | Calls | Δ traversed km | Δ repeated km | Δ unique km | "
                          "Δ arterial pp | Unique km range | Arterial pp range | Positive seeds |",
                          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", *comparison_rows, ""])
    lines.extend(["", "The pool ceilings measure the union of every candidate in each pool before selection.", "",
                  "| Candidate pool | Mean route km | Mean ceiling km | Mean arterial ceiling % | Mean candidates rerouted |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for pool in dict.fromkeys(pool for pool, strategy, _ in groups if strategy == "random_corridor"):
        budget = max(b for p, s, b in groups if (p, s) == (pool, "random_corridor"))
        candidates = groups[pool, "random_corridor", budget].values()
        values = [f"{fmean(row[metric] for row in candidates):.2f}"
                  for metric in ("pool_mean_query_km", "pool_unique_km", "pool_arterial_coverage_pct", "pool_rerouted_count")]
        lines.append(f"| {pool.replace('_', ' ').capitalize()} | {' | '.join(values)} |")
    lines.extend(["", "[Per-seed CSV](coverage_by_budget.csv) · [Coverage plot](coverage_by_budget.png) · "
                  "[Efficiency plot](efficiency_by_budget.png)", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--budgets", type=int, nargs="+", default=DEFAULT_BUDGETS)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--pool-size", type=int, default=400)
    parser.add_argument("--min-route-km", type=float, default=3.5)
    parser.add_argument("--max-route-km", type=float, default=16.)
    parser.add_argument("--corridors-config", type=Path, help="Saved production-style configuration for this graph")
    parser.add_argument("--zero-waypoint-only", action="store_true", help="Run the original experiments alone")
    args = parser.parse_args()
    min_m, max_m = args.min_route_km * 1000, args.max_route_km * 1000
    config_path = args.corridors_config
    if config_path is None and args.graph.resolve() == DEFAULT_GRAPH.resolve():
        config_path = DEFAULT_CORRIDORS
    try:
        network = load_road_graph(args.graph)
        configured, config_info = (load_configured_corridors(config_path, network)
                                   if config_path is not None and not args.zero_waypoint_only else (None, None))
        rows, target = run_benchmark(network, args.budgets, args.seeds, args.pool_size, min_m, max_m,
                                     waypoints=not args.zero_waypoint_only, configured=configured)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "coverage_by_budget.csv", rows[0], rows)
    write_plots(args.output, rows)
    write_report(args.output / "report.md", network, rows, target, args.pool_size, min_m, max_m, config_info)
    print(f"Wrote {len(rows)} offline benchmark rows and comparison artifacts to {args.output}")


if __name__ == "__main__":
    main()
