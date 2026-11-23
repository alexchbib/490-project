"""Benchmark fixed/age-based refresh on the real graph. --demo uses synthetic traffic."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random

from .graph_replay import content_hash, replay, validate_dataset
from .optimize_routes import choose_routes, load_pool
from .region import DEFAULT_REGION, load_region
from .road_graph import DEFAULT_GRAPH, load_road_graph
from .route_candidates import write_csv
from .evaluation_exports import export_evaluation
from .monitoring_evaluation import reference_changes


def demo_dataset(network, region, pool, weights, action_count=8, seed=42, days=1, rounds_per_day=24, random_trials=0):
    if type(action_count) is not int or not 1 <= action_count <= 30:
        raise ValueError("Demo action count must be between 1 and 30")
    costs = {row["query_id"]: 1 for row in pool["queries"]}
    routes, _ = choose_routes(pool["queries"], weights, costs, action_count)
    pools = {"optimized": [row["query_id"] for row in routes]}
    for trial in range(random_trials):
        arbitrary = random.Random(seed + trial).sample(pool["queries"], min(action_count, len(pool["queries"])))
        pools[f"arbitrary_{seed + trial}"] = [row["query_id"] for row in arbitrary]
        existing = {row["query_id"] for row in routes}
        routes.extend(row for row in arbitrary if row["query_id"] not in existing)
    actions = [{"query_id": row["query_id"], "kind": "route", "backend": "synthetic_route_fixture",
                "origin_node": row["origin_node"], "destination_node": row["destination_node"],
                "expected_edge_ids": row["expected_edge_ids"], "cost_units": 1 if random_trials else (2 if index % 4 == 3 else 1)}
               for index, row in enumerate(routes)]
    study = sorted(set().union(*(set(row["expected_edge_ids"]) & set(weights) for row in actions)))
    if not study:
        raise ValueError("Demo action pool has no target roads")
    if type(days) is not int or not 1 <= days <= 60 or type(rounds_per_day) is not int or not 2 <= rounds_per_day <= 24:
        raise ValueError("Fixture requires 1–60 days and 2–24 rounds per day")
    start = datetime(2026, 11, 9, 6, tzinfo=timezone.utc)
    times = [start + timedelta(days=day, minutes=15 * step) for day in range(days) for step in range(rounds_per_day)]
    levels = {}
    for edge in study:
        rng = random.Random(f"{seed}:{edge}")
        value, series = rng.choice([1, 2, 3, 4]), []
        for _ in times:
            if rng.random() < .18:
                value = rng.choice([level for level in [1, 2, 3, 4] if level != value])
            series.append(value)
        levels[edge] = series

    def observation(edge, step, collected, available, end=1.):
        return {"edge_id": edge, "start_fraction": 0., "end_fraction": end,
                "raw_speed_level": levels[edge][step], "collected_at": collected.isoformat(),
                "available_at": available.isoformat(), "direction_evidence": "Synthetic fixture defines directed source categories"}

    responses, references = [], []
    for step, at in enumerate(times):
        for index, action in enumerate(actions):
            collected = at + timedelta(minutes=1)
            available = at + timedelta(minutes=32 if (step + index) % 9 == 0 else 2)
            failed = (step + index) % 13 == 0
            included = sorted(set(action["expected_edge_ids"]) & set(weights))
            included = [edge for edge in included if (edge + step + index) % 7 != 0]
            if (step + index) % 11 == 0:
                bonus = next((edge for edge in study if edge not in action["expected_edge_ids"]), None)
                if bonus is not None:
                    included.append(bonus)
            partial = .5 if (step + index) % 5 == 0 else 1.
            rows = [] if failed else [observation(edge, step, collected, available, partial) for edge in included]
            responses.append({"query_id": action["query_id"], "requested_at": at.isoformat(),
                "available_at": available.isoformat(), "status": "FAILED" if failed else "SUCCEEDED",
                "reported_cost_units": None if (step + index) % 17 == 0 else action["cost_units"], "observations": rows})
        checkpoint = at + timedelta(minutes=5)
        supported = [] if step == 12 else [edge for edge in study if not (step % 6 == 0 and edge % 4 == 0)]
        references.append({"at": checkpoint.isoformat(), "observations": [observation(edge, step, checkpoint,
                            checkpoint + timedelta(minutes=1)) for edge in supported]})
    return {"schema_version": 1, "data_mode": "synthetic_fixture", "graph_version": network.graph_version,
        "region_version": "region-" + content_hash(region), "query_version": pool["query_version"],
        "cost_unit": "synthetic_attempt_units", "decision_times": [at.isoformat() for at in times],
        "pools": pools,
        "actions": actions, "responses": responses, "reference_checkpoints": references,
        "reference_acquisition_expense": {"usd": 0, "note": "Generated synthetic fixture; no provider acquisition"},
        "fixture": {"seed": seed, "study_edge_count": len(study), "weather_used": False, "days": days,
                    "note": "Real OSM graph and selected paths; synthetic traffic, timing, failures, coverage and costs. "
                            "Categories are constant within each 15-minute fixture round. No learned model or measured Beirut result."}}


def export_replay(dataset, results, directory, plot=True):
    directory = Path(directory)
    rows = [result["summary"] for result in results]
    metrics = [row for result in results for row in result["metrics"]]
    events = [row for result in results for row in result["events"]]
    report = {"schema_version": 1, "dataset_version": dataset["dataset_version"],
        "graph_version": dataset["raw"]["graph_version"], "region_version": dataset["raw"]["region_version"],
        "query_version": dataset["raw"].get("query_version"), "data_mode": dataset["raw"]["data_mode"],
        "cost_unit": dataset["raw"]["cost_unit"], "budget_scope": "total upfront reservations over this replay horizon, paced across decisions",
        "fixed_target_directed_edges": len(dataset["weights"]) if dataset.get("observation_unit", "directed_edge") == "directed_edge" else None,
        "fixed_target_sections": len(dataset["weights"]) if dataset.get("observation_unit") == "road_section" else None,
        "observation_unit": dataset.get("observation_unit", "directed_edge"), "target_length_m": sum(dataset["weights"].values()),
        "reference_acquisition_expense": dataset["raw"].get("reference_acquisition_expense"),
        "results": rows, "provider_requests": 0, "learned_refresh_model_used": False,
        "limitations": ["Synthetic mode evaluates scheduling mechanics, not measured Beirut traffic or cost savings.",
            "Each policy receives only selected responses after availability. Hidden reference is evaluation-only.",
            "Partial ranges and conflicting categories remain explicit; expected paths are never fabricated observations.",
            "Reference gaps are not interpolated. Conditional results apply only to observed reference portions.",
            "Whole-target unknown-or-disagree bounds count unknown cache as unavailable and bound known cache without reference.",
            "Costs are additive per attempted action with no refunds; failed/missing/pending attempts retain reservations.",
            "Tile corridors must be represented by deduplicated actual acquisition actions, not one assumed request per route.",
            "Reference acquisition expense is separate from virtual policy spending; weather is absent in this baseline experiment.",
            "This is fixed/age-based replay, not ML validation or proof of an optimal budget. Cold start is included."]}
    (directory / "report.json").write_text(json.dumps(report, indent=2))
    write_csv(directory / "summary.csv", list(rows[0]), [{**row, "attempt_status_counts": json.dumps(row["attempt_status_counts"])} for row in rows])
    write_csv(directory / "checkpoint_metrics.csv", list(metrics[0]), metrics)
    event_fields = ["policy", "budget_units", "query_id", "requested_at", "reserved_units", "cumulative_reserved_units",
                    "earned_units", "status", "reported_cost_units", "returned_fragments", "available_at", "selection_reason"]
    write_csv(directory / "query_log.csv", event_fields, events)
    (directory / "final_caches.json").write_text(json.dumps({f"{result['summary']['policy']}:{result['summary']['budget_units']}":
                                                            result["final_cache"] for result in results}, separators=(",", ":")))
    if plot:
        draw_replay(report, directory / "budget_tradeoff.png")
    export_evaluation(dataset, results, directory, plot)
    return report


def draw_replay(report, path):
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/traffic-sensing-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    for policy, color in (("fixed_rotation", "#44688d"), ("oldest_first", "#25916b")):
        rows = [row for row in report["results"] if row["policy"] == policy]
        budgets = [row["budget_units"] for row in rows]
        label = policy.replace("_", " ")
        axes[0].plot(budgets, [100 * row["reference_conditioned_unknown_or_disagree_fraction"]
            if row["reference_conditioned_unknown_or_disagree_fraction"] is not None else float("nan") for row in rows], "o-", color=color, label=label)
        lower = [100 * row["mean_whole_target_unknown_or_disagree_lower_fraction"] for row in rows]
        upper = [100 * row["mean_whole_target_unknown_or_disagree_upper_fraction"] for row in rows]
        axes[1].plot(budgets, lower, "o-", color=color, label=label + " lower bound")
        axes[1].fill_between(budgets, lower, upper, color=color, alpha=.15)
        axes[2].plot(budgets, [row["reserved_units"] for row in rows], "o-", color=color, label=label)
    axes[0].set(ylabel="Unknown or disagreeing source length (%)", ylim=(0, 100), title="Only reference-supported portions\nSubset result; no citywide accuracy claim")
    axes[1].set(ylabel="Whole-target unknown-or-disagree bounds (%)", ylim=(0, 100), title="Full exported target stays in denominator\nShading: uncertainty from reference gaps")
    maximum = max(row["budget_units"] for row in report["results"])
    axes[2].plot([0, maximum], [0, maximum], "--", color="#888888", label="allowed maximum")
    axes[2].set(ylabel="Units reserved by attempted actions", title="Failures and missing responses still cost\nEach policy has an independent allowance")
    for axis in axes:
        axis.set_xlabel("Allowed " + report["cost_unit"] + " over replay horizon")
        axis.grid(alpha=.2)
        axis.legend(fontsize=7)
    figure.suptitle(("SYNTHETIC TRAFFIC FIXTURE on real Beirut graph" if report["data_mode"] == "synthetic_fixture" else "Recorded reviewed observations — reference coverage limits apply")
                   + "\nFixed rotation versus oldest first; no learned refresh model", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, .9))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Generate clearly labeled synthetic responses on selected real-graph routes")
    mode.add_argument("--dataset", type=Path, help="Versioned replay event JSON; not an unmatched capture or matches file")
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--region", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--candidates", type=Path, default=Path("outputs/expanded_route_candidates/candidates.json"))
    parser.add_argument("--demo-actions", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budgets", type=int, nargs="+", default=[0, 8, 16, 32, 64])
    parser.add_argument("--output", type=Path, default=Path("outputs/graph_replay_demo"))
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--expenses", type=Path, help="Reconciled expenses.json; dataset responses must link expense_id")
    parser.add_argument("--freshness-minutes", type=float, default=30)
    parser.add_argument("--maximum-reference-gap-minutes", type=float, default=60)
    args = parser.parse_args()
    if args.output.exists() or any(budget < 0 for budget in args.budgets):
        parser.error("Choose a new output directory and nonnegative integer allowances")
    try:
        network, region = load_road_graph(args.graph), load_region(args.region)
        if args.demo:
            pool, weights = load_pool(args.candidates, network, region)
            raw = demo_dataset(network, region, pool, weights, args.demo_actions, args.seed)
        else:
            raw = json.loads(args.dataset.read_text())
        if args.expenses:
            if args.demo or "expense_manifest" in raw:
                raise ValueError("Use one explicit expense manifest with recorded data only")
            raw["expense_manifest"] = json.loads(args.expenses.read_text())
        dataset = validate_dataset(network, region, raw)
        changes = reference_changes(dataset, args.maximum_reference_gap_minutes)
        print(f"Mode: {raw['data_mode']}; {len(dataset['weights'])} target edges; {len(dataset['actions'])} actions. No collection.", flush=True)
        results = []
        for budget in sorted(set(args.budgets)):
            for policy in ("fixed_rotation", "oldest_first"):
                result = replay(dataset, budget, policy, freshness_minutes=args.freshness_minutes,
                                maximum_reference_gap_minutes=args.maximum_reference_gap_minutes, change_reference=changes)
                results.append(result)
                print(f"{policy}, allowance {budget}: reserved {result['summary']['reserved_units']}; "
                      f"{result['summary']['attempts']} attempts", flush=True)
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "input_dataset.json").write_text(json.dumps(raw, separators=(",", ":")))
        export_replay(dataset, results, args.output, not args.no_plot)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        parser.exit(1, f"Graph replay failed: {error}\n")
    print(f"Files: {args.output.resolve()}. No provider requests, training or live-map changes.")


if __name__ == "__main__":
    main()
