"""Finish B10–B15's offline experiment. Synthetic demo or explicitly reviewed reference data."""
import argparse
import json
from pathlib import Path

from joblib import load

from .graph_features import LOCAL
from .graph_model import RefreshPriorities
from .graph_replay import replay, utc, validate_dataset
from .optimize_routes import load_pool
from .prepare_graph import prepare, shared_weather
from .region import DEFAULT_REGION, load_region
from .replay_graph import demo_dataset
from .road_graph import DEFAULT_GRAPH, load_road_graph
from .route_candidates import write_csv
from .train_collected import chronological_masks
from .train_graph import heldout_metrics, train
from .cost_accounting import money
from .evaluation_exports import export_evaluation
from .monitoring_evaluation import reference_changes


def phase_dataset(dataset, first, last=None, pool=None):
    decisions = [at for at in dataset["decisions"] if at >= first and (last is None or at < last)]
    checkpoints = {at: rows for at, rows in dataset["checkpoints"].items() if at >= first and (last is None or at < last)}
    actions = [row for row in dataset["actions"] if pool is None or row["query_id"] in pool]
    ids = {row["query_id"] for row in actions}
    if not decisions or not checkpoints or not actions:
        raise ValueError("Study phases and endpoint pools must be nonempty")
    return dict(dataset, decisions=decisions, checkpoints=checkpoints, actions=actions,
                responses={key: row for key, row in dataset["responses"].items() if key[0] in decisions and key[1] in ids},
                shared_expense_ids=[row["expense_id"] for row in (dataset.get("expense_manifest") or {}).get("expenses", [])
                    if row["expense_id"] in dataset.get("shared_expense_ids", []) and utc(row["incurred_at"]) >= first
                    and (last is None or utc(row["incurred_at"]) < last)])


def choose_operating_point(rows, maximum_unknown=.1, maximum_reference_error=.2,
                           minimum_fresh_fraction=0., require_reconciled_cost=False):
    feasible = [row for row in rows if row.get("phase") == "validation" and row["policy"] == "learned" and row["pool"] == "optimized"
                and row["mean_policy_unknown_fraction"] <= maximum_unknown
                and row["reference_conditioned_unknown_or_disagree_fraction"] is not None
                and row["reference_conditioned_unknown_or_disagree_fraction"] <= maximum_reference_error
                and row.get("mean_fresh_target_fraction", 0.) >= minimum_fresh_fraction
                and (not require_reconciled_cost or row.get("expense_reconciliation_complete") is True
                     and row.get("reconciled_selected_gross_usd") is not None)]
    use_usd = bool(feasible) and all(row.get("reconciled_selected_gross_usd") is not None for row in feasible)
    best = min(feasible, key=lambda row: (money(row["reconciled_selected_gross_usd"]) if use_usd else row["allowance_per_day_equivalent"],
                                          row["allowance_per_day_equivalent"]), default=None)
    return {"selected_allowance_per_day_equivalent": best["allowance_per_day_equivalent"] if best else None,
            "maximum_unknown": maximum_unknown, "maximum_reference_error": maximum_reference_error,
            "minimum_fresh_fraction": minimum_fresh_fraction, "require_reconciled_cost": require_reconciled_cost,
            "selection_basis": "reconciled_counterfactual_gross_USD" if use_usd else "resource_allowance; USD not established",
            "selected_gross_usd": best.get("reconciled_selected_gross_usd") if best else None,
            "status": "feasible_on_validation" if best else "no_tested_allowance_meets_validation_requirements",
            "note": "Illustrative declared quality requirements; not a professor-assigned budget. Selected using validation only."}


def inventory(captures=Path("outputs/captures")):
    runs, days, weather = {}, set(), 0
    for path in sorted(Path(captures).glob("*.metadata.json")):
        meta = json.loads(path.read_text())
        identifier = meta.get("run_id") or path.name
        runs[identifier] = meta
        if meta.get("status") == "SUCCEEDED":
            if meta.get("actor", "").startswith("epctex"):
                weather += 1
            elif meta.get("input", {}).get("seconds") == -1 and meta.get("request_started_at"):
                days.add(str(utc(meta["request_started_at"]).astimezone(LOCAL).date()))
    usages = [row["reported_usage_usd"] for row in runs.values() if row.get("reported_usage_usd") is not None]
    return {"saved_attempts": len(runs), "traffic_local_dates": sorted(days), "successful_weather_captures": weather,
        "known_preliminary_usage_usd": sum(usages), "attempts_without_reported_usage": len(runs) - len(usages),
        "source_direction": "not_verified", "source_ml_retention_permission": "not_verified",
        "real_reference_ready": False, "note": "Sidecar inventory only. Repeated independent reference and direction/source review remain required."}


def reference_plan(region):
    from .collect_region import build_plan
    # Reuse the existing geographically spread discovery subset. Its illustrative
    # temporary cap is not exported as a price or authorization to collect.
    template = build_plan(region, max_tiles=100, max_total_charge_usd="1")
    patches = [{"patch_id": row["patch_id"], "actor_input": row["actor_input"], "tile_units": row["tile_units"]}
               for row in template["requests"]]
    return {"status": "proposal_not_executed", "scope": "fixed geographically spread subset, not full-city reference",
        "days": 14, "traffic_times_beirut": ["08:00", "08:30", "09:00", "16:00", "16:30", "17:00"],
        "shared_weather_times_beirut": ["07:55", "15:55"], "patches": patches,
        "traffic_rounds": 84, "planned_fetched_tile_units": 84 * template["planned_tile_units"],
        "weather_location_requests": 28, "total_charge_cap_usd": None,
        "estimated_bill_usd": None, "executed": False,
        "note": "Schedule is fixed independently of model predictions. Source/direction validation and an explicit total acquisition cap "
                "are required before collection. Weather availability is checked, never assumed from scheduled time. "
                "Pilot prices, failures and overhead must be measured before estimating the complete bill."}


def run_study(network, region, dataset, output, train_before, test_from, budgets=(0, 2, 4, 8, 16),
              weather=(), maximum_unknown=.1, maximum_reference_error=.2, cells_per_edge=1, plot=True,
              freshness_minutes=30, maximum_reference_gap_minutes=60, minimum_fresh_fraction=0., require_reconciled_cost=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "input_dataset.json").write_text(json.dumps(dataset["raw"], separators=(",", ":")))
    frame, preparation = prepare(dataset, output / "features", cells_per_edge, weather)
    print(f"Prepared {len(frame)} reference-derived examples; training compact candidates...", flush=True)
    artifact, model_report = train(frame, preparation, train_before, test_from, output / "model", evaluate_test=False)
    print(f"Frozen model candidate: {artifact['candidate']} ({artifact['data_mode']}).", flush=True)
    pools = dataset["raw"].get("pools") or {"optimized": [row["query_id"] for row in dataset["actions"]]}
    if "optimized" not in pools or any(not ids or not set(ids) <= {a["query_id"] for a in dataset["actions"]} for ids in pools.values()):
        raise ValueError("Study requires valid predeclared endpoint pools including optimized")
    first, second = utc(train_before), utc(test_from)
    summaries, results = [], []
    operating = None
    for phase in ("validation", "test"):
        start, end = (first, second) if phase == "validation" else (second, None)
        if phase == "test":
            operating = choose_operating_point([row for row in summaries if row["phase"] == "validation"], maximum_unknown,
                                               maximum_reference_error, minimum_fresh_fraction, require_reconciled_cost)
            (output / "validation_operating_point.json").write_text(json.dumps(operating, indent=2))
            masks = chronological_masks(frame, train_before, test_from)
            baseline = load(output / "model/constant_baseline.joblib")
            model_report.update(heldout_metrics(artifact, baseline, frame.loc[masks["test"]]))
            (output / "model/metrics.json").write_text(json.dumps(model_report, indent=2))
        for name, ids in pools.items():
            subset = phase_dataset(dataset, start, end, set(ids))
            changes = reference_changes(subset, maximum_reference_gap_minutes)
            days = len({at.astimezone(LOCAL).date() for at in subset["decisions"]})
            for allowance in sorted(set(budgets)):
                for policy in ("fixed_rotation", "oldest_first", "learned"):
                    provider = RefreshPriorities(artifact, subset, weather) if policy == "learned" else None
                    result = replay(subset, allowance * days, policy, provider, freshness_minutes,
                                    maximum_reference_gap_minutes, changes)
                    result["summary"].update(phase=phase, pool=name, allowance_per_day_equivalent=allowance,
                                              sampled_days=days, model_candidate=artifact["candidate"] if policy == "learned" else None)
                    summaries.append(result["summary"])
                    results.append(result)
            print(f"Completed {phase} pool {name}; {days} sampled days.", flush=True)
    report = {"schema_version": 1, "graph_version": network.graph_version, "data_mode": dataset["raw"]["data_mode"],
        "observation_unit": dataset.get("observation_unit", "directed_edge"),
        "dataset_version": dataset["dataset_version"], "feature_preparation": preparation,
        "model": model_report, "cutoffs": {"train_before": train_before, "test_from": test_from},
        "budgets": list(budgets), "cost_unit": dataset["raw"]["cost_unit"], "operating_point": operating,
        "results": summaries, "real_capture_inventory": inventory(),
        "reference_acquisition_expense": dataset["raw"].get("reference_acquisition_expense"),
        "policy_settings": {"minimum_probability": .15, "maximum_age_minutes": 120, "oldest_sentinel": "first affordable decision each UTC hour, charged to same allowance"},
        "limitations": ["Synthetic results do not establish measured Beirut accuracy, weather benefit or dollar savings.",
            "Common full target and hidden reference are retained for every endpoint pool.",
            "Constant-prior selection remains baseline-only; model candidate and evidence floors are disclosed.",
            "Allowance/day is horizon allowance divided by sampled days; carryover is permitted, not a live hard daily dollar cap.",
            "Quality thresholds are illustrative and may be infeasible. No budget is chosen from final test results.",
            "Reference gaps, partial observations, source-direction review, and upstream graph omissions remain material."]}
    (output / "report.json").write_text(json.dumps(report, indent=2))
    (output / "reference_collection_plan.json").write_text(json.dumps(reference_plan(region), indent=2))
    write_csv(output / "comparison.csv", list(summaries[0]), [{**row, "attempt_status_counts": json.dumps(row["attempt_status_counts"])} for row in summaries])
    event_rows, checkpoint_rows = [], []
    for result in results:
        labels = {key: result["summary"][key] for key in ("phase", "pool", "allowance_per_day_equivalent")}
        event_rows.extend(dict(row, **labels) for row in result["events"])
        checkpoint_rows.extend(dict(row, **labels) for row in result["metrics"])
    write_csv(output / "query_log.csv", list(event_rows[0]) if event_rows else ["policy"], event_rows)
    write_csv(output / "checkpoint_metrics.csv", list(checkpoint_rows[0]), checkpoint_rows)
    export_evaluation(dataset, results, output, plot)
    if plot:
        draw_comparison(report, output / "comparison.png")
    # B14: export one predeclared test replay, without choosing a winner from test quality.
    demo_result = next(result for result in results if result["summary"]["phase"] == "test"
                       and result["summary"]["pool"] == "optimized" and result["summary"]["policy"] == "learned"
                       and result["summary"]["allowance_per_day_equivalent"] == sorted(set(budgets))[len(set(budgets)) // 2])
    from .study_map import export_study_map
    export_study_map(network, region, dataset, demo_result, report, output / "map")
    write_report(report, output / "COURSE_REPORT.md")
    return report


def draw_comparison(report, path):
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/traffic-sensing-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for pool, style in (("optimized", "-"), ("arbitrary", "--")):
        for policy, color in (("fixed_rotation", "#44688d"), ("oldest_first", "#d18325"), ("learned", "#23916b")):
            quality, unknown, x = [], [], []
            for budget in sorted(set(report["budgets"])):
                rows = [row for row in report["results"] if row["phase"] == "test" and row["allowance_per_day_equivalent"] == budget
                        and row["policy"] == policy and (row["pool"] == "optimized" if pool == "optimized" else row["pool"].startswith("arbitrary"))]
                if not rows:
                    continue
                x.append(budget)
                values = [row["reference_conditioned_unknown_or_disagree_fraction"] for row in rows if row["reference_conditioned_unknown_or_disagree_fraction"] is not None]
                quality.append(100 * np.mean(values) if values else float("nan"))
                unknown.append(100 * np.mean([row["mean_policy_unknown_fraction"] for row in rows]))
            if x:
                label = pool + " / " + ("refresh model" if policy == "learned" else policy.replace("_", " "))
                axes[0].plot(x, quality, style, color=color, marker="o", label=label)
                axes[1].plot(x, unknown, style, color=color, marker="o", label=label)
    axes[0].set(title="Held-out reference-supported portions", ylabel="Unknown or disagreeing (%)", ylim=(0, 100))
    axes[1].set(title="Whole target, including unobserved roads", ylabel="Cache unknown (%)", ylim=(0, 100))
    for axis in axes:
        axis.set_xlabel("Average allowance per sampled day (synthetic units in demo)")
        axis.legend(fontsize=7)
        axis.grid(alpha=.2)
    figure.suptitle(f"{report['data_mode']} · selected model: {report['model']['selected_candidate']}\nArbitrary curves average predeclared seeded pools; no dollar-savings claim")
    figure.tight_layout(rect=(0, 0, 1, .9))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_report(report, path):
    mode = report["data_mode"]
    chosen = report["model"]["selected_candidate"]
    lines = ["# Budget-constrained Beirut traffic sensing: course report", "", f"Data mode: **{mode}**. Selected model: **{chosen}**.", "",
        "The classifier estimates whether a retained observed category needs refreshing. It does not predict congestion.", "",
        "The experiment compares arbitrary/optimized graph endpoints with fixed, oldest-first and refresh-model timing at equal allowances. "
        "Validation freezes model and operating-point selection before final test scoring. Full-target unknown roads remain in the denominator.", "",
        f"Validation operating point: `{report['operating_point']['status']}`. "
        f"Selected allowance/day equivalent: `{report['operating_point']['selected_allowance_per_day_equivalent']}`.", "",
        "## Results", "", "See comparison.png, comparison.csv and model/metrics.json. "
        "Source category agreement and cache age do not establish physical traffic accuracy. Synthetic costs are not USD.", "",
        "## Remaining evidence", "", "The local real captures cover " + str(len(report["real_capture_inventory"]["traffic_local_dates"])) +
        " traffic dates. Direction/source permission review, repeated independent real observations, weather variation and northern graph coverage remain pending. "
        "No real-data savings or citywide operating budget is established.", "", "## Limitations", ""]
    lines.extend("- " + value for value in report["limitations"])
    lines += ["", "The map export contains real road geometry and clearly labeled replay state. Grey means unknown; white means observed low congestion."]
    lines += ["", "## Dataset and probability results", "", "| Partition | Local days | Distinct targets | Cache variants |",
              "| --- | ---: | ---: | ---: |"]
    for name, info in report["model"]["partitions"].items():
        lines.append(f"| {name} | {info['days']} | {info['unique_targets']} | {info['rows']} |")
    lines += ["", f"Selected-model final Brier: **{report['model']['selected_test']['brier_score']:.3f}**. "
              f"Constant-prior final Brier: **{report['model']['baseline_test']['brier_score']:.3f}**. "
              "Lower Brier is better; these are probability scores on the declared data mode, not measured congestion accuracy.",
              "", f"Training weather-missing fraction: {report['model']['training_weather_missing_fraction']:.1%}. "
              "No weather benefit is established when weather is missing.",
              "", "## Held-out optimized-endpoint monitoring", "",
              "Errors below are conditional on reference-supported source length; full-target unknown remains separately reported.", "",
              "| Average allowed units/day | Fixed error | Oldest error | Model error | Model unknown, full target | Model reserved / horizon allowance |",
              "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for budget in sorted(set(report["budgets"])):
        rows = {row["policy"]: row for row in report["results"] if row["phase"] == "test" and row["pool"] == "optimized"
                and row["allowance_per_day_equivalent"] == budget}
        def error(name):
            value = rows[name]["reference_conditioned_unknown_or_disagree_fraction"]
            return f"{value:.1%}" if value is not None else "no reference"
        model = rows["learned"]
        lines.append(f"| {budget} | {error('fixed_rotation')} | {error('oldest_first')} | {error('learned')} | "
                     f"{model['mean_policy_unknown_fraction']:.1%} | {model['reserved_units']} / {model['budget_units']} |")
    lines += ["", "All arbitrary-pool comparisons, actual reservations and reference-gap details are in comparison.csv/report.json. "
              "The model is not assumed to outperform the age baseline at every allowance.", "", "## Reproduction", "",
              "```bash", "python3 -m traffic_sensing.course_study --demo --output outputs/fresh_study", "```", "",
              "Prepare the graph/candidate prerequisites and see the complete protocol in docs/COURSE_EXPERIMENT_PLAN.md. "
              "Source acceptance, independent real data and graph-coverage evidence remain explicitly open in docs/BACKLOG.md."]
    lines += ["", "## Monitoring quality and expense evidence", "",
              "See quality_vs_cost.csv/png, detection_events.csv and policy_expenses.csv. "
              "USD is shown only for completely reconciled selected expenses and explicitly declared shared costs. "
              "Replay allocations are counterfactual, not additional invoices. Gross cost precedes credits; "
              "reference collection is a separate experimental expense. Blank/missing prices are not zero.", "",
              "Detection is relative to changes visible between reference snapshots. Gaps break continuity. "
              "Early observations are separate; missed-before-next-change and right-censored undetected portions "
              "are retained rather than assigned zero delay. Changed length is summed across episodes, not unique road coverage.", "",
              "| Allowed units/day | Model fresh target | Detected changed length | Mean detected delay, min | Missed / censored changed metres | Reconciled selected gross USD |",
              "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in report["results"]:
        if row["phase"] == "test" and row["pool"] == "optimized" and row["policy"] == "learned":
            detected = row["detected_change_length_fraction"]
            delay = row["mean_detection_delay_minutes"]
            lines.append(f"| {row['allowance_per_day_equivalent']} | {row['mean_fresh_target_fraction']:.1%} | "
                f"{format(detected, '.1%') if detected is not None else 'no reference changes'} | "
                f"{format(delay, '.1f') if delay is not None else 'not available'} | "
                f"{row['missed_before_next_change_length_m']:.0f} / {row['right_censored_undetected_length_m']:.0f} | "
                f"{row['reconciled_selected_gross_usd'] if row['reconciled_selected_gross_usd'] is not None else 'unreconciled / unavailable'} |")
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--dataset", type=Path)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--region", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--candidates", type=Path, default=Path("outputs/expanded_route_candidates/candidates.json"))
    parser.add_argument("--weather", type=Path)
    parser.add_argument("--train-before")
    parser.add_argument("--test-from")
    parser.add_argument("--budgets", type=int, nargs="+", default=[0, 2, 4, 8, 16])
    parser.add_argument("--maximum-unknown", type=float, default=.1)
    parser.add_argument("--maximum-reference-error", type=float, default=.2)
    parser.add_argument("--expenses", type=Path, help="Recorded expenses.json; response expense_id/shared_expense_ids required")
    parser.add_argument("--freshness-minutes", type=float, default=30)
    parser.add_argument("--cells-per-edge", "--cells-per-unit", dest="cells_per_edge", type=int, default=1,
                        help="Fixed fractions per monitoring section/edge, 1–20; only fully supported cells become labels")
    parser.add_argument("--maximum-reference-gap-minutes", type=float, default=60)
    parser.add_argument("--minimum-fresh-fraction", type=float, default=0.)
    parser.add_argument("--require-reconciled-cost", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("outputs/course_study"))
    args = parser.parse_args()
    if (any(b < 0 for b in args.budgets) or not 0 <= args.maximum_unknown <= 1 or not 0 <= args.maximum_reference_error <= 1
            or not 0 <= args.minimum_fresh_fraction <= 1):
        parser.error("Invalid budgets or declared quality thresholds")
    try:
        network, region = load_road_graph(args.graph), load_region(args.region)
        if args.demo:
            pool, weights = load_pool(args.candidates, network, region)
            raw = demo_dataset(network, region, pool, weights, action_count=4, days=14, rounds_per_day=6, random_trials=3)
            train_before = args.train_before or "2026-11-16T00:00:00+02:00"
            test_from = args.test_from or "2026-11-19T00:00:00+02:00"
        else:
            if not args.train_before or not args.test_from:
                parser.error("Recorded input requires explicit common chronological cutoffs")
            raw = json.loads(args.dataset.read_text())
            train_before, test_from = args.train_before, args.test_from
        if args.expenses:
            if args.demo or "expense_manifest" in raw:
                raise ValueError("Use one explicit expense manifest with recorded data only")
            raw["expense_manifest"] = json.loads(args.expenses.read_text())
        dataset = validate_dataset(network, region, raw)
        run_study(network, region, dataset, args.output, train_before, test_from, args.budgets,
                  shared_weather(args.weather), args.maximum_unknown, args.maximum_reference_error,
                  cells_per_edge=args.cells_per_edge,
                  freshness_minutes=args.freshness_minutes, maximum_reference_gap_minutes=args.maximum_reference_gap_minutes,
                  minimum_fresh_fraction=args.minimum_fresh_fraction, require_reconciled_cost=args.require_reconciled_cost)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Course study failed: {error}\n")
    print(f"Completed offline study: {args.output.resolve()}. No provider requests or deployment.")


if __name__ == "__main__":
    main()
