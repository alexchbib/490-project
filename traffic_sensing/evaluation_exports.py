"""Export common monitoring/cost evidence without claiming unknown USD totals are zero."""
import json
from pathlib import Path

from .cost_accounting import expense_report
from .route_candidates import write_csv


def export_evaluation(dataset, results, directory, plot=True):
    directory = Path(directory)
    summaries, detections, expenses = [], [], []
    for result in results:
        summary = result["summary"]
        labels = {key: summary[key] for key in ("phase", "pool", "policy", "budget_units", "allowance_per_day_equivalent") if key in summary}
        summaries.append(summary)
        detections.extend({**row, **labels} for row in result["detection_events"])
        expenses.extend({**row, **labels, "allocation_mode": summary["cost_evaluation_mode"]} for row in result["expense_rows"])
    for name, rows, fallback in (("quality_vs_cost.csv", summaries, ["policy"]),
                                  ("detection_events.csv", detections, ["event_id", "status"]),
                                  ("policy_expenses.csv", expenses, ["expense_id", "allocation_mode"])):
        fields = sorted(set().union(*(row.keys() for row in rows))) if rows else fallback
        write_csv(directory / name, fields, [{key: json.dumps(value) if isinstance(value, (dict, list)) else value
                                            for key, value in row.items()} for row in rows])
    if dataset.get("expense_manifest") is not None:
        (directory / "expense_manifest.json").write_text(json.dumps(dataset["expense_manifest"], indent=2))
        (directory / "expense_reconciliation.json").write_text(json.dumps(expense_report(dataset["expense_manifest"]), indent=2))
    if plot:
        draw_quality_cost(dataset, summaries, directory / "quality_vs_cost.png")


def draw_quality_cost(dataset, summaries, path):
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/traffic-sensing-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [row for row in summaries if row.get("phase", "test") == "test" and row.get("pool", "optimized") == "optimized"]
    use_usd = bool(rows) and all(row["reconciled_selected_gross_usd"] is not None for row in rows)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    for policy, color in (("fixed_rotation", "#44688d"), ("oldest_first", "#d18325"), ("learned", "#23916b")):
        selected = sorted([row for row in rows if row["policy"] == policy], key=lambda row: row["budget_units"])
        if not selected:
            continue
        x = [float(row["reconciled_selected_gross_usd"]) if use_usd else row["reserved_units"] for row in selected]
        for axis, field in zip(axes, ("reference_conditioned_unknown_or_disagree_fraction", "mean_fresh_target_fraction", "detected_change_length_fraction")):
            y = [100 * row[field] if row[field] is not None else float("nan") for row in selected]
            axis.plot(x, y, "o-", color=color, label=policy.replace("_", " "))
    for axis in axes:
        axis.set_xlabel("Reconciled selected gross USD (counterfactual replay)" if use_usd else "Reserved " + dataset["raw"]["cost_unit"])
        axis.set_ylim(0, 100)
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    axes[0].set(title="Reference-supported portions only", ylabel="Unknown or disagreeing length (%)")
    axes[1].set(title="Whole target; source/proxy age disclosed", ylabel="Length within freshness window (%)")
    axes[2].set(title="Reference-visible changes only", ylabel="Detected changed length (%)")
    figure.suptitle(dataset["raw"]["data_mode"] + (" · final gross charges before credits" if use_usd else
                       " · USD incomplete/unavailable; no measured dollar-savings claim"))
    figure.tight_layout(rect=(0, 0, 1, .92))
    figure.savefig(path, dpi=140)
    plt.close(figure)
