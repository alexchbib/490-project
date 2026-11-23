"""B11: chronological compact graph refresh-model selection, with evidence floors."""
import argparse
import json
from pathlib import Path

from joblib import dump
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from .graph_features import CORE, FEATURE_SETS, SCHEMA_VERSION
from .train_collected import (chronological_masks, partition_info, positive_probability, probability_metrics,
                              select_candidate, target_weights)


def heldout_metrics(chosen, baseline, test):
    probabilities = positive_probability(chosen["model"], test[chosen["features"]])
    bins = []
    for low in np.linspace(0, .8, 5):
        mask = (probabilities >= low) & (probabilities <= low + .2 if low > .79 else probabilities < low + .2)
        bins.append({"lower": float(low), "rows": int(mask.sum()),
            "mean_probability": float(probabilities[mask].mean()) if mask.any() else None,
            "observed_change_rate": float(test.loc[mask, "refresh_needed"].mean()) if mask.any() else None})
    return {"selected_test": probability_metrics(test, probabilities),
            "baseline_test": probability_metrics(test, positive_probability(baseline["model"], test[CORE])),
            "calibration_bins": bins, "heldout_evaluation": "completed_after_selection"}


def train(frame, preparation, train_before, test_from, output, evaluate_test=True):
    if preparation.get("schema_version") != SCHEMA_VERSION or preparation.get("feature_sets") != FEATURE_SETS:
        raise ValueError("Graph feature schema mismatch")
    if frame.empty or set(frame.graph_version) != {preparation["graph_version"]}:
        raise ValueError("Training requires examples from exactly the prepared graph")
    if not set(FEATURE_SETS["weather"]) <= set(frame.columns):
        raise ValueError("Missing compact feature columns")
    masks = chronological_masks(frame, train_before, test_from)
    if any(not mask.any() for mask in masks.values()):
        raise ValueError("Training, validation and final test all require chronological observed labels")
    parts = {name: frame.loc[mask] for name, mask in masks.items()}
    info = {name: partition_info(part) for name, part in parts.items()}
    enough = (info["train"]["unique_targets"] >= 100 and info["train"]["days"] >= 7
              and info["validation"]["unique_targets"] >= 30 and info["validation"]["days"] >= 3
              and parts["train"].refresh_needed.nunique() == 2)
    models, scores = {}, {}
    for name, columns in {"constant_baseline": CORE, **FEATURE_SETS}.items():
        forest = enough and name != "constant_baseline"
        model = (make_pipeline(SimpleImputer(strategy="constant", fill_value=-1, keep_empty_features=True),
                    RandomForestClassifier(n_estimators=100, max_depth=4, max_leaf_nodes=16,
                        min_samples_leaf=10, min_weight_fraction_leaf=.025, max_features=.7, random_state=42, n_jobs=1))
                 if forest else DummyClassifier(strategy="prior"))
        weights = target_weights(parts["train"])
        model.fit(parts["train"][columns], parts["train"].refresh_needed,
                  **({"randomforestclassifier__sample_weight": weights} if forest else {"sample_weight": weights}))
        scores[name] = {"eligible": forest or name == "constant_baseline", "effective_feature_count": len(columns) if forest else 0,
            "model_type": "regularized_random_forest" if forest else "constant_prior",
            "train": probability_metrics(parts["train"], positive_probability(model, parts["train"][columns])),
            "validation": probability_metrics(parts["validation"], positive_probability(model, parts["validation"][columns]))}
        models[name] = {"model": model, "features": columns, "candidate": name, "feature_schema_version": SCHEMA_VERSION,
            "observation_unit": preparation.get("observation_unit", "directed_edge"),
            "graph_version": preparation["graph_version"], "preparation_version": preparation["preparation_version"],
            "cells_per_edge": preparation["cells_per_edge"], "data_mode": preparation["data_mode"],
            "train_before": train_before, "test_from": test_from, "data_sufficient_for_selection": enough}
    selected, rule = select_candidate(scores)
    chosen, baseline = models[selected], models["constant_baseline"]
    test = parts["test"]
    report = {"graph_version": preparation["graph_version"], "data_mode": preparation["data_mode"], "partitions": info,
        "observation_unit": preparation.get("observation_unit", "directed_edge"),
        "data_sufficient_for_selection": enough, "selected_candidate": selected, "selection": rule, "candidates": scores,
        "cutoffs": {"train_before": train_before, "test_from": test_from},
        "heldout_evaluation": "pending_selection_freeze",
        "training_change_prevalence": float(np.average(parts["train"].refresh_needed, weights=target_weights(parts["train"]))),
        "training_weather_missing_fraction": float(parts["train"].weather_missing.mean()),
        "constant_training_features": [name for name in FEATURE_SETS["weather"] if parts["train"][name].nunique(dropna=False) <= 1],
        "note": "Model selection uses validation only; final test is scored after freezing selection. "
                "Evidence floors: 100 train targets / 7 days / both classes; 30 validation targets / 3 days. "
                "Synthetic inputs remain synthetic model evidence; calibration rows share correlated targets."}
    if evaluate_test:
        report.update(heldout_metrics(chosen, baseline, test))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, artifact in models.items():
        dump(artifact, output / f"{name}.joblib")
    dump(chosen, output / "selected.joblib")
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    return chosen, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--train-before", required=True)
    parser.add_argument("--test-from", required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/graph_model"))
    args = parser.parse_args()
    try:
        _, report = train(pd.read_csv(args.prepared / "examples.csv"), json.loads((args.prepared / "report.json").read_text()),
                          args.train_before, args.test_from, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Graph training failed: {error}\n")
    print(f"Selected {report['selected_candidate']}; data mode {report['data_mode']}. No collection.")


if __name__ == "__main__":
    main()
