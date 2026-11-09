"""Select a compact refresh model using validation only; test the selected model once."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from .collected import timestamp
from .history import HISTORY_SETTINGS
from .prepare_collected import BASE_FEATURES, FEATURE_SETS, FEATURE_SCHEMA_VERSION

MINIMUM_TRAIN_TARGETS = 100
MINIMUM_TRAIN_DAYS = 7
MINIMUM_VALIDATION_TARGETS = 30
MINIMUM_VALIDATION_DAYS = 3


def target_weights(frame):
    """Four cached-history variants of one target do not count as four new targets."""
    return 1. / frame.groupby(["interval_id", "decision_at"])["refresh_needed"].transform("size").to_numpy()


def partition_info(frame):
    days = pd.to_datetime(frame.decision_at, utc=True).dt.tz_convert("Asia/Beirut").dt.date
    return {"rows": len(frame), "unique_targets": len(frame[["interval_id", "decision_at"]].drop_duplicates()),
            "days": int(days.nunique())}


def positive_probability(model, frame):
    classes = list(model.classes_)
    return model.predict_proba(frame)[:, classes.index(1)] if 1 in classes else np.zeros(len(frame))


def probability_metrics(frame, probabilities):
    # Equal weight per target first, then per local date. Nearby rows are not
    # treated as independent evidence when estimating validation variability.
    evaluated = frame[["interval_id", "decision_at"]].copy()
    evaluated["loss"] = (probabilities - frame.refresh_needed.to_numpy()) ** 2
    grouped = evaluated.groupby(["interval_id", "decision_at"], as_index=False).loss.mean()
    grouped["day"] = pd.to_datetime(grouped.decision_at, utc=True).dt.tz_convert("Asia/Beirut").dt.date
    daily = grouped.groupby("day").loss.mean()
    return {"brier_score": float(daily.mean()),
            "daily_standard_error": float(daily.std(ddof=1) / np.sqrt(len(daily))) if len(daily) > 1 else 0.,
            "daily_brier_scores": {str(day): float(loss) for day, loss in daily.items()}}


def select_candidate(candidates):
    """Prefer the simplest eligible model within a conservative validation tolerance."""
    eligible = [name for name, value in candidates.items() if value["eligible"]]
    best = min(eligible, key=lambda name: candidates[name]["validation"]["brier_score"])
    tolerance = max(.002, candidates[best]["validation"]["daily_standard_error"])
    threshold = candidates[best]["validation"]["brier_score"] + tolerance
    competitive = [name for name in eligible if candidates[name]["validation"]["brier_score"] <= threshold]
    selected = min(competitive, key=lambda name: (candidates[name]["effective_feature_count"],
                                                candidates[name]["validation"]["brier_score"]))
    return selected, {"best_validation_candidate": best, "tolerance": tolerance,
                      "rule": "Simplest within max(0.002, one daily standard error) of best validation Brier"}


def chronological_masks(frame, train_before, test_from):
    first, second = timestamp(train_before), timestamp(test_from)
    if first >= second:
        raise ValueError("Training cutoff must precede test cutoff")
    decision = pd.to_datetime(frame.decision_at, utc=True)
    available = pd.to_datetime(frame.label_available_at, utc=True)
    return {"train": (decision < first) & (available < first),
            "validation": (decision >= first) & (decision < second) & (available < second),
            "test": decision >= second}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=Path("outputs/collected/training_examples.csv"))
    parser.add_argument("--train-before", required=True, help="ISO datetime with timezone")
    parser.add_argument("--test-from", required=True, help="ISO datetime with timezone")
    parser.add_argument("--output", type=Path, default=Path("outputs/real_model"))
    args = parser.parse_args()
    frame = pd.read_csv(args.examples)
    missing = set(FEATURE_SETS["with_weather"]) - set(frame.columns)
    if missing:
        parser.error("Feature schema changed; rerun prepare_collected before training. Missing: " + ", ".join(sorted(missing)))
    try:
        masks = chronological_masks(frame, args.train_before, args.test_from)
    except ValueError as error:
        parser.error(str(error))
    if any(not mask.any() for mask in masks.values()):
        parser.error("Every chronological partition needs labeled rows; collect a longer reference period")
    train = frame.loc[masks["train"]]
    if train.refresh_needed.nunique() < 2:
        parser.error("Training requires both changed and unchanged observations")
    args.output.mkdir(parents=True, exist_ok=True)
    partitions = {name: frame.loc[mask] for name, mask in masks.items()}
    info = {name: partition_info(part) for name, part in partitions.items()}
    enough = (info["train"]["unique_targets"] >= MINIMUM_TRAIN_TARGETS
              and info["train"]["days"] >= MINIMUM_TRAIN_DAYS
              and info["validation"]["unique_targets"] >= MINIMUM_VALIDATION_TARGETS
              and info["validation"]["days"] >= MINIMUM_VALIDATION_DAYS)
    results = {"partitions": info,
               "cutoffs": {"train_before": args.train_before, "test_from": args.test_from},
               "note": "Probability validation on collected labels; not an equal-budget monitoring evaluation.",
               "feature_sets": FEATURE_SETS, "feature_schema_version": FEATURE_SCHEMA_VERSION,
               "history_settings": HISTORY_SETTINGS, "data_sufficient_for_selection": enough,
               "minimum_evidence": {"train_targets": MINIMUM_TRAIN_TARGETS, "train_days": MINIMUM_TRAIN_DAYS,
                   "validation_targets": MINIMUM_VALIDATION_TARGETS, "validation_days": MINIMUM_VALIDATION_DAYS}}
    models, candidates = {}, {}
    for name, features in {"constant_baseline": BASE_FEATURES, **FEATURE_SETS}.items():
        # A sparse pilot is not evidence for selecting a more complex model.
        use_forest = enough and name != "constant_baseline"
        if use_forest:
            model = make_pipeline(SimpleImputer(strategy="constant", fill_value=-1, keep_empty_features=True),
                RandomForestClassifier(n_estimators=100, max_depth=4, max_leaf_nodes=16,
                    min_samples_leaf=10, min_weight_fraction_leaf=.025, max_features=.7,
                    random_state=42, n_jobs=1))
            model.fit(train[features], train.refresh_needed,
                      randomforestclassifier__sample_weight=target_weights(train))
        else:
            model = DummyClassifier(strategy="prior")
            model.fit(train[features], train.refresh_needed, sample_weight=target_weights(train))
        validation = partitions["validation"]
        metrics = {"eligible": enough or name == "constant_baseline",
                   "model_type": "regularized_random_forest" if use_forest else "constant_prior",
                   "effective_feature_count": len(features) if use_forest else 0,
                   "train": probability_metrics(train, positive_probability(model, train[features])),
                   "validation": probability_metrics(validation, positive_probability(model, validation[features]))}
        artifact = {"model": model, "features": features, "candidate": name,
                    "target": "collected_category_changed", "feature_schema_version": FEATURE_SCHEMA_VERSION,
                    "history_settings": HISTORY_SETTINGS, "interval_identity": "exact_geometry",
                    "train_before": args.train_before, "data_sufficient_for_selection": enough}
        models[name] = artifact
        candidates[name] = metrics
        dump(artifact, args.output / f"{name}.joblib")
    selected, selection = select_candidate(candidates)
    results.update(candidates=candidates, selected_candidate=selected, selection=selection)
    artifact = models[selected]
    # Freeze selection before consulting the final test labels. No test ranking.
    test = partitions["test"]
    results["selected_test"] = probability_metrics(test, positive_probability(artifact["model"], test[artifact["features"]]))
    baseline = models["constant_baseline"]
    results["baseline_test"] = probability_metrics(test, positive_probability(baseline["model"], test[BASE_FEATURES]))
    dump(artifact, args.output / "selected.joblib")
    results["training_weather_missing_fraction"] = float(train.weather_missing.mean())
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
