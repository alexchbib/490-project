"""Recommend area refreshes using a real-data classifier; never dispatch paid runs."""
import argparse
import json
import math
from numbers import Integral
from pathlib import Path
import pandas as pd
from joblib import load
from .collected import timestamp, weather_context
from .history import HISTORY_SETTINGS, historical_features
from .prepare_collected import FEATURE_SCHEMA_VERSION, decision_features
from .observation_time import freshness_at


def choose_areas(actions, probabilities, budget):
    """Greedy marginal interval value / tile count. Overlapping value counted once.

    Costs remain additive: overlapping tiles may still be fetched/charged twice.
    """
    if not isinstance(budget, Integral) or budget < 0:
        raise ValueError("Tile allowance must be a nonnegative integer")
    for action in actions:
        cost = action["expected_tiles"]
        if not isinstance(cost, Integral) or cost <= 0:
            raise ValueError("Each area must have a positive integer tile cost")
    if len({a["action_id"] for a in actions}) != len(actions):
        raise ValueError("Candidate action IDs must be unique")
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities.values()):
        raise ValueError("Refresh probabilities must be finite values between zero and one")
    remaining, selected, covered = list(actions), [], set()
    while remaining:
        affordable = [a for a in remaining if 0 < a["expected_tiles"] <= budget]
        if not affordable:
            break
        def gain(action):
            return sum(probabilities.get(edge, 1.) for edge in set(action["intervals"]) if edge not in covered)
        best = max(affordable, key=lambda a: gain(a) / a["expected_tiles"])
        value = gain(best)
        if value <= 0:
            break
        selected.append({**best, "expected_refresh_value": value})
        budget -= best["expected_tiles"]
        covered.update(best["intervals"])
        remaining.remove(best)
    return selected, budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("outputs/collected"))
    parser.add_argument("--model", type=Path, default=Path("outputs/real_model/selected.joblib"))
    parser.add_argument("--budget-tiles", type=int, required=True, help="Allowance for this decision only")
    parser.add_argument("--remaining-daily-tiles", type=int, help="Optional externally tracked remaining daily allowance")
    parser.add_argument("--at", help="ISO timestamp; defaults to current UTC")
    parser.add_argument("--output", type=Path, default=Path("outputs/recommendation.json"))
    args = parser.parse_args()
    if args.budget_tiles < 0:
        parser.error("Tile allowance cannot be negative")
    if args.remaining_daily_tiles is not None and args.remaining_daily_tiles < 0:
        parser.error("Remaining daily allowance cannot be negative")
    allowance = min(args.budget_tiles, args.remaining_daily_tiles) if args.remaining_daily_tiles is not None else args.budget_tiles
    decision = timestamp(args.at) if args.at else pd.Timestamp.now(tz="UTC")
    traffic = pd.read_csv(args.data / "traffic_intervals.csv")
    weather = pd.read_csv(args.data / "weather.csv").to_dict("records")
    # Only load a trusted model artifact produced locally by train_collected.
    artifact = load(args.model)
    if artifact.get("feature_schema_version") != FEATURE_SCHEMA_VERSION or artifact.get("history_settings") != HISTORY_SETTINGS:
        parser.error("Model feature schema/history settings changed; rebuild examples and retrain first")
    available = pd.to_datetime(traffic.available_at, utc=True)
    traffic = traffic.loc[available <= decision].copy()
    traffic["capture_at_sort"] = pd.to_datetime(traffic.capture_at, utc=True)
    traffic = traffic.sort_values("capture_at_sort")
    context = weather_context(weather, decision)
    interval_ids, feature_rows = [], []
    for interval, group in traffic.groupby("interval_id"):
        records = group.to_dict("records")
        cached = max(records, key=lambda row: (freshness_at(row), -timestamp(row["available_at"]).timestamp()))
        earlier = [row for row in records if timestamp(row["capture_at"]) < timestamp(cached["capture_at"])]
        interval_ids.append(interval)
        feature_rows.append(decision_features(cached, earlier[-1] if earlier else None,
            decision, context, historical_features(records, cached, decision)))
    if not feature_rows:
        parser.error("No collected intervals available at decision time")
    model = artifact["model"]
    probabilities = model.predict_proba(pd.DataFrame(feature_rows)[artifact["features"]])[:, 1]
    priorities = dict(zip(interval_ids, probabilities.tolist()))
    actions = []
    for action_id, group in traffic.groupby("action_id"):
        latest = group.loc[group.capture_at_sort == group.capture_at_sort.max()]
        first = latest.iloc[0]
        actions.append({"action_id": action_id, "expected_tiles": int(first.expected_tiles),
                        "actor_input": json.loads(first.actor_input),
                        "intervals": latest.interval_id.unique().tolist()})
    selected, remaining = choose_areas(actions, priorities, allowance)
    baseline_only = (artifact.get("candidate") == "constant_baseline"
                     or not artifact.get("data_sufficient_for_selection", False))
    result = {"decision_at": decision.isoformat(), "allowed_tiles": allowance,
              "requested_tiles": args.budget_tiles, "remaining_daily_tiles": args.remaining_daily_tiles,
              "planned_tiles": allowance - remaining, "weather_context": context,
              "model_candidate": artifact.get("candidate", "legacy"),
              "model_mode": "constant_prior" if baseline_only else "learned_refresh_model",
              "data_sufficient_for_selection": artifact.get("data_sufficient_for_selection", False),
              "selected": selected, "executed": False,
              "limitations": ["Historical geometry coverage, not guaranteed future coverage",
                  "No hard freshness constraint, sentinels, daily pacing or dollar budget in this recommendation",
                  "Not a validation of source real-time accuracy or global optimality"]}
    # Missing weather values are valid JSON null, not nonstandard NaN.
    result["weather_context"] = {k: None if pd.isna(v) else v for k, v in context.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    if baseline_only:
        print("Baseline only: constant change probability fitted to collected data; "
              "no learned timing/weather prioritization. Area selection uses coverage per tile.")
    print(f"Recommended {len(selected)} area queries using {result['planned_tiles']}/{allowance} tiles; no runs started")


if __name__ == "__main__":
    main()
