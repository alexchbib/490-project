"""Export one archived Stage B scheduling decision by replaying the saved archive offline.

The decision comes from `replay_corridor_policies`, the same implementation that produced the
Stage B policy comparison. A decision is kept only when its replayed aggregate row matches the
published policy comparison, so the map never shows a choice from a different experiment.
Zero provider requests are made.

Example:
    python -m traffic_sensing.scheduling_decision --git-ref 1003d900a5d03f786a4ff360489bf00a7ea14a2e \
        --route-audit outputs/demo_audit/routes.csv --model models/selected_model.joblib \
        --published results/stage_b/policy_comparison.csv --output outputs/scheduling_decision.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .corridor_study import (
    DEFAULT_CORRIDORS_CONFIG,
    LOCAL_TZ,
    apply_training_free_flow_baseline,
    build_weather_lookup,
    fit_historical_change_weights,
    load_corridor_dataset,
    replay_corridor_policies,
    resolve_chronological_splits,
    utc_ts,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PUBLISHED = REPO_ROOT / "results" / "stage_b" / "policy_comparison.csv"
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "scheduling_decision.json"
DEFAULT_MODEL = REPO_ROOT / "models" / "selected_model.joblib"
DEFAULT_DECISION_AT = "2026-12-02T08:07:00+02:00"
DEFAULT_BUDGETS = (0.10, 0.20, 0.35, 0.50, 0.75, 1.00)
DECISION_POLICIES = ("optimized_ml", "optimized_fixed", "peak_hour", "optimized_oldest_first", "historical_change")
MAX_SNAPSHOT_OFFSET = pd.Timedelta(minutes=15)


def repo_relative(path: Path | str) -> str:
    """POSIX path relative to the repository when inside it, so exports carry no machine-specific prefix."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.name


UNREPRESENTABLE_POLICIES = {
    "random_fixed": "The published aggregate averages five random seeds, so no single decision represents it.",
}
SCORE_DEFINITIONS = {
    "optimized_fixed": "Fixed greedy-coverage rotation: the next corridors in rotation order were due.",
    "peak_hour": "Fixed greedy-coverage rotation with extra calls during 07:00-10:00 and 16:00-19:30 Beirut.",
    "optimized_oldest_first": "Score = sum of leg length (m) x cached age (min); uncached legs count as 1440 min.",
    "historical_change": "Score = sum of leg length (m) x cached age (min) x training change-rate weight for "
                         "this 4-hour band.",
    "optimized_ml": "Score = sum of leg length (m) x predicted change probability (uncached legs count 1.0). "
                    "Every 3 hours the first call goes to the stalest corridor (sentinel).",
}


# Replay feature columns sent per leg to /predict/schedule; the API derives the calendar features
# (hour_sin/hour_cos/day_of_week/is_weekend) from decision_at itself.
API_LEG_FIELDS = (
    "age_minutes", "last_delay_ratio", "last_speed_kph", "last_delay_delta", "last_tier",
    "hist_mean_delay_ratio", "hist_p90_delay_ratio", "hist_change_rate_per_hr", "hist_support_days",
    "rain_condition", "rain_onset", "weather_age_minutes", "weather_missing",
)


def budget_key(fraction: float | str) -> str:
    """Key budgets the way the map's policy summary does (`str(float)`)."""
    return str(float(fraction))


def _load_model(model_path: Path | None, config: dict[str, Any], train_before: pd.Timestamp,
                test_from: pd.Timestamp) -> tuple[dict[str, Any] | None, str | None]:
    if model_path is None or not Path(model_path).is_file():
        return None, "No saved Stage B model artifact was supplied for this archive."
    bundle = joblib.load(model_path)
    expected = {
        "corridors_version": config["corridors_version"],
        "graph_version": config["graph_version"],
        "train_before": train_before.isoformat(),
        "test_from": test_from.isoformat(),
    }
    differing = [key for key, value in expected.items() if bundle.get(key) != value]
    if differing:
        return None, ("The saved Stage B model was built for a different archive or split "
                      f"({', '.join(differing)} differ).")
    return bundle, None


def choose_decision_snapshot(obs_df: pd.DataFrame, test_from: pd.Timestamp,
                             decision_at: pd.Timestamp) -> tuple[str, pd.Timestamp]:
    """Pick the held-out sweep nearest the requested time, timed as the replay times it."""
    starts = obs_df.loc[obs_df["req_ts"] >= test_from].groupby("snapshot_id")["req_ts"].min()
    if starts.empty:
        raise ValueError("No held-out test sweeps are available for a scheduling decision")
    offsets = (starts - decision_at).abs()
    snapshot_id = offsets.idxmin()
    if offsets[snapshot_id] > MAX_SNAPSHOT_OFFSET:
        raise ValueError(f"No held-out sweep within {MAX_SNAPSHOT_OFFSET} of {decision_at.isoformat()}")
    return str(snapshot_id), starts[snapshot_id]


def _published_rows(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return {(budget_key(row["budget_fraction"]), row["policy"]): row for row in csv.DictReader(stream)}


def aggregate_mismatches(replayed: dict[str, Any], published: dict[str, str]) -> list[str]:
    """Columns where the replayed aggregate differs from the published CSV row."""
    differing = []
    for column, text in published.items():
        value = replayed.get(column)
        if column == "policy":
            same = text == value
        elif text in ("", None):
            same = value is None
        else:
            same = value is not None and math.isclose(float(text), float(value), rel_tol=1e-9, abs_tol=1e-9)
        if not same:
            differing.append(column)
    return differing


def _js_time(at: pd.Timestamp) -> str:
    """ISO time with milliseconds, the precision JavaScript's Date.parse is specified for."""
    return at.isoformat(timespec="milliseconds")


def _reading(obs: dict[str, Any]) -> dict[str, Any]:
    return {
        "snapshot_id": str(obs["snapshot_id"]),
        "observed_at": _js_time(obs["req_ts"]),
        "available_at": _js_time(obs["avail_ts"]),
        "duration_sec": round(float(obs["duration_sec"]), 1),
    }


def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def schedule_api_request(record: dict[str, Any]) -> dict[str, Any] | None:
    """The /predict/schedule request that carries exactly this ML replay decision's inputs."""
    if record["policy"] != "optimized_ml" or record["leg_features"] is None or record["quota"] < 1:
        return None
    legs = []
    for lid, row in record["leg_features"].items():
        item = {"leg_id": str(lid), **{field: _finite_or_none(row.get(field)) for field in API_LEG_FIELDS}}
        item["last_tier"] = int(row["last_tier"])
        legs.append({key: value for key, value in item.items() if value is not None})
    last_sentinel = record.get("last_sentinel_at")
    return {
        "budget_calls": int(record["quota"]),
        "decision_at": record["decision_at"].isoformat(),
        "last_sentinel_at": None if last_sentinel is None else last_sentinel.isoformat(),
        "legs": legs,
    }


def check_api_parity(decision: dict[str, Any], service: Any) -> dict[str, Any]:
    """Send the exported request through the API service and compare its selection with the replay."""
    from .api import SchedulePredictionRequest

    request = decision.get("api_request")
    if request is None:
        return {"status": "not_applicable"}
    response = service.predict_schedule(SchedulePredictionRequest.model_validate(request))
    api_selected = [row["corridor_id"] for row in response["selected_to_poll"]]
    if api_selected == decision["selected_to_poll"] and response["sentinel_selected"] == decision["sentinel"]:
        return {"status": "api_selection_matches_replay", "calendar_features": response["calendar_features"]}
    return {"status": "api_selection_differs", "api_selected_to_poll": api_selected,
            "api_sentinel": response["sentinel_selected"]}


def _decision_payload(record: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    selected = list(record["selected"])
    chosen = set(selected)
    returned, rejected = {}, []
    for corridor in config["corridors"]:
        if corridor["corridor_id"] not in chosen:
            continue
        sweep = {str(obs["leg_id"]): obs for obs in record["sweep_readings"].get(corridor["corridor_id"], [])}
        for leg in corridor["legs"]:
            obs = sweep.get(leg["leg_id"])
            if obs is None or obs["detour_flag"]:
                rejected.append(leg["leg_id"])
            else:
                returned[leg["leg_id"]] = _reading(obs)
    scores, probabilities = record["corridor_scores"], record["leg_probabilities"]
    return {
        "policy": record["policy"],
        "budget_fraction": float(record["budget_fraction"]),
        "quota": int(record["quota"]),
        "calls_spent_before": int(record["calls_spent_before"]),
        "selected_to_poll": selected,
        "deferred_to_cache": [c["corridor_id"] for c in config["corridors"] if c["corridor_id"] not in chosen],
        "sentinel": record["sentinel"],
        "score_definition": SCORE_DEFINITIONS[record["policy"]],
        "corridor_scores": None if scores is None else {cid: round(float(v), 1) for cid, v in scores.items()},
        "leg_change_probability": (
            None if probabilities is None else {lid: round(float(p), 4) for lid, p in probabilities.items()}
        ),
        "pre_decision_cache": {lid: _reading(obs) for lid, obs in sorted(record["cache"].items())},
        "returned_readings": returned,
        "rejected_returns": rejected,
        "api_request": schedule_api_request(record),
    }


def export_scheduling_decision(
    config_path: Path = DEFAULT_CORRIDORS_CONFIG,
    data_dir: Path | None = None,
    git_ref: str | None = None,
    route_audit: Path | None = None,
    model_path: Path | None = None,
    published_policy_comparison: Path = DEFAULT_PUBLISHED,
    decision_at: str = DEFAULT_DECISION_AT,
    budget_fractions: tuple[float, ...] = DEFAULT_BUDGETS,
    policies: tuple[str, ...] = DECISION_POLICIES,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Replay the archive with the Stage B inputs and capture every policy's choice at one sweep."""
    unknown = set(policies) - set(DECISION_POLICIES)
    if unknown:
        raise ValueError(f"Per-corridor decisions are not supported for {sorted(unknown)}")
    config, obs_df, weather_df = load_corridor_dataset(config_path, data_dir, git_ref, route_audit=route_audit)
    weather_records = build_weather_lookup(weather_df)
    train_before, test_from, split_meta = resolve_chronological_splits(obs_df.loc[~obs_df["detour_flag"]])
    obs_df, _ = apply_training_free_flow_baseline(obs_df, train_before)
    history_weights, _ = fit_historical_change_weights(obs_df, train_before)
    model, model_problem = _load_model(model_path, config, train_before, test_from)
    snapshot_id, snapshot_at = choose_decision_snapshot(obs_df, test_from, utc_ts(decision_at))

    captured: dict[tuple[str, str], dict[str, Any]] = {}
    last_sentinel: dict[tuple[str, str], pd.Timestamp] = {}

    def observe(record: dict[str, Any]) -> None:
        key = (budget_key(record["budget_fraction"]), record["policy"])
        if record["snapshot_id"] == snapshot_id:
            captured[key] = {**record, "last_sentinel_at": last_sentinel.get(key)}
        elif key not in captured and record["sentinel"] is not None:
            last_sentinel[key] = record["decision_at"]

    runnable = tuple(p for p in policies if p != "optimized_ml" or model is not None)
    rows = []
    if runnable:
        rows, _ = replay_corridor_policies(
            config, obs_df, weather_records, model or {"estimator": None, "features": []}, test_from,
            budget_fractions=budget_fractions, historical_change_weights=history_weights,
            policies=runnable, decision_observer=observe,
        )
    replayed = {(budget_key(row["budget_fraction"]), row["policy"]): row for row in rows}
    published = _published_rows(published_policy_comparison)

    decisions: dict[str, dict[str, Any]] = {}
    unavailable: dict[str, dict[str, str]] = {}
    for fraction in budget_fractions:
        key = budget_key(fraction)
        decisions[key], unavailable[key] = {}, dict(UNREPRESENTABLE_POLICIES)
        for policy in policies:
            if policy == "optimized_ml" and model is None:
                unavailable[key][policy] = model_problem
                continue
            reference = published.get((key, policy))
            if reference is None:
                unavailable[key][policy] = "No published Stage B aggregate exists for this budget and policy."
                continue
            differing = aggregate_mismatches(replayed[(key, policy)], reference)
            if differing:
                unavailable[key][policy] = ("The replay did not reproduce the published Stage B aggregate "
                                            f"({', '.join(differing)} differ), so its decision is not shown.")
                continue
            decisions[key][policy] = {
                **_decision_payload(captured[(key, policy)], config),
                "aggregate_check": {"status": "matches_published", "compared_columns": len(reference)},
            }

    ml_decisions = [found["optimized_ml"] for found in decisions.values() if "optimized_ml" in found]
    if ml_decisions:
        from .api import TrafficInferenceService

        # No map directory or Stage C report: only the Stage B scheduler is exercised.
        unused = Path(model_path).parent / "__api_parity_unused__"
        service = TrafficInferenceService(
            model_path=model_path, config_path=config_path, spatial_report_path=unused / "report.json",
            external_val_path=unused / "validation.json", map_dir=unused,
        )
        for decision in ml_decisions:
            decision["api_parity"] = check_api_parity(decision, service)

    default_budget = budget_key(0.35) if decisions.get(budget_key(0.35)) else next(
        (key for key, found in decisions.items() if found), None)
    default_policy = next((p for p in DECISION_POLICIES if p in decisions.get(default_budget, {})), None)
    payload = {
        "schema_version": 1,
        "kind": "archived_stage_b_scheduling_decision",
        "note": "Offline replay of the saved archive with the Stage B replay implementation; "
                "zero live provider requests.",
        "data_source": {"git_ref": git_ref, "data_dir": None if data_dir is None else repo_relative(data_dir)},
        "corridors_version": config["corridors_version"],
        "graph_version": config["graph_version"],
        "split": {"train_before": train_before.isoformat(), "test_from": test_from.isoformat(), **split_meta},
        "requested_decision_at": utc_ts(decision_at).isoformat(),
        "decision_snapshot_id": snapshot_id,
        "decision_at": _js_time(snapshot_at),
        "decision_at_beirut": snapshot_at.tz_convert(LOCAL_TZ).strftime("%Y-%m-%d %H:%M"),
        "stage_b_model": None if model is None else {
            **{key: model.get(key) for key in ("candidate_id", "feature_set", "train_before", "test_from")},
            "sha256": hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
        },
        "published_reference": repo_relative(published_policy_comparison),
        "default_budget": default_budget,
        "default_policy": default_policy,
        "decisions": decisions,
        "unavailable": unavailable,
    }
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(payload), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path)
    source.add_argument("--git-ref")
    parser.add_argument("--config", type=Path, default=DEFAULT_CORRIDORS_CONFIG)
    parser.add_argument("--route-audit", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="Saved Stage B selected_model.joblib for the same archive (default: the final model)")
    parser.add_argument("--published", type=Path, default=DEFAULT_PUBLISHED)
    parser.add_argument("--decision-at", default=DEFAULT_DECISION_AT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    payload = export_scheduling_decision(
        config_path=args.config, data_dir=args.data_dir, git_ref=args.git_ref, route_audit=args.route_audit,
        model_path=args.model, published_policy_comparison=args.published, decision_at=args.decision_at,
        output_path=args.output,
    )
    print(json.dumps({
        "decision_at_beirut": payload["decision_at_beirut"],
        "decision_snapshot_id": payload["decision_snapshot_id"],
        "available": {key: sorted(found) for key, found in payload["decisions"].items()},
        "unavailable": payload["unavailable"],
        "api_parity": {key: found["optimized_ml"]["api_parity"]["status"]
                       for key, found in payload["decisions"].items() if "optimized_ml" in found},
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
