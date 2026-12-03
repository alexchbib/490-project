"""Held-out sweep picker: every test sweep and budget, ML scheduling vs the fixed rotation, with ground truth.

Replays the saved archive offline (zero provider requests) with the final Stage B model, through
the same `replay_corridor_policies` that produced results/stage_b, and records for each held-out sweep
and budget:
  - which corridors optimized_ml and optimized_fixed polled or deferred, and each leg's cached age;
  - the ground truth: what each policy's cache got wrong over that sweep's scoring interval
    (outdated / unknown leg time, ETA error), in the replay's own length-minute terms.
The file is written only if (1) the replay reproduces every published row exactly, (2) the per-sweep
terms add up to the published aggregates exactly, and (3) /predict/schedule selects the same corridors
as the replay at every ML sweep and budget. It also carries a paired bootstrap CI for ML - fixed.

Example:
    python -m traffic_sensing.sweep_picker --git-ref 1003d900a5d03f786a4ff360489bf00a7ea14a2e \
        --route-audit outputs/demo_audit/routes.csv --output serving/sweep_picker.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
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
)
from .scheduling_decision import (
    DEFAULT_BUDGETS,
    DEFAULT_MODEL,
    DEFAULT_PUBLISHED,
    MAX_SNAPSHOT_OFFSET,
    REPO_ROOT,
    _js_time,
    _load_model,
    _published_rows,
    aggregate_mismatches,
    budget_key,
    check_api_parity,
    repo_relative,
    schedule_api_request,
)

DEFAULT_OUTPUT = REPO_ROOT / "serving" / "sweep_picker.json"
SWEEP_POLICIES = ("optimized_ml", "optimized_fixed")
TERMS = ("supported", "outdated", "unknown", "fresh60", "eta_err", "eta_pct_err", "known")
# Published columns that are sums over sweeps; the event-based detection columns are not.
SWEEP_COLUMNS = ("actual_api_calls", "peak_hour_calls", "time_weighted_outdated_rate",
                 "time_weighted_unknown_rate", "fresh_60min_fraction", "eta_mae_sec", "eta_mape_pct")
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 490


def sweep_terms(legs: dict[str, dict[str, float]]) -> dict[str, float]:
    """One sweep's scoring terms summed over its supported legs (length x minutes)."""
    totals = {term: 0.0 for term in TERMS}
    for parts in legs.values():
        for term in TERMS:
            totals[term] += parts[term]
    return totals


def aggregate_from_sweeps(sweeps: list[dict[str, Any]]) -> dict[str, Any]:
    """The replay's published-row formulas applied to per-sweep entries (`calls`, `peak_hour`, `terms`)."""
    totals = {term: 0.0 for term in TERMS}
    for sweep in sweeps:
        for term in TERMS:
            totals[term] += sweep["terms"][term]
    supported, known = totals["supported"], totals["known"]
    return {
        "actual_api_calls": sum(int(s["calls"]) for s in sweeps),
        "peak_hour_calls": sum(int(s["calls"]) for s in sweeps if s["peak_hour"]),
        "time_weighted_outdated_rate": round(totals["outdated"] / max(1e-9, supported), 4),
        "time_weighted_unknown_rate": round(totals["unknown"] / max(1e-9, supported), 4),
        "fresh_60min_fraction": round(totals["fresh60"] / max(1e-9, supported), 4),
        "eta_mae_sec": round(totals["eta_err"] / max(1e-9, known), 2) if known > 0 else None,
        "eta_mape_pct": round(totals["eta_pct_err"] / max(1e-9, known), 2) if known > 0 else None,
    }


def paired_bootstrap(ml: list[dict[str, float]], fixed: list[dict[str, float]], *,
                     resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    """Resample sweeps with replacement (same sweeps for both policies) and recompute both ratio metrics."""
    if len(ml) != len(fixed) or not ml:
        raise ValueError("Paired bootstrap needs the same non-empty list of sweeps for both policies")
    arr = {name: {term: np.array([s[term] for s in rows]) for term in TERMS}
           for name, rows in (("ml", ml), ("fixed", fixed))}
    idx = np.random.default_rng(seed).integers(0, len(ml), size=(resamples, len(ml)))
    metrics = {
        "time_weighted_outdated_rate_pct": ("outdated", "supported", 100.0),
        "eta_mae_sec": ("eta_err", "known", 1.0),
    }
    result = {}
    for metric, (num, den, scale) in metrics.items():
        point, boot = {}, {}
        for name in ("ml", "fixed"):
            n, d = arr[name][num], arr[name][den]
            point[name] = scale * n.sum() / d.sum() if d.sum() > 0 else 0.0
            sums_d = d[idx].sum(axis=1)
            boot[name] = scale * np.divide(n[idx].sum(axis=1), sums_d, out=np.zeros(resamples), where=sums_d > 0)
        diff = boot["ml"] - boot["fixed"]
        per_sweep_ml = np.divide(arr["ml"][num], arr["ml"][den], out=np.zeros(len(ml)), where=arr["ml"][den] > 0)
        per_sweep_fx = np.divide(arr["fixed"][num], arr["fixed"][den], out=np.zeros(len(ml)),
                                 where=arr["fixed"][den] > 0)
        result[metric] = {
            "optimized_ml": round(float(point["ml"]), 4),
            "optimized_fixed": round(float(point["fixed"]), 4),
            "difference_ml_minus_fixed": round(float(point["ml"] - point["fixed"]), 4),
            "ci95": [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)],
            "sweeps_ml_lower": int((per_sweep_ml < per_sweep_fx - 1e-12).sum()),
            "sweeps_fixed_lower": int((per_sweep_fx < per_sweep_ml - 1e-12).sum()),
            "sweeps_tied": int((np.abs(per_sweep_ml - per_sweep_fx) <= 1e-12).sum()),
        }
    return {"n_sweeps": len(ml), "resamples": resamples, "seed": seed, "metrics": result}


def export_sweep_picker(
    config_path: Path = DEFAULT_CORRIDORS_CONFIG,
    data_dir: Path | None = None,
    git_ref: str | None = None,
    route_audit: Path | None = None,
    model_path: Path = DEFAULT_MODEL,
    published_policy_comparison: Path = DEFAULT_PUBLISHED,
    budget_fractions: tuple[float, ...] = DEFAULT_BUDGETS,
    output_path: Path | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    config, obs_df, weather_df = load_corridor_dataset(config_path, data_dir, git_ref, route_audit=route_audit)
    weather_records = build_weather_lookup(weather_df)
    train_before, test_from, split_meta = resolve_chronological_splits(obs_df.loc[~obs_df["detour_flag"]])
    obs_df, _ = apply_training_free_flow_baseline(obs_df, train_before)
    history_weights, _ = fit_historical_change_weights(obs_df, train_before)
    model, problem = _load_model(model_path, config, train_before, test_from)
    if model is None:
        raise ValueError(problem)

    from .api import TrafficInferenceService

    unused = Path(model_path).parent / "__api_parity_unused__"
    service = TrafficInferenceService(
        model_path=model_path, config_path=config_path, spatial_report_path=unused / "report.json",
        external_val_path=unused / "validation.json", map_dir=unused,
    )

    decisions: dict[tuple[str, str, str], dict[str, Any]] = {}
    last_sentinel: dict[tuple[str, str], pd.Timestamp] = {}

    def on_decision(record: dict[str, Any]) -> None:
        key = (budget_key(record["budget_fraction"]), record["policy"])
        found = {"selected_to_poll": list(record["selected"]), "sentinel": record["sentinel"],
                 "corridor_scores": record["corridor_scores"]}
        if record["policy"] == "optimized_ml":
            request = schedule_api_request({**record, "last_sentinel_at": last_sentinel.get(key)})
            found["api_parity"] = check_api_parity({**found, "api_request": request}, service)["status"]
        decisions[(*key, str(record["snapshot_id"]))] = found
        if record["sentinel"] is not None:
            last_sentinel[key] = record["decision_at"]

    sweeps: dict[tuple[str, str], list[dict[str, Any]]] = {}
    timeline: dict[int, dict[str, Any]] = {}

    def on_sweep(record: dict[str, Any]) -> None:
        key = (budget_key(record["budget_fraction"]), record["policy"])
        at = record["decision_at"]
        timeline.setdefault(record["sweep_index"], {
            "snapshot_id": str(record["snapshot_id"]), "decision_at": _js_time(at),
            "decision_at_beirut": at.tz_convert(LOCAL_TZ).strftime("%Y-%m-%d %H:%M"),
            "interval_minutes": round(float(record["interval_minutes"]), 3), "peak_hour": bool(record["peak_hour"]),
        })
        ages = {lid: max(0.0, (at - obs["req_ts"]).total_seconds() / 60.0)
                for lid, obs in record["pre_decision_cache"].items()}
        sweeps.setdefault(key, []).append({
            "sweep_index": record["sweep_index"], "snapshot_id": str(record["snapshot_id"]),
            "calls": int(record["calls"]), "peak_hour": bool(record["peak_hour"]),
            "terms": sweep_terms(record["legs"]), "legs": record["legs"], "ages": ages,
        })

    rows, meta = replay_corridor_policies(
        config, obs_df, weather_records, model, test_from, budget_fractions=budget_fractions,
        historical_change_weights=history_weights, policies=SWEEP_POLICIES,
        decision_observer=on_decision, sweep_observer=on_sweep,
    )

    published = _published_rows(published_policy_comparison)
    problems, checks = [], {}
    for row in rows:
        key = (budget_key(row["budget_fraction"]), row["policy"])
        reference = published.get(key)
        if reference is None:
            problems.append(f"{key}: no published row")
            continue
        replay_diff = aggregate_mismatches(row, reference)
        rebuilt = aggregate_from_sweeps(sweeps[key])
        sweep_diff = aggregate_mismatches(rebuilt, {column: reference[column] for column in SWEEP_COLUMNS})
        if replay_diff or sweep_diff:
            problems.append(f"{key}: replay differs in {replay_diff}, per-sweep sums differ in {sweep_diff}")
        checks.setdefault(key[0], {})[key[1]] = {
            "status": "matches_published", "replay_columns": len(reference), "per_sweep_columns": list(SWEEP_COLUMNS),
        }
    parity = {k: d["api_parity"] for k, d in decisions.items() if "api_parity" in d}
    bad_parity = sorted(k for k, status in parity.items() if status not in ("api_selection_matches_replay",
                                                                             "not_applicable"))
    if bad_parity:
        problems.append(f"/predict/schedule differs from the replay at {bad_parity[:5]} ({len(bad_parity)} total)")
    if problems:
        raise ValueError("Sweep picker not written: " + "; ".join(problems))

    leg_ids = sorted({leg["leg_id"] for c in config["corridors"] for leg in c["legs"]})
    leg_index = {lid: i for i, lid in enumerate(leg_ids)}
    entries: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for (budget, policy), found in sorted(sweeps.items()):
        out = entries.setdefault(budget, {}).setdefault(policy, [])
        for sweep in sorted(found, key=lambda s: s["sweep_index"]):
            decision = decisions[(budget, policy, sweep["snapshot_id"])]
            wrong = sorted(
                [leg_index[lid], round(parts["outdated"] / parts["supported"], 3)]
                for lid, parts in sweep["legs"].items() if parts["supported"] > 0 and parts["outdated"] > 0
            )
            entry = {
                "calls": sweep["calls"],
                "selected": decision["selected_to_poll"],
                "sentinel": decision["sentinel"],
                "cache_age_min": [None if lid not in sweep["ages"] else round(sweep["ages"][lid], 1)
                                  for lid in leg_ids],
                "terms": sweep["terms"],
                "wrong_legs": wrong,
            }
            if decision["corridor_scores"] is not None and policy == "optimized_ml":
                entry["scores"] = {cid: round(float(v), 1) for cid, v in decision["corridor_scores"].items()}
            if "api_parity" in decision:
                entry["api_parity"] = decision["api_parity"]
            out.append(entry)

    bootstrap = {
        budget: paired_bootstrap([s["terms"] for s in by_policy["optimized_ml"]],
                                 [s["terms"] for s in by_policy["optimized_fixed"]], resamples=resamples)
        for budget, by_policy in entries.items()
    }
    payload = {
        "schema_version": 1,
        "kind": "held_out_sweep_picker",
        "note": "Offline replay of the saved archive with the Stage B replay implementation; zero live provider "
                "requests. Each sweep is scored against that sweep's full reading of every supported leg over the "
                "interval until the next sweep (capped at 360 min), exactly as in results/stage_b.",
        "data_source": {"git_ref": git_ref, "data_dir": None if data_dir is None else repo_relative(data_dir)},
        "corridors_version": config["corridors_version"],
        "graph_version": config["graph_version"],
        "split": {"train_before": train_before.isoformat(), "test_from": test_from.isoformat(), **split_meta},
        "stage_b_model": {"candidate_id": model.get("candidate_id"),
                          "sha256": hashlib.sha256(Path(model_path).read_bytes()).hexdigest()},
        "published_reference": repo_relative(published_policy_comparison),
        "max_snap_minutes": MAX_SNAPSHOT_OFFSET.total_seconds() / 60.0,
        "terms_definition": "Length-minutes (m x min) over the sweep's scoring interval: supported reference, "
                            "outdated (cache materially differs or unknown), unknown (nothing cached), fresh60, "
                            "eta_err (|cached - reference| s x length-min), eta_pct_err, known (cache present).",
        "legs": leg_ids,
        "corridors": {c["corridor_id"]: [leg_index[leg["leg_id"]] for leg in c["legs"]] for c in config["corridors"]},
        "sweeps": [timeline[k] for k in sorted(timeline)],
        "budgets": [budget_key(b) for b in budget_fractions],
        "policies": list(SWEEP_POLICIES),
        "aggregate_check": checks,
        "api_parity": {"checked": len(parity),
                       "matches": sum(s == "api_selection_matches_replay" for s in parity.values()),
                       "not_applicable": sum(s == "not_applicable" for s in parity.values())},
        "bootstrap": {
            "method": "Paired percentile bootstrap over held-out sweeps: the same resampled sweeps for both "
                      "policies, ratio-of-sums metrics recomputed per resample.",
            "caveat": "Consecutive sweeps share cache state, so sweeps are not independent; this interval "
                      "likely understates the uncertainty. Two held-out days only.",
            "by_budget": bootstrap,
        },
        "entries": entries,
    }
    if meta["test_snapshots"] != len(payload["sweeps"]):
        raise ValueError("Sweep timeline does not cover every held-out sweep")
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return payload


def markdown_summary(payload: dict[str, Any]) -> str:
    """The evidence table for docs/SWEEP_PICKER.md, generated from the shipped file."""
    sweeps = payload["sweeps"]
    boot = payload["bootstrap"]
    lines = [
        "# Held-out sweep picker: ML vs fixed rotation per sweep",
        "",
        "Generated by `python -m traffic_sensing.sweep_picker --summary serving/sweep_picker.json`; do not edit by hand.",
        "",
        f"- Sweeps: {len(sweeps)} held-out test sweeps, {sweeps[0]['decision_at_beirut']} to "
        f"{sweeps[-1]['decision_at_beirut']} Beirut (test period from {payload['split']['test_from']}).",
        f"- Model: `{payload['stage_b_model']['candidate_id']}`, sha256 `{payload['stage_b_model']['sha256']}`.",
        f"- Trust checks passed when the file was written: both policies reproduce every column of "
        f"`{payload['published_reference']}` at every budget, and the per-sweep terms add up exactly to its "
        f"{', '.join(SWEEP_COLUMNS)} columns; `/predict/schedule` selected the same corridors as the replay at "
        f"{payload['api_parity']['matches']} of {payload['api_parity']['checked']} ML sweep-budget decisions.",
        f"- Scoring: {payload['note']}",
        "",
        f"## ML - fixed rotation, paired bootstrap 95% CI ({boot['by_budget'][payload['budgets'][0]]['resamples']:,} "
        f"resamples of the {len(sweeps)} sweeps, seed {boot['by_budget'][payload['budgets'][0]]['seed']})",
        "",
        "| Budget | Outdated % ML | Outdated % fixed | Diff (pp) | 95% CI | Sweeps ML lower / fixed lower / tied "
        "| ETA MAE ML (s) | ETA MAE fixed (s) | Diff (s) | 95% CI |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for budget in payload["budgets"]:
        o = boot["by_budget"][budget]["metrics"]["time_weighted_outdated_rate_pct"]
        e = boot["by_budget"][budget]["metrics"]["eta_mae_sec"]
        lines.append(
            f"| {float(budget):.0%} | {o['optimized_ml']:.2f} | {o['optimized_fixed']:.2f} | "
            f"{o['difference_ml_minus_fixed']:+.2f} | [{o['ci95'][0]:+.2f}, {o['ci95'][1]:+.2f}] | "
            f"{o['sweeps_ml_lower']} / {o['sweeps_fixed_lower']} / {o['sweeps_tied']} | "
            f"{e['optimized_ml']:.2f} | {e['optimized_fixed']:.2f} | {e['difference_ml_minus_fixed']:+.2f} | "
            f"[{e['ci95'][0]:+.2f}, {e['ci95'][1]:+.2f}] |"
        )
    lines += [
        "",
        f"Method: {boot['method']}",
        "",
        f"Limit: {boot['caveat']}",
        "",
        "## Use",
        "",
        "In the map (`/map/`), the *Held-out Sweep Picker* card takes any time on 1-2 Dec (Beirut) and a budget, "
        "and shows both policies' decisions and ground truth at the nearest held-out sweep. The same answer is "
        "available at `GET /sweeps/decision?at=2026-12-01T17:30:00%2B02:00&budget=0.35`; `GET /sweeps` lists the "
        "sweeps. Times before the test period, outside 1-2 Dec, or more than 15 min from any sweep are refused "
        "(HTTP 422 with `TRAINING_PERIOD`, `OUTSIDE_HELD_OUT_PERIOD` or `NO_SWEEP_NEARBY`), as is a budget that was "
        "not replayed (`UNSUPPORTED_BUDGET`) and a sweep file built for another model (HTTP 503).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if "--summary" in sys.argv:
        summary = argparse.ArgumentParser()
        summary.add_argument("--summary", type=Path, required=True, help="Print the docs table for this file")
        path = summary.parse_args().summary
        print(markdown_summary(json.loads(path.read_text(encoding="utf-8"))), end="")
        return
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path)
    source.add_argument("--git-ref")
    parser.add_argument("--config", type=Path, default=DEFAULT_CORRIDORS_CONFIG)
    parser.add_argument("--route-audit", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--published", type=Path, default=DEFAULT_PUBLISHED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    payload = export_sweep_picker(
        config_path=args.config, data_dir=args.data_dir, git_ref=args.git_ref, route_audit=args.route_audit,
        model_path=args.model, published_policy_comparison=args.published, output_path=args.output,
    )
    print(json.dumps({
        "sweeps": len(payload["sweeps"]),
        "first": payload["sweeps"][0]["decision_at_beirut"], "last": payload["sweeps"][-1]["decision_at_beirut"],
        "aggregate_check": {b: sorted(p) for b, p in payload["aggregate_check"].items()},
        "api_parity": payload["api_parity"],
        "bootstrap": {b: {m: (v["difference_ml_minus_fixed"], v["ci95"]) for m, v in r["metrics"].items()}
                      for b, r in payload["bootstrap"]["by_budget"].items()},
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
