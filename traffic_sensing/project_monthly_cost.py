"""Project requested tile/start charges from saved policy decisions. No provider requests or bills inferred."""
import argparse
from collections import defaultdict
import csv
from decimal import Decimal
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from .cost_accounting import money
from .graph_replay import utc
from .route_candidates import write_csv

LOCAL = ZoneInfo("Asia/Beirut")


def project(study, tile_price, month_days=30, start_price=None, phase="test"):
    study = Path(study)
    report = json.loads((study / "report.json").read_text())
    raw = json.loads((study / "input_dataset.json").read_text())
    if raw["cost_unit"] != "fetched_tile_units" or any(a["kind"] != "tile_patch" for a in raw["actions"]):
        raise ValueError("USD projection requires physical tile-patch actions and fetched_tile_units, not additive route units")
    tile_price = money(tile_price)
    start_price = money(start_price, optional=True)
    if type(month_days) is not int or month_days < 1 or phase not in {"test", "validation", "all"}:
        raise ValueError("Use a positive month length and a declared evaluation phase")
    cutoffs = report.get("cutoffs", {})
    if phase != "all" and not cutoffs:
        raise ValueError("This replay has no train/test split; use --phase all for an explicitly non-held-out projection")
    def in_phase(at, selected_phase=phase):
        if selected_phase == "all":
            return True
        if selected_phase == "validation":
            return utc(cutoffs["train_before"]) <= at < utc(cutoffs["test_from"])
        return at >= utc(cutoffs["test_from"])
    dates = sorted({at.astimezone(LOCAL).date().isoformat() for value in raw["decision_times"]
                    if in_phase(at := utc(value))})
    if not dates:
        raise ValueError("No scheduled days in this projection phase")
    with (study / "query_log.csv").open(newline="") as f:
        events = list(csv.DictReader(f))
    actions = {a["query_id"]: a for a in raw["actions"]}
    grouped = defaultdict(list)
    for row in events:
        if phase != "all" and row.get("phase") != phase:
            continue
        grouped[(row["policy"], int(row["budget_units"]), row.get("phase", "all"), row.get("pool", "optimized"))].append(row)
    summaries = [r for r in report["results"] if phase == "all" or r.get("phase") == phase]
    projected, daily = [], []
    for summary in summaries:
        key = (summary["policy"], summary["budget_units"], summary.get("phase", "all"), summary.get("pool", "optimized"))
        selected = grouped.get(key, [])
        counts, seen = defaultdict(lambda: [0, 0]), set()
        for event in selected:
            identity = (event["requested_at"], event["query_id"])
            if identity in seen:
                raise ValueError("A physical acquisition action is charged twice in a policy replay")
            seen.add(identity)
            action = actions[event["query_id"]]
            units = int(event["reserved_units"])
            if units != action["cost_units"]:
                raise ValueError("Policy event disagrees with its physical tile reservation")
            day = utc(event["requested_at"]).astimezone(LOCAL).date().isoformat()
            if day not in dates:
                raise ValueError("Selected event is outside the declared phase")
            counts[day][0] += units
            counts[day][1] += 1
        summary_phase = summary.get("phase", "all") if phase == "all" else phase
        phase_dates = sorted({at.astimezone(LOCAL).date().isoformat() for v in raw["decision_times"]
                              if in_phase(at := utc(v), summary_phase)})
        for day in phase_dates:
            units, starts = counts[day]
            daily.append({"policy": key[0], "budget_units": key[1], "phase": key[2], "pool": key[3],
                          "date": day, "requested_tile_units": units, "actor_starts": starts,
                          "tile_charge_estimate_usd": str(tile_price * units)})
        units, starts = sum(v[0] for v in counts.values()), sum(v[1] for v in counts.values())
        factor = Decimal(month_days) / len(phase_dates)
        row = {"policy": key[0], "budget_units": key[1], "phase": key[2], "pool": key[3],
            "observed_scheduled_days": len(phase_dates), "month_days": month_days,
            "requested_tile_units": units, "actor_starts": starts,
            "average_requested_tiles_per_day": units / len(phase_dates),
            "projected_month_tile_charge_usd": str(tile_price * units * factor),
            "projected_month_start_charge_usd": str(start_price * starts * factor) if start_price is not None else None,
            "mean_fresh_target_fraction": summary.get("mean_fresh_target_fraction"),
            "mean_policy_unknown_fraction": summary.get("mean_policy_unknown_fraction"),
            "reference_conditioned_unknown_or_disagree_fraction": summary.get("reference_conditioned_unknown_or_disagree_fraction"),
            "mean_reference_supported_fraction": summary.get("mean_reference_supported_fraction"),
            "detected_change_length_fraction": summary.get("detected_change_length_fraction"),
            "missing_recorded_responses": summary.get("attempt_status_counts", {}).get("MISSING_RECORDED_RESPONSE", 0),
            "model_candidate": summary.get("model_candidate"),
            "selected_on_validation": summary.get("allowance_per_day_equivalent") == report.get("operating_point", {}).get("selected_allowance_per_day_equivalent")
                and key[0] == "learned" and key[3] == "optimized"}
        projected.append(row)
    return {"data_mode": raw["data_mode"], "observation_unit": raw.get("observation_unit", "directed_edge"),
        "phase": phase, "tile_price_usd": str(tile_price), "actor_start_price_usd": str(start_price) if start_price is not None else None,
        "model_has_sufficient_training_data": report.get("model", {}).get("data_sufficient_for_selection"),
        "projection_scope": "Same sampled schedule/region/action pool as the saved study, not an extrapolation from peak windows to 24/7",
        "unpriced_components": ["weather", "applicable platform/storage/transfer charges", "subscription/tax/credits", *([] if start_price is not None else ["actor starts"])],
        "all_in_bill_verified": False, "network_requests": 0, "results": projected}, daily


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--tile-price-usd", required=True, help="Explicit assumed price per tile, not per 1,000")
    parser.add_argument("--actor-start-price-usd")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--phase", choices=("test", "validation", "all"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Choose a new output directory")
        report, daily = project(args.study, args.tile_price_usd, args.days, args.actor_start_price_usd, args.phase)
        args.output.mkdir(parents=True)
        (args.output / "report.json").write_text(json.dumps(report, indent=2))
        write_csv(args.output / "monthly_cost.csv", list(report["results"][0]) if report["results"] else ["policy"], report["results"])
        write_csv(args.output / "daily_requests.csv", list(daily[0]) if daily else ["policy"], daily)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Monthly projection failed: {error}\n")
    print(f"Saved {len(report['results'])} policy projections; assumed tile charges only, not finalized bills. No provider requests.")


if __name__ == "__main__":
    main()
