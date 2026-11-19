"""Normalize complete captures and generate refresh labels with available weather."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .collected import (normalize_traffic, normalize_weather,
                        read_capture, timestamp, weather_context)
from .history import HISTORY_FEATURES, HISTORY_SETTINGS, historical_features
from .observation_time import freshness_at

BASE_FEATURES = ["age_minutes", "last_speed_level", "last_observed_change",
                 "hour_sin", "hour_cos", "day_of_week"]
COMPACT_WEATHER_FEATURES = ["rain_condition", "rain_onset", "weather_age_minutes", "weather_missing"]
FEATURE_SETS = {"without_weather": BASE_FEATURES,
                "with_history": BASE_FEATURES + HISTORY_FEATURES,
                "with_weather": BASE_FEATURES + HISTORY_FEATURES + COMPACT_WEATHER_FEATURES}
REAL_FEATURES = FEATURE_SETS["with_weather"]
FEATURE_SCHEMA_VERSION = 3  # Source-aware age; retrain old collection-time-only artifacts.


def decision_features(cached, previous, decision, context, profile=None):
    local = decision.tz_convert("Asia/Beirut")
    hour = local.hour + local.minute / 60
    return {"age_minutes": (decision - timestamp(freshness_at(cached))).total_seconds() / 60,
            "last_speed_level": cached["speed_level"],
            "last_observed_change": cached["speed_level"] - previous["speed_level"] if previous else 0,
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24), "day_of_week": local.dayofweek, **context,
            **(profile or {"historical_busy_rate": np.nan, "historical_change_risk": np.nan,
                          "history_support_days": 0})}


def build_examples(traffic, weather):
    """Labels exist only at actually collected target intervals, never interpolated.

    Each target is paired with up to four possible cached observations (1/2/4/8
    records back). Features use only information available before the target request.
    Geometry changes are new interval identities; no road matching is fabricated.
    """
    by_interval = defaultdict(list)
    for row in traffic:
        by_interval[row["interval_id"]].append(row)
    examples = []
    for interval, records in by_interval.items():
        records.sort(key=lambda r: timestamp(r["capture_at"]))
        for target in records:
            decision = timestamp(target.get("request_started_at") or target["capture_at"])
            history = [r for r in records if timestamp(r["available_at"]) < decision]
            context = weather_context(weather, decision)
            for distance in [1, 2, 4, 8]:
                if len(history) < distance:
                    continue
                cached = history[-distance]
                previous = history[-distance - 1] if len(history) > distance else None
                examples.append({"decision_at": decision.isoformat(),
                    "label_available_at": target["available_at"], "interval_id": interval,
                    "refresh_needed": int(target["speed_level"] != cached["speed_level"]),
                    **decision_features(cached, previous, decision, context,
                                        historical_features(records, cached, decision))})
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, default=Path("outputs/captures"))
    parser.add_argument("--output", type=Path, default=Path("outputs/collected"))
    args = parser.parse_args()
    traffic, weather, reports = [], [], []
    for metadata_path in sorted(args.captures.glob("*.metadata.json")):
        path = metadata_path.with_name(metadata_path.name.replace(".metadata.json", ".json"))
        if not path.exists():
            reports.append({"file": str(path), "skipped": "No complete Dataset response"})
            continue
        try:
            data, meta, _, _ = read_capture(path)
            actor = meta["actor"].replace("/", "~")
            if actor == "romy~google-maps-traffic-scraper":
                rows, report = normalize_traffic(data, meta)
                traffic.extend(rows)
            elif actor == "epctex~weather-scraper":
                rows, report = normalize_weather(data, meta)
                weather.extend(rows)
            else:
                continue
            reports.append({"file": str(path), "accepted": len(rows), **report})
        except (ValueError, KeyError, TypeError) as error:
            reports.append({"file": str(path), "skipped": str(error)})
    if not traffic:
        parser.error("No usable traffic intervals. Capture repeated current snapshots with metadata first.")
    # Duplicate imported snapshots must not create fake repeats or extra labels.
    traffic = list({(r["interval_id"], r["capture_at"], r["available_at"]): r for r in traffic}.values())
    weather = list({(r["city"], r["valid_at"], r["available_at"]): r for r in weather}.values())
    examples = build_examples(traffic, weather)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(traffic).to_csv(args.output / "traffic_intervals.csv", index=False)
    pd.DataFrame(weather, columns=["valid_at", "available_at", "city", "country",
        "temperature_c", "humidity_percent", "wind_speed_metric", "rain_condition",
        "condition_text", "source"]).to_csv(args.output / "weather.csv", index=False)
    pd.DataFrame(examples, columns=["decision_at", "label_available_at", "interval_id",
                                  "refresh_needed"] + REAL_FEATURES).to_csv(args.output / "training_examples.csv", index=False)
    report = {"captures": reports, "traffic_rows": len(traffic), "weather_rows": len(weather),
              "training_examples": len(examples), "features": REAL_FEATURES,
              "feature_schema_version": FEATURE_SCHEMA_VERSION, "history_settings": HISTORY_SETTINGS,
              "limitations": ["Exact geometry identities, not matched directed roads",
                  "Target is a change in collected source category, not physical ground truth",
                  "Only collected target times have labels; policy-dependent sampling bias can remain",
                  "Real-time capability of traffic source requires pilot verification"]}
    (args.output / "preparation_report.json").write_text(json.dumps(report, indent=2))
    print(f"Prepared {len(traffic)} traffic intervals, {len(weather)} weather rows, {len(examples)} labeled examples")
    print(f"Review {args.output / 'preparation_report.json'} before training")


if __name__ == "__main__":
    main()
