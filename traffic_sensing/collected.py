"""Normalize Actor captures and build weather features available at decision time."""
import hashlib
import json
import math
import re
from pathlib import Path
import numpy as np
import pandas as pd
from .observation_time import capture_clocks, freshness_at

WEATHER_FEATURES = ["temperature_c", "humidity_percent", "wind_speed_metric",
                    "rain_condition", "rain_onset", "weather_age_minutes", "weather_missing"]


def timestamp(value):
    parsed = pd.Timestamp(value)
    if pd.isna(parsed) or parsed.tzinfo is None:
        raise ValueError("Timestamps must include a timezone")
    return parsed.tz_convert("UTC")


def read_capture(path):
    path = Path(path)
    metadata = json.loads(path.with_suffix(".metadata.json").read_text())
    started = timestamp(metadata["request_started_at"])
    available = timestamp(metadata.get("available_at", metadata["response_received_at"]))
    if available < started:
        raise ValueError("Availability cannot precede collection")
    return json.loads(path.read_text()), metadata, started, available


def normalize_traffic(data, metadata):
    if metadata.get("actor", "").replace("/", "~") != "romy~google-maps-traffic-scraper":
        raise ValueError("Unexpected traffic Actor")
    if metadata.get("input", {}).get("seconds") != -1:
        raise ValueError("Weekly-pattern traffic is not a live-reference capture")
    started = timestamp(metadata["request_started_at"])
    available = timestamp(metadata.get("available_at", metadata["response_received_at"]))
    if available < started:
        raise ValueError("Availability cannot precede collection")
    inputs = metadata["input"]
    action_key = {k: inputs[k] for k in ["lat", "lon", "zoom", "radius"] if k in inputs}
    action_id = "area-" + hashlib.sha256(json.dumps(action_key, sort_keys=True).encode()).hexdigest()[:16]
    radius = int(inputs.get("radius", 0))
    rows, conflicts = {}, set()
    report = {"ignored": 0, "duplicate_intervals": 0, "conflicting_intervals": 0}

    def visit(item, collection_metadata=None):
        if isinstance(item, list):
            for value in item:
                visit(value, collection_metadata)
            return
        if not isinstance(item, dict):
            report["ignored"] += 1
            return
        if item.get("type") == "FeatureCollection":
            # A conflicting advertised data mode must not silently become a live label.
            week = item.get("metadata", {}).get("seconds_in_week", -1)
            if week != -1:
                raise ValueError("Response advertises weekly-pattern traffic, not current traffic")
            for feature in item.get("features", []):
                visit(feature, item.get("metadata", {}))
            return
        if "geojson" in item:
            visit(item["geojson"], collection_metadata)
            return
        geometry, properties = item.get("geometry") or {}, item.get("properties") or {}
        if not isinstance(geometry, dict) or not isinstance(properties, dict):
            report["ignored"] += 1
            return
        coordinates = geometry.get("coordinates", [])
        lines = [coordinates] if geometry.get("type") == "LineString" else coordinates
        valid = (geometry.get("type") in {"LineString", "MultiLineString"}
                 and isinstance(lines, list) and bool(lines))
        try:
            valid = valid and all(len(line) >= 2 and all(
                len(p) >= 2 and all(isinstance(c, (int, float)) and math.isfinite(c) for c in p[:2])
                and -180 <= p[0] <= 180 and -90 <= p[1] <= 90 for p in line) for line in lines)
            level = int(properties["speed_level"])
            valid = valid and str(properties["speed_level"]) in {"1", "2", "3", "4", "6"}
        except (KeyError, ValueError, TypeError):
            valid = False
        if not valid:
            report["ignored"] += 1
            return
        canonical = {"type": geometry["type"], "coordinates": [
            [[float(p[0]), float(p[1])] for p in line] for line in lines]}
        # An exact geometry identity, NOT a road ID or verified traffic direction.
        key = "geometry-" + hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()[:20]
        timing = capture_clocks(metadata, properties, collection_metadata)
        if key in conflicts:
            return
        if key in rows:
            previous = rows[key]
            if timing["source_observation_time_verified"] and previous["source_observation_time_verified"]:
                difference = freshness_at(timing) - freshness_at(previous)
                if difference.total_seconds() < 0:
                    report["duplicate_intervals"] += 1
                    return
                if difference.total_seconds() > 0:
                    del rows[key]
            if key in rows:
                if rows[key]["speed_level"] != level:
                    del rows[key]
                    conflicts.add(key)
                    report["conflicting_intervals"] += 1
                else:
                    report["duplicate_intervals"] += 1
                return
        rows[key] = {"interval_id": key, "capture_at": timing["response_received_at"], **timing,
                     "speed_level": level,
                     "action_id": action_id, "expected_tiles": (2 * radius + 1) ** 2,
                     "actor_input": json.dumps(inputs),
                     "direction": "unverified", "geometry": json.dumps(geometry),
                     "source": "romy/google-maps-traffic-scraper"}
    visit(data)
    return list(rows.values()), report


def scalar(value):
    # Daily strings such as '24/16' must not become point observations.
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def normalize_weather(data, metadata, city="Beirut", country="Lebanon"):
    if metadata.get("actor", "").replace("/", "~") != "epctex~weather-scraper":
        raise ValueError("Unexpected weather Actor")
    inputs = metadata.get("input", {})
    if inputs.get("units") != "metric" or inputs.get("timeFrame") != "today":
        raise ValueError("Current-weather adapter requires explicit metric units and today timeframe")
    available = timestamp(metadata.get("available_at", metadata["response_received_at"]))
    rows, ignored = [], 0
    for item in data if isinstance(data, list) else [data]:
        if not isinstance(item, dict):
            ignored += 1
            continue
        if str(item.get("city", "")).casefold() != city.casefold() or str(item.get("country", "")).casefold() != country.casefold():
            ignored += 1
            continue
        try:
            valid_at = timestamp(item["time"])
        except (KeyError, ValueError, TypeError):
            ignored += 1
            continue
        temperature = scalar(item.get("temperature"))
        humidity = scalar(item.get("humidity"))
        wind = scalar(item.get("windSpeed"))
        condition = item.get("forecast")
        if (temperature is None or valid_at > available or humidity is not None and not 0 <= humidity <= 100
                or wind is not None and wind < 0):
            ignored += 1
            continue
        # Text is a condition indicator, NOT precipitation mm/h or probability.
        rain = (int(bool(re.search(r"\b(rain|showers?|thunderstorms?|drizzle)\b", condition, re.I)))
                if isinstance(condition, str) and condition.strip() else np.nan)
        rows.append({"valid_at": valid_at.isoformat(), "available_at": available.isoformat(),
                     "city": city, "country": country, "temperature_c": temperature,
                     "humidity_percent": humidity, "wind_speed_metric": wind,
                     "rain_condition": rain, "condition_text": condition,
                     "source": "epctex/weather-scraper"})
    return rows, {"ignored": ignored}


def weather_context(rows, decision_at, max_age_minutes=90):
    """Backward availability join; forecasts and stale weather never become current facts."""
    decision = timestamp(decision_at)
    eligible = [r for r in rows if timestamp(r["available_at"]) <= decision
                and timestamp(r["valid_at"]) <= decision]
    eligible.sort(key=lambda r: (timestamp(r["valid_at"]), timestamp(r["available_at"])))
    missing = dict.fromkeys(WEATHER_FEATURES, np.nan)
    missing["weather_missing"] = 1
    if not eligible:
        return missing
    latest = eligible[-1]
    age = (decision - timestamp(latest["valid_at"])).total_seconds() / 60
    if age > max_age_minutes:
        return missing
    result = {key: latest.get(key, np.nan) for key in WEATHER_FEATURES[:4]}
    result.update(weather_age_minutes=age, weather_missing=0, rain_onset=np.nan)
    previous = next((r for r in reversed(eligible[:-1])
                     if timestamp(r["valid_at"]) < timestamp(latest["valid_at"])), None)
    if previous and (timestamp(latest["valid_at"]) - timestamp(previous["valid_at"])).total_seconds() <= max_age_minutes * 60:
        before, after = previous.get("rain_condition"), latest.get("rain_condition")
        if before in (0, 1) and after in (0, 1):
            result["rain_onset"] = int(before == 0 and after == 1)
    return result
