"""Dual-provider live Beirut corridor collector (Mapbox driving-traffic & Apify Directions) + Open-Meteo weather.

Dry-run by default; pass `--execute` to make live API calls. Automatically enforces per-run
and monthly request limits (for Mapbox) or per-run USD charge caps (for Apify).

Examples:
    python -m traffic_sensing.corridor_collector --provider mapbox --dry-run
    python -m traffic_sensing.corridor_collector --provider mapbox --execute
    python -m traffic_sensing.corridor_collector --provider apify-directions --corridors c01_north_coastal_inbound,c02_south_airport_inbound --max-charge-usd 0.05 --execute
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .apify_runtime import run_dataset
from .network import verified_context

DEFAULT_CORRIDORS_CONFIG = Path(__file__).resolve().parent.parent / "config" / "beirut_corridors.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "beirut_corridors_live"
DEFAULT_APIFY_ACTOR = "boncross~google-maps-directions"
# Monthly Mapbox safety guard (internal runs.jsonl count, UTC month). Mapbox Directions is free up to
# 100,000 requests/month; the guard stays below that to leave headroom for requests runs.jsonl cannot
# see. The collection workflow passes this same value; tests/test_collection_cap.py keeps them equal.
MAPBOX_MONTHLY_REQUEST_CAP = 90_000
OPEN_METEO_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=33.8938&longitude=35.5018"
    "&current=temperature_2m,relative_humidity_2m,precipitation,rain,weather_code,wind_speed_10m"
    "&timezone=UTC"
)
RAIN_WEATHER_CODES = {
    51, 53, 55, 56, 57,
    61, 63, 65, 66, 67,
    80, 81, 82,
    95, 96, 99,
}

OBS_CSV_FIELDS = [
    "snapshot_id",
    "provider",
    "corridors_version",
    "corridor_id",
    "leg_id",
    "leg_index",
    "sector",
    "direction",
    "dominant_highway",
    "request_started_at",
    "available_at",
    "duration_sec",
    "typical_duration_sec",
    "expected_free_flow_sec",
    "distance_m",
    "expected_distance_m",
    "detour_pct",
    "detour_flag",
    "live_speed_kph",
    "live_probe_pct",
    "cong_low",
    "cong_moderate",
    "cong_heavy",
    "cong_severe",
    "cong_unknown",
    "mean_congestion_numeric",
    "bearing_fallback",
    "cost_units",
    "status",
]

WEATHER_CSV_FIELDS = [
    "snapshot_id",
    "captured_at",
    "weather_valid_at",
    "temperature_c",
    "humidity_pct",
    "precipitation_mm",
    "rain_mm",
    "weather_code",
    "wind_speed_kph",
    "rain_condition",
    "weather_missing",
    "source",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def load_local_env(env_path: Path = Path(".env")) -> None:
    """Load key=value pairs from local .env into os.environ without overwriting existing vars."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and not os.environ.get(key):
            os.environ[key] = value


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Strip API tokens and query parameters from logs and stored diagnostics."""
    cleaned = str(text)
    for secret in extra_secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = re.sub(r"pk\.eyJ[A-Za-z0-9._-]+", "[REDACTED]", cleaned)
    cleaned = re.sub(r"apify_api_[A-Za-z0-9_-]+", "[REDACTED]", cleaned)
    cleaned = re.sub(r"(?i)(access_token=)[^&\s\"']+", r"\1[REDACTED]", cleaned)
    cleaned = re.sub(r"(?i)(token=)[^&\s\"']+", r"\1[REDACTED]", cleaned)
    return cleaned


def load_corridors_config(
    config_path: Path = DEFAULT_CORRIDORS_CONFIG,
    selected_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Load and optionally filter `config/beirut_corridors.json`."""
    data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if selected_ids:
        wanted = {item.strip() for item in selected_ids if item.strip()}
        available = {c["corridor_id"] for c in data["corridors"]}
        unknown = wanted - available
        if unknown:
            raise ValueError(f"Unknown corridor IDs: {sorted(unknown)}")
        data = dict(data)
        data["corridors"] = [c for c in data["corridors"] if c["corridor_id"] in wanted]
    if not data["corridors"]:
        raise ValueError("No corridors selected for collection")
    return data


def monthly_provider_requests(runs_jsonl_path: Path, provider: str, month_prefix: str | None = None) -> int:
    """Count total API requests already recorded in `runs.jsonl` for the current UTC YYYY-MM."""
    if not runs_jsonl_path.exists():
        return 0
    prefix = month_prefix or utc_now().strftime("%Y-%m")
    total = 0
    for line in runs_jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("provider") == provider and str(row.get("started_at", "")).startswith(prefix):
            total += int(row.get("requests_made", 0))
    return total


def parse_open_meteo_payload(payload: dict[str, Any], snapshot_id: str, captured_at: str) -> dict[str, Any]:
    """Normalize Open-Meteo `current` response into a compact Beirut weather row."""
    current = payload.get("current") or {}
    if not current or current.get("time") is None:
        return {
            "snapshot_id": snapshot_id,
            "captured_at": captured_at,
            "weather_valid_at": "",
            "temperature_c": "",
            "humidity_pct": "",
            "precipitation_mm": "",
            "rain_mm": "",
            "weather_code": "",
            "wind_speed_kph": "",
            "rain_condition": 0,
            "weather_missing": 1,
            "source": "open-meteo",
        }
    precip = float(current.get("precipitation") or 0.0)
    rain = float(current.get("rain") or 0.0)
    wcode = int(current["weather_code"]) if current.get("weather_code") is not None else -1
    is_rain = int(rain > 0.0 or precip > 0.0 or wcode in RAIN_WEATHER_CODES)
    valid_raw = str(current["time"])
    valid_iso = valid_raw if ("+" in valid_raw or valid_raw.endswith("Z")) else valid_raw + ":00+00:00"
    return {
        "snapshot_id": snapshot_id,
        "captured_at": captured_at,
        "weather_valid_at": valid_iso,
        "temperature_c": current.get("temperature_2m"),
        "humidity_pct": current.get("relative_humidity_2m"),
        "precipitation_mm": precip,
        "rain_mm": rain,
        "weather_code": wcode if wcode >= 0 else "",
        "wind_speed_kph": current.get("wind_speed_10m"),
        "rain_condition": is_rain,
        "weather_missing": 0,
        "source": "open-meteo",
    }


def fetch_open_meteo_weather(
    snapshot_id: str, timeout: int = 15, retries: int = 2
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Fetch free live Beirut weather from Open-Meteo; never fail traffic collection on weather outage."""
    captured_at = utc_now().isoformat()
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        try:
            req = Request(OPEN_METEO_URL, headers={"User-Agent": "beirut-traffic-sensing/1.0"})
            with urlopen(req, timeout=timeout, context=verified_context()) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            return parse_open_meteo_payload(raw, snapshot_id, captured_at), raw
        except Exception:
            if attempt + 1 < attempts:
                time.sleep(2.0)
    return parse_open_meteo_payload({}, snapshot_id, captured_at), None


def build_mapbox_request_url(
    corridor: dict[str, Any],
    token: str,
    bearing_tolerance_deg: int | None = 45,
) -> str:
    """Build Mapbox driving-traffic Directions v5 URL with mid-segment coordinates & bearings."""
    coords = ";".join(f"{cp['lon']},{cp['lat']}" for cp in corridor["checkpoints"])
    params: dict[str, str] = {
        "annotations": "duration,distance,speed,congestion,congestion_numeric",
        "overview": "full",
        "geometries": "polyline6",
        "access_token": token,
    }
    if bearing_tolerance_deg is not None:
        params["bearings"] = ";".join(
            f"{int(cp['bearing_deg']) % 360},{int(bearing_tolerance_deg)}"
            for cp in corridor["checkpoints"]
        )
    return f"https://api.mapbox.com/directions/v5/mapbox/driving-traffic/{coords}?{urlencode(params)}"


def parse_mapbox_corridor_response(
    payload: dict[str, Any],
    corridor: dict[str, Any],
    corridors_version: str,
    snapshot_id: str,
    request_started_at: str,
    available_at: str,
    bearing_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Normalize Mapbox Directions response legs into per-leg observation rows."""
    routes = payload.get("routes") or []
    if not routes:
        raise ValueError(f"Mapbox returned no route for {corridor['corridor_id']}")
    route = routes[0]
    legs = route.get("legs") or []
    expected_legs = corridor["legs"]
    if len(legs) != len(expected_legs):
        raise ValueError(
            f"Mapbox leg count mismatch for {corridor['corridor_id']}: "
            f"expected {len(expected_legs)}, got {len(legs)}"
        )

    route_dur = float(route.get("duration") or 0.0)
    route_typ = route.get("duration_typical")
    typ_scale = (float(route_typ) / route_dur) if (route_typ is not None and route_dur > 0) else None

    rows: list[dict[str, Any]] = []
    for leg_spec, leg in zip(expected_legs, legs):
        dur_sec = round(float(leg["duration"]), 2)
        dist_m = round(float(leg["distance"]), 1)
        exp_dist = float(leg_spec["expected_distance_m"])
        exp_ff = float(leg_spec["expected_free_flow_sec"])

        if leg.get("duration_typical") is not None:
            typ_sec: float | str = round(float(leg["duration_typical"]), 2)
        elif typ_scale is not None:
            typ_sec = round(dur_sec * typ_scale, 2)
        else:
            typ_sec = ""

        detour_pct = round((dist_m - exp_dist) / exp_dist, 4) if exp_dist > 0 else 0.0
        detour_flag = abs(detour_pct) > 0.15
        live_kph = round((dist_m / 1000.0) / (dur_sec / 3600.0), 2) if dur_sec > 0 else ""

        ann = leg.get("annotation") or {}
        cong = ann.get("congestion") or []
        counts = Counter(str(c) for c in cong)
        live_probe_pct = (
            round(sum(1 for c in cong if c != "unknown") / len(cong), 4) if cong else 0.0
        )
        nums = [float(v) for v in (ann.get("congestion_numeric") or []) if v is not None]
        mean_num: float | str = round(sum(nums) / len(nums), 2) if nums else ""

        rows.append(
            {
                "snapshot_id": snapshot_id,
                "provider": "mapbox",
                "corridors_version": corridors_version,
                "corridor_id": corridor["corridor_id"],
                "leg_id": leg_spec["leg_id"],
                "leg_index": leg_spec["leg_index"],
                "sector": corridor["sector"],
                "direction": corridor["direction"],
                "dominant_highway": leg_spec["dominant_highway"],
                "request_started_at": request_started_at,
                "available_at": available_at,
                "duration_sec": dur_sec,
                "typical_duration_sec": typ_sec,
                "expected_free_flow_sec": exp_ff,
                "distance_m": dist_m,
                "expected_distance_m": exp_dist,
                "detour_pct": detour_pct,
                "detour_flag": detour_flag,
                "live_speed_kph": live_kph,
                "live_probe_pct": live_probe_pct,
                "cong_low": counts.get("low", 0),
                "cong_moderate": counts.get("moderate", 0),
                "cong_heavy": counts.get("heavy", 0),
                "cong_severe": counts.get("severe", 0),
                "cong_unknown": counts.get("unknown", 0),
                "mean_congestion_numeric": mean_num,
                "bearing_fallback": bearing_fallback,
                "cost_units": 1,
                "status": "SUCCEEDED",
            }
        )
    return rows


def fetch_mapbox_corridor(
    corridor: dict[str, Any],
    token: str,
    corridors_version: str,
    snapshot_id: str,
    timeout: int = 20,
) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    """Query Mapbox driving-traffic with 45-deg bearing tolerance and safe fallback on NoSegment."""
    attempts = [(45, False), (90, True), (None, True)]
    last_error: Exception | None = None
    requests_used = 0

    for tol, is_fallback in attempts:
        req_started = utc_now().isoformat()
        url = build_mapbox_request_url(corridor, token, bearing_tolerance_deg=tol)
        requests_used += 1
        try:
            req = Request(url, headers={"User-Agent": "beirut-traffic-sensing/1.0"})
            with urlopen(req, timeout=timeout, context=verified_context()) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            avail = utc_now().isoformat()
            if raw.get("code") == "NoSegment" and tol is not None:
                continue
            if raw.get("code") and raw["code"] != "Ok":
                raise RuntimeError(f"Mapbox error code={raw.get('code')}: {raw.get('message', '')}")
            rows = parse_mapbox_corridor_response(
                raw, corridor, corridors_version, snapshot_id, req_started, avail, bearing_fallback=is_fallback
            )
            return rows, {"corridor_id": corridor["corridor_id"], "bearing_fallback": is_fallback, "response": raw}, requests_used
        except HTTPError as err:
            body_text = err.read(2048).decode("utf-8", errors="replace")
            if err.code == 422 and ("NoSegment" in body_text or "bearing" in body_text.lower()) and tol is not None:
                last_error = err
                continue
            raise RuntimeError(
                f"Mapbox HTTP {err.code} for {corridor['corridor_id']}: {redact_secrets(body_text, (token,))}"
            ) from None
        except URLError as err:
            raise RuntimeError(
                f"Mapbox network error for {corridor['corridor_id']}: {redact_secrets(str(err.reason), (token,))}"
            ) from None

    raise RuntimeError(f"Mapbox NoSegment after bearing fallbacks for {corridor['corridor_id']}: {last_error}")


def build_apify_directions_payload(corridors: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a single batch input payload for `boncross~google-maps-directions`."""
    routes = []
    for c in corridors:
        cps = c["checkpoints"]
        routes.append(
            {
                "origin": f"{cps[0]['lat']},{cps[0]['lon']}",
                "destination": f"{cps[-1]['lat']},{cps[-1]['lon']}",
                "waypoints": [f"{cp['lat']},{cp['lon']}" for cp in cps[1:-1]],
            }
        )
    return {"routes": routes, "modes": ["driving"]}


def _parse_duration_sec(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)) and math.isfinite(val):
        return float(val)
    if isinstance(val, dict):
        for k in ("value", "seconds", "durationSeconds"):
            if k in val and isinstance(val[k], (int, float)):
                return float(val[k])
        if "text" in val:
            return _parse_duration_sec(val["text"])
    text = str(val).strip().lower()
    if text.endswith("s") and text[:-1].replace(".", "", 1).isdigit():
        return float(text[:-1])
    total = 0.0
    matched = False
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|m|min|mins|minute|minutes|s|sec|secs|second|seconds)", text):
        matched = True
        v = float(num)
        if unit.startswith("h"):
            total += v * 3600.0
        elif unit.startswith("m"):
            total += v * 60.0
        else:
            total += v
    if matched:
        return total
    try:
        return float(text)
    except ValueError:
        return None


def _parse_distance_m(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)) and math.isfinite(val):
        return float(val)
    if isinstance(val, dict):
        for k in ("value", "meters", "distanceMeters"):
            if k in val and isinstance(val[k], (int, float)):
                return float(val[k])
        if "text" in val:
            return _parse_distance_m(val["text"])
    text = str(val).strip().lower().replace(",", "")
    m = re.match(r"^(\d+(?:\.\d+)?)\s*(km|m)?$", text)
    if m:
        num = float(m.group(1))
        unit = m.group(2)
        return num * 1000.0 if unit == "km" else num
    return None


def parse_apify_directions_items(
    items: list[dict[str, Any]],
    corridors: list[dict[str, Any]],
    corridors_version: str,
    snapshot_id: str,
    request_started_at: str,
    available_at: str,
) -> list[dict[str, Any]]:
    """Normalize Apify `boncross~google-maps-directions` dataset items into per-leg rows."""
    if len(items) < len(corridors):
        raise ValueError(
            f"Apify returned {len(items)} items for {len(corridors)} requested corridors"
        )
    rows: list[dict[str, Any]] = []
    for corridor, item in zip(corridors, items):
        route_obj = item["routes"][0] if isinstance(item.get("routes"), list) and item["routes"] else item
        legs = route_obj.get("legs") or item.get("legs") or []
        expected_legs = corridor["legs"]
        if len(legs) != len(expected_legs):
            raise ValueError(
                f"Apify leg count mismatch for {corridor['corridor_id']}: "
                f"expected {len(expected_legs)}, got {len(legs)}"
            )
        for leg_spec, leg in zip(expected_legs, legs):
            dur_sec = _parse_duration_sec(leg.get("durationInTraffic") or leg.get("duration_in_traffic") or leg.get("duration"))
            dist_m = _parse_distance_m(leg.get("distance"))
            if dur_sec is None or dist_m is None:
                raise ValueError(f"Unparseable duration/distance in Apify leg for {leg_spec['leg_id']}")
            exp_dist = float(leg_spec["expected_distance_m"])
            exp_ff = float(leg_spec["expected_free_flow_sec"])
            detour_pct = round((dist_m - exp_dist) / exp_dist, 4) if exp_dist > 0 else 0.0
            detour_flag = abs(detour_pct) > 0.15
            live_kph = round((dist_m / 1000.0) / (dur_sec / 3600.0), 2) if dur_sec > 0 else ""

            rows.append(
                {
                    "snapshot_id": snapshot_id,
                    "provider": "apify-directions",
                    "corridors_version": corridors_version,
                    "corridor_id": corridor["corridor_id"],
                    "leg_id": leg_spec["leg_id"],
                    "leg_index": leg_spec["leg_index"],
                    "sector": corridor["sector"],
                    "direction": corridor["direction"],
                    "dominant_highway": leg_spec["dominant_highway"],
                    "request_started_at": request_started_at,
                    "available_at": available_at,
                    "duration_sec": round(dur_sec, 2),
                    "typical_duration_sec": "",
                    "expected_free_flow_sec": exp_ff,
                    "distance_m": round(dist_m, 1),
                    "expected_distance_m": exp_dist,
                    "detour_pct": detour_pct,
                    "detour_flag": detour_flag,
                    "live_speed_kph": live_kph,
                    "live_probe_pct": "",
                    "cong_low": "",
                    "cong_moderate": "",
                    "cong_heavy": "",
                    "cong_severe": "",
                    "cong_unknown": "",
                    "mean_congestion_numeric": "",
                    "bearing_fallback": False,
                    "cost_units": 1 if leg_spec["leg_index"] == 0 else 0,
                    "status": "SUCCEEDED",
                }
            )
    return rows


def append_csv_rows(csv_path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def collect_snapshot(
    provider: str,
    config_path: Path = DEFAULT_CORRIDORS_CONFIG,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    corridor_ids: list[str] | None = None,
    execute: bool = False,
    max_requests_per_run: int = 80,
    max_monthly_requests: int = MAPBOX_MONTHLY_REQUEST_CAP,
    max_charge_usd: float = 0.05,
    apify_actor: str = DEFAULT_APIFY_ACTOR,
    max_workers: int = 5,
) -> dict[str, Any]:
    """Plan or execute one multi-corridor Beirut traffic + Open-Meteo weather snapshot."""
    load_local_env()
    config = load_corridors_config(config_path, corridor_ids)
    corridors = config["corridors"]
    corridors_version = config["corridors_version"]
    snapshot_id = utc_now().strftime("%Y%m%dT%H%M%SZ")

    output_dir = Path(output_dir)
    runs_jsonl = output_dir / "runs.jsonl"
    month_used = monthly_provider_requests(runs_jsonl, provider)

    if provider == "mapbox":
        if len(corridors) > max_requests_per_run:
            raise ValueError(
                f"Planned {len(corridors)} Mapbox requests exceeds --max-requests-per-run={max_requests_per_run}"
            )
        if month_used + len(corridors) > max_monthly_requests:
            raise ValueError(
                f"Mapbox monthly safety cap reached: {month_used} used + {len(corridors)} > {max_monthly_requests}"
            )
    elif provider == "apify-directions":
        if max_charge_usd <= 0:
            raise ValueError("--max-charge-usd must be positive")
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    plan_summary = {
        "snapshot_id": snapshot_id,
        "provider": provider,
        "corridors_version": corridors_version,
        "corridor_count": len(corridors),
        "total_legs": sum(len(c["legs"]) for c in corridors),
        "monthly_requests_used_before": month_used,
        "max_monthly_requests": max_monthly_requests if provider == "mapbox" else None,
        "max_charge_usd": max_charge_usd if provider == "apify-directions" else 0.0,
        "executed": bool(execute),
    }

    if not execute:
        sample = (
            build_mapbox_request_url(corridors[0], "<REDACTED_TOKEN>", 45)
            if provider == "mapbox"
            else build_apify_directions_payload(corridors[:2])
        )
        return {**plan_summary, "sample_request": sample}

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    weather_row, weather_raw = fetch_open_meteo_weather(snapshot_id)
    append_csv_rows(output_dir / "weather.csv", WEATHER_CSV_FIELDS, [weather_row])

    all_obs_rows: list[dict[str, Any]] = []
    raw_payload: dict[str, Any] = {
        "snapshot_id": snapshot_id,
        "provider": provider,
        "corridors_version": corridors_version,
        "weather": weather_raw,
        "results": [],
    }
    started_at = utc_now().isoformat()
    requests_made = 0
    errors: list[str] = []

    if provider == "mapbox":
        token = os.environ.get("MAPBOX_ACCESS_TOKEN", "").strip()
        if not token:
            raise RuntimeError("Set MAPBOX_ACCESS_TOKEN in .env or environment before --execute")
        verified_context()

        def _fetch_one(corridor: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any] | None, int, str | None]:
            try:
                rows, raw_entry, req_count = fetch_mapbox_corridor(
                    corridor, token, corridors_version, snapshot_id
                )
                return rows, raw_entry, req_count, None
            except Exception as err:
                return [], None, 1, redact_secrets(str(err), (token,))

        worker_count = max(1, min(int(max_workers), len(corridors))) if corridors else 1
        if worker_count == 1:
            outcomes = [_fetch_one(c) for c in corridors]
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                outcomes = list(pool.map(_fetch_one, corridors))
        for rows, raw_entry, req_count, err_msg in outcomes:
            all_obs_rows.extend(rows)
            if raw_entry is not None:
                raw_payload["results"].append(raw_entry)
            requests_made += req_count
            if err_msg is not None:
                errors.append(err_msg)
        raw_file = raw_dir / f"{snapshot_id}_mapbox.json"
        raw_file.write_text(json.dumps(raw_payload, separators=(",", ":")), encoding="utf-8")

    else:  # apify-directions
        token = os.environ.get("APIFY_TOKEN", "").strip()
        if not token:
            raise RuntimeError("Set APIFY_TOKEN in .env or environment before --execute")
        payload = build_apify_directions_payload(corridors)
        apify_raw_file = raw_dir / f"{snapshot_id}_apify_directions.json"
        meta = run_dataset(
            apify_actor,
            payload,
            apify_raw_file,
            token,
            max_charge_usd=max_charge_usd,
            run_timeout=180,
        )
        requests_made = 1
        items = json.loads(apify_raw_file.read_text(encoding="utf-8"))
        all_obs_rows = parse_apify_directions_items(
            items,
            corridors,
            corridors_version,
            snapshot_id,
            meta["request_started_at"],
            meta.get("available_at", meta["response_received_at"]),
        )
        raw_file = apify_raw_file

    append_csv_rows(output_dir / "observations.csv", OBS_CSV_FIELDS, all_obs_rows)
    run_record = {
        "snapshot_id": snapshot_id,
        "provider": provider,
        "started_at": started_at,
        "finished_at": utc_now().isoformat(),
        "corridors_version": corridors_version,
        "corridors_requested": len(corridors),
        "requests_made": requests_made,
        "legs_saved": len(all_obs_rows),
        "weather_missing": weather_row["weather_missing"],
        "errors": errors,
        "raw_file": str(raw_file.name),
    }
    with runs_jsonl.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(run_record) + "\n")

    if not all_obs_rows and errors:
        raise RuntimeError(f"All corridor requests failed: {errors[0]}")

    return {**plan_summary, "executed": True, "requests_made": requests_made, "legs_saved": len(all_obs_rows), "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("mapbox", "apify-directions"), default="mapbox")
    parser.add_argument("--config", type=Path, default=DEFAULT_CORRIDORS_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--corridors", help="Comma-separated corridor IDs (defaults to all configured corridors)")
    parser.add_argument("--max-requests-per-run", type=int, default=80)
    parser.add_argument("--max-monthly-requests", type=int, default=MAPBOX_MONTHLY_REQUEST_CAP)
    parser.add_argument("--max-workers", type=int, default=5)
    parser.add_argument("--max-charge-usd", type=float, default=0.05)
    parser.add_argument("--apify-actor", default=DEFAULT_APIFY_ACTOR)
    parser.add_argument("--dry-run", action="store_true", help="Print plan without making API requests")
    parser.add_argument("--execute", action="store_true", help="Actually execute live API calls")
    args = parser.parse_args()

    selected = args.corridors.split(",") if args.corridors else None
    do_execute = bool(args.execute and not args.dry_run)
    try:
        result = collect_snapshot(
            provider=args.provider,
            config_path=args.config,
            output_dir=args.output,
            corridor_ids=selected,
            execute=do_execute,
            max_requests_per_run=args.max_requests_per_run,
            max_monthly_requests=args.max_monthly_requests,
            max_charge_usd=args.max_charge_usd,
            apify_actor=args.apify_actor,
            max_workers=args.max_workers,
        )
    except (OSError, ValueError, RuntimeError) as err:
        parser.exit(1, f"Corridor collection error: {err}\n")

    print(json.dumps(result, indent=2))
    if not do_execute:
        print("Dry run only. Pass --execute to fetch live Beirut traffic & weather.")


if __name__ == "__main__":
    main()
