"""Stream historical Tari'ak points through the study polygon. No network calls.

These are vehicle speed samples, not Google traffic categories or live captures.
Weather joins, when requested, are explicitly retrospective reanalysis joins.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from shapely import intersects_xy
from shapely.geometry import mapping, shape

from .region import DEFAULT_REGION, load_region

DATASET_URL = "https://huggingface.co/datasets/tari2ak/lebanon-traffic-dataset"
MIRROR_URL = "https://github.com/ramikay/lebanon-traffic-dataset"
PUBLISHER_SHA256 = "1651cbeb16c09320534a540ca5b26c15668d3f69d59a14e3f0d9384b7bb1be6c"
WEATHER_COLUMNS = ["precipitation_mm_previous_hour", "rain_previous_hour", "rain_onset_previous_hour"]
LOCAL = "Asia/Beirut"


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def columns_for(columns):
    names = {re.sub(r"\s+", " ", name).strip().lower(): name for name in columns}
    aliases = {"date": ["date"], "time": ["time"], "coordinate": ["coordinate (lon, lat)"],
               "course": ["course"], "velocity": ["velocity"],
               "street": ["osm id", "streetid", "street id"]}
    result = {}
    for field, choices in aliases.items():
        match = next((names[name] for name in choices if name in names), None)
        if match is None:
            raise ValueError(f"Missing Tari'ak {field} column; found {list(columns)}")
        result[field] = match
    return result


def read_weather(path):
    frame = pd.read_csv(path)
    required = ["valid_at_utc", *WEATHER_COLUMNS]
    if any(column not in frame for column in required):
        raise ValueError(f"Weather CSV requires {required}")
    times = pd.to_datetime(frame.valid_at_utc, utc=True, errors="coerce")
    if times.isna().any() or times.duplicated().any():
        raise ValueError("Weather hours must be valid and unique")
    if not times.eq(times.dt.floor("h")).all():
        raise ValueError("Weather must be hourly, with timestamps at the hour ending the rain interval")
    frame = frame[WEATHER_COLUMNS].copy()
    frame.index = times
    return frame.sort_index()


def import_dataset(velocities, streets, output, region=DEFAULT_REGION, weather=None,
                   chunksize=100_000, expected_sha256=None):
    velocities, streets, output = Path(velocities), Path(streets), Path(output)
    if chunksize < 1:
        raise ValueError("Chunk size must be positive")
    if output.exists():
        raise ValueError(f"Output already exists; choose a new directory: {output}")
    with velocities.open() as stream:
        if stream.readline().startswith("version https://git-lfs.github.com/spec"):
            raise ValueError("Input is a Git LFS pointer, not the traffic CSV; download the actual data file")
    digest = file_hash(velocities)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("Traffic CSV checksum differs from the expected checksum")
    region_data = load_region(region)
    extent = shape(next(f["geometry"] for f in region_data["features"]
                        if f.get("properties", {}).get("role") == "monitoring_extent"))
    if not extent.is_valid:
        raise ValueError("Invalid monitoring polygon")
    weather_frame = read_weather(weather) if weather else None
    header = columns_for(pd.read_csv(velocities, nrows=0).columns)
    street_data = json.loads(streets.read_text())
    if street_data.get("type") != "FeatureCollection":
        raise ValueError("Streets must be a GeoJSON FeatureCollection")
    output.mkdir(parents=True)
    counts, road_days, road_first, road_last = Counter(), Counter(), {}, {}
    first_local = last_local = None
    west, south, east, north = extent.bounds
    csv_path = output / "traffic_points.csv"
    offset, write_header = 0, True
    for raw in pd.read_csv(velocities, dtype=str, keep_default_na=False, chunksize=chunksize):
        counts["input_rows"] += len(raw)
        raw.index = range(offset + 2, offset + 2 + len(raw))
        offset += len(raw)
        coords = raw[header["coordinate"]].str.strip().str.strip("()[]").str.split(",", expand=True)
        if coords.shape[1] != 2:
            # Invalid coordinate strings must not shift the CSV schema or select a wrong point.
            coords = coords.reindex(columns=[0, 1]).where(
                raw[header["coordinate"]].str.count(",").eq(1))
        lon = pd.to_numeric(coords[0], errors="coerce")
        lat = pd.to_numeric(coords[1], errors="coerce")
        valid = lon.between(-180, 180) & lat.between(-90, 90)
        counts["invalid_coordinates"] += int((~valid).sum())
        boxed = valid & lon.between(west, east) & lat.between(south, north)
        inside = pd.Series(False, index=raw.index)
        inside.loc[boxed] = intersects_xy(extent, lon[boxed].to_numpy(), lat[boxed].to_numpy())
        counts["outside_region"] += int((valid & ~inside).sum())
        raw, lon, lat = raw.loc[inside], lon.loc[inside], lat.loc[inside]
        speed = pd.to_numeric(raw[header["velocity"]], errors="coerce")
        street_ids = raw[header["street"]].str.strip()
        valid = np.isfinite(speed) & speed.ge(0) & street_ids.ne("")
        counts["invalid_speed_or_missing_street"] += int((~valid).sum())
        raw, lon, lat, speed, street_ids = [item.loc[valid] for item in (raw, lon, lat, speed, street_ids)]
        local = pd.to_datetime(raw[header["date"]] + " " + raw[header["time"]],
                               format="%Y-%m-%d %H:%M:%S", errors="coerce")
        utc = local.dt.tz_localize(LOCAL, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
        counts["invalid_local_timestamp"] += int(local.isna().sum())
        counts["ambiguous_or_nonexistent_local_time"] += int((local.notna() & utc.isna()).sum())
        valid = utc.notna()
        raw, lon, lat, speed, street_ids, utc, local = [
            item.loc[valid] for item in (raw, lon, lat, speed, street_ids, utc, local)]
        course = pd.to_numeric(raw[header["course"]], errors="coerce")
        course = course.where(course.between(0, 360))
        counts["retained_rows"] += len(raw)
        counts["retained_unknown_course"] += int(course.isna().sum())
        points = pd.DataFrame({"source_record_number": raw.index, "date_local": raw[header["date"]],
            "time_local": raw[header["time"]], "observed_at_utc": utc, "longitude": lon, "latitude": lat,
            "course_degrees": course, "speed_mps": speed, "speed_kmh": speed * 3.6,
            "source_street_id": street_ids})
        if weather_frame is not None:
            weather_hours = utc.dt.floor("h")
            joined = weather_frame.reindex(pd.DatetimeIndex(weather_hours))
            joined.index = points.index
            points[WEATHER_COLUMNS] = joined
            matched = weather_hours.isin(weather_frame.index)
            points["weather_valid_at_utc"] = weather_hours.where(matched)
            points["weather_age_minutes"] = ((utc - weather_hours).dt.total_seconds() / 60).where(matched)
            counts["retained_without_weather_hour"] += int((~matched).sum())
        points.to_csv(csv_path, mode="a", header=write_header, index=False)
        write_header = False
        if len(raw):
            first_local = min(first_local or local.min(), local.min())
            last_local = max(last_local or local.max(), local.max())
            grouped = points.groupby(["source_street_id", "date_local"]).size()
            road_days.update(grouped.to_dict())
            for street_id, group in points.groupby("source_street_id"):
                first, last = group.observed_at_utc.min(), group.observed_at_utc.max()
                road_first[street_id] = min(road_first.get(street_id, first), first)
                road_last[street_id] = max(road_last.get(street_id, last), last)
    by_road, by_day, day_roads, road_day_count = Counter(), Counter(), Counter(), Counter()
    for (street_id, day), count in road_days.items():
        by_road[street_id] += count
        by_day[day] += count
        road_day_count[street_id] += 1
        day_roads[day] += 1
    pd.DataFrame([{"date_local": day, "sample_count": by_day[day], "observed_streets": day_roads[day]}
                  for day in sorted(by_day)], columns=["date_local", "sample_count", "observed_streets"]).to_csv(
                      output / "coverage_by_day.csv", index=False)
    pd.DataFrame([{"source_street_id": street_id, "sample_count": by_road[street_id],
                   "observed_days": road_day_count[street_id], "first_observed_at_utc": road_first[street_id],
                   "last_observed_at_utc": road_last[street_id]} for street_id in sorted(by_road)],
                 columns=["source_street_id", "sample_count", "observed_days", "first_observed_at_utc", "last_observed_at_utc"]).to_csv(
                     output / "coverage_by_street.csv", index=False)
    selected, known_ids, empty_geometries = [], set(), 0
    for feature in street_data["features"]:
        street_id = str(feature.get("id", feature.get("properties", {}).get("@id", "")))
        if street_id not in by_road:
            continue
        known_ids.add(street_id)
        geometry = shape(feature["geometry"]).intersection(extent)
        if geometry.is_empty:
            empty_geometries += 1
            continue
        selected.append({**feature, "geometry": mapping(geometry)})
    (output / "streets.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": selected}))
    (output / "region.geojson").write_text(json.dumps(region_data, indent=2) + "\n")
    report = {"dataset": DATASET_URL, "public_publisher_mirror": MIRROR_URL,
        "attribution": "Tari'ak / tari2ak.com; original OSM road data: OpenStreetMap contributors",
        "license": "ODbL-1.0", "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_files": {"velocities": {"path": str(velocities), "sha256": digest,
                           "matches_publisher_lfs_sha256": digest == PUBLISHER_SHA256},
                         "streets": {"path": str(streets), "sha256": file_hash(streets)},
                         "region": {"path": str(region), "sha256": file_hash(region)}},
        "counts": dict(counts), "observed_streets": len(by_road), "observed_days": len(by_day),
        "first_local_timestamp": first_local.isoformat() if first_local is not None else None,
        "last_local_timestamp": last_local.isoformat() if last_local is not None else None,
        "referenced_streets_missing_geometry": sorted(set(by_road) - known_ids),
        "referenced_streets_with_geometry_outside_region": empty_geometries,
        "exported_street_geometries": len(selected),
        "weather_join": "retrospective_reanalysis_hour_ending_at_or_before_observation" if weather else None,
        "historical_weather_available_at_verified": False, "historical_traffic_available_at_verified": False,
        "trained_model": False, "provider_requests": 0,
        "limitations": ["Sample counts are not independent vehicle counts; device IDs are unavailable.",
            "No imputation: missing roads or times remain unknown.",
            "Local DST ambiguous/nonexistent timestamps are rejected rather than guessed.",
            "Original historical street IDs are not automatically matched to the current monitoring graph.",
            "Speeds are individual vehicle samples, not Google congestion categories or refresh labels.",
            "Reanalysis weather is hindsight context, not verified historical online availability."]}
    if weather:
        report["source_files"]["weather"] = {"path": str(weather), "sha256": file_hash(weather)}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocities", type=Path, required=True)
    parser.add_argument("--streets", type=Path, required=True)
    parser.add_argument("--region", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--weather", type=Path, help="Optional hourly ERA5 CSV; explicitly retrospective")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--expected-sha256", help="Optional expected traffic CSV checksum")
    args = parser.parse_args(argv)
    try:
        report = import_dataset(**vars(args))
    except (ValueError, OSError) as error:
        parser.exit(1, f"Import stopped: {error}\nPartial outputs, if any, must not be used without report.json.\n")
    print(json.dumps({key: report[key] for key in ("counts", "observed_streets", "observed_days",
          "first_local_timestamp", "last_local_timestamp", "weather_join", "trained_model")}, indent=2))


if __name__ == "__main__":
    main()
