"""Quality-screen historical speed windows and construct retrospective refresh labels.

No Google categories, online availability timestamps, missing-window imputation or
model fitting are invented. Thresholds are declared engineering choices.
"""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
from shapely.strtree import STRtree

from .import_tari2ak import file_hash, read_weather
from .map_matching import LocalMetres
from .monitoring_graph import road_direction
from .region import load_region

CORE = ["age_minutes", "last_speed_kmh", "last_speed_change_kmh", "hour_sin", "hour_cos", "day_of_week"]
WEATHER = ["rain_condition", "rain_onset", "weather_age_minutes", "weather_missing"]
POINT_COLUMNS = ["source_street_id", "observed_at_utc", "longitude", "latitude", "course_degrees", "speed_kmh"]


@dataclass(frozen=True)
class Settings:
    window_minutes: int = 15
    segment_metres: float = 200.
    maximum_speed_kmh: float = 160.
    maximum_distance_metres: float = 25.
    maximum_angle_degrees: float = 35.
    ambiguity_margin_metres: float = 3.
    minimum_occupied_minutes: int = 3
    minimum_span_seconds: float = 120.
    maximum_last_sample_age_minutes: float = 5.
    maximum_iqr_kmh: float = 20.
    absolute_change_kmh: float = 10.
    relative_change: float = .30
    cache_offsets: tuple = (1, 2, 4)

    def validate(self):
        for key, value in asdict(self).items():
            if key == "cache_offsets":
                if not value or any(type(v) is not int or v < 1 for v in value) or len(set(value)) != len(value):
                    raise ValueError("Cache offsets must be unique positive integers")
            elif isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if type(self.window_minutes) is not int or 60 % self.window_minutes:
            raise ValueError("Window minutes must be an integer divisor of 60")
        if type(self.minimum_occupied_minutes) is not int or self.minimum_occupied_minutes > self.window_minutes:
            raise ValueError("Minimum occupied minutes must fit within a window")
        if self.maximum_angle_degrees >= 90 or self.relative_change >= 1:
            raise ValueError("Angle must be below 90 degrees and relative change below one")
        if self.minimum_span_seconds >= self.window_minutes * 60:
            raise ValueError("Minimum sample span must fit within a window")


def line_position(lines, points, courses):
    position = shapely.line_locate_point(lines, points)
    before = shapely.line_interpolate_point(lines, np.maximum(0, position - 5))
    after = shapely.line_interpolate_point(lines, position + 5)
    dx, dy = shapely.get_x(after) - shapely.get_x(before), shapely.get_y(after) - shapely.get_y(before)
    heading = np.degrees(np.arctan2(dx, dy)) % 360
    difference = np.abs((courses - heading + 180) % 360 - 180)
    error = np.minimum(difference, 180 - difference)
    error = np.where(np.hypot(dx, dy) > 1e-6, error, np.inf)
    return position, error, np.where(difference <= 90, 1, -1)


class HistoricalRoads:
    def __init__(self, path, region):
        extent = shape(next(f["geometry"] for f in region["features"]
                            if f.get("properties", {}).get("role") == "monitoring_extent"))
        centre = extent.centroid
        self.projection = LocalMetres(centre.x, centre.y)
        self.catalog_counts = Counter()
        ids, lines, directions = [], [], []
        for feature in json.loads(Path(path).read_text())["features"]:
            geometry = shape(feature["geometry"])
            if geometry.is_empty or not geometry.is_valid or geometry.length <= 0:
                self.catalog_counts["invalid_or_zero_length_geometry"] += 1
                continue
            if geometry.geom_type != "LineString" or not geometry.intersects(extent):
                continue
            street_id = str(feature.get("id", feature.get("properties", {}).get("@id", "")))
            if not street_id or street_id in ids:
                raise ValueError("Historical street geometries require unique IDs")
            line = self.projection.line(list(geometry.coords))
            ids.append(street_id)
            lines.append(line)
            directions.append({"forward": 1, "reverse": -1, "both": 0, "dynamic_or_unknown": 2}[
                road_direction(feature.get("properties", {}))])
        if not lines:
            raise ValueError("No historical roads intersect the region")
        self.catalog_counts["eligible_regional_lines"] = len(lines)
        self.ids, self.lines = np.asarray(ids), np.asarray(lines, dtype=object)
        self.directions = np.asarray(directions)
        self.lookup = {value: i for i, value in enumerate(ids)}
        self.tree = STRtree(lines)

    def screen(self, frame, settings, counts):
        frame = frame.copy()
        counts["input_points"] += len(frame)
        frame["observed_at_utc"] = pd.to_datetime(frame.observed_at_utc, utc=True, errors="coerce")
        for key in POINT_COLUMNS[2:]:
            frame[key] = pd.to_numeric(frame[key], errors="coerce")
        counts["speed_above_cap_diagnostic"] += int(frame.speed_kmh.gt(settings.maximum_speed_kmh).sum())
        valid = (frame.observed_at_utc.notna() & frame.longitude.between(-180, 180)
                 & frame.latitude.between(-90, 90) & frame.course_degrees.between(0, 360)
                 & frame.speed_kmh.between(0, settings.maximum_speed_kmh))
        counts["invalid_values_or_speed_above_cap"] += int((~valid).sum())
        frame = frame.loc[valid].copy()
        indices = frame.source_street_id.map(self.lookup)
        counts["street_geometry_missing_or_outside_region"] += int(indices.isna().sum())
        frame = frame.loc[indices.notna()].copy()
        assigned = indices.loc[indices.notna()].to_numpy(dtype=int)
        if frame.empty:
            return pd.DataFrame()
        p = self.projection
        points = shapely.points((frame.longitude.to_numpy() - p.longitude) * p.scale_x,
                                (frame.latitude.to_numpy() - p.latitude) * p.scale_y)
        lines = self.lines[assigned]
        courses = frame.course_degrees.to_numpy()
        position, angle, direction = line_position(lines, points, courses)
        distance = shapely.distance(lines, points)
        permitted = (self.directions[assigned] == 0) | (self.directions[assigned] == direction)
        near = distance <= settings.maximum_distance_metres
        aligned = angle <= settings.maximum_angle_degrees
        counts["too_far_from_assigned_street"] += int((~near).sum())
        counts["course_not_aligned"] += int((near & ~aligned).sum())
        counts["oneway_conflict_or_dynamic_direction"] += int((near & aligned & ~permitted).sum())
        valid = near & aligned & permitted
        ambiguous = np.zeros(len(frame), dtype=bool)
        candidates = np.flatnonzero(valid)
        if len(candidates):
            point_index, other = self.tree.query(points[candidates], predicate="dwithin",
                distance=distance[candidates] + settings.ambiguity_margin_metres)
            actual = candidates[point_index]
            different = other != assigned[actual]
            actual, other = actual[different], other[different]
            if len(actual):
                _, other_angle, other_direction = line_position(self.lines[other], points[actual], courses[actual])
                other_permitted = (self.directions[other] == 0) | (self.directions[other] == other_direction)
                ambiguous[actual[(other_angle <= settings.maximum_angle_degrees) & other_permitted]] = True
        counts["ambiguous_parallel_or_overlapping_street"] += int((valid & ambiguous).sum())
        keep = valid & ~ambiguous
        frame = frame.loc[keep].copy()
        frame["position_m"] = position[keep]
        # Last endpoint belongs to the preceding segment, not an artificial zero-length segment.
        segments = np.floor(np.maximum(0, np.minimum(position[keep], shapely.length(lines[keep]) - 1e-6))
                            / settings.segment_metres).astype(int)
        frame["segment_index"] = segments
        frame["travel_direction"] = np.where(direction[keep] == 1, "forward", "reverse")
        frame["unit_id"] = (frame.source_street_id + ":segment:" + frame.segment_index.astype(str)
                            + ":" + frame.travel_direction)
        counts["geometry_screened_points"] += len(frame)
        return frame[["unit_id", "source_street_id", "segment_index", "travel_direction", "observed_at_utc",
                      "speed_kmh", "longitude", "latitude", "position_m"]]


def aggregate_windows(points, settings):
    """One vote per occupied minute; counts cannot certify independent vehicles."""
    points = points.copy()
    points["minute"] = points.observed_at_utc.dt.floor("min")
    minute = points.groupby(["unit_id", "minute"], sort=True).agg(
        minute_speed_kmh=("speed_kmh", "median"), sample_count=("speed_kmh", "size"),
        first_sample_at=("observed_at_utc", "min"), last_sample_at=("observed_at_utc", "max")).reset_index()
    minute["window_start_utc"] = minute.minute.dt.floor(f"{settings.window_minutes}min")
    group = minute.groupby(["unit_id", "window_start_utc"], sort=True)
    windows = group.agg(median_speed_kmh=("minute_speed_kmh", "median"),
        occupied_minutes=("minute_speed_kmh", "size"), sample_count=("sample_count", "sum"),
        first_sample_at=("first_sample_at", "min"), last_sample_at=("last_sample_at", "max"))
    windows["q25_speed_kmh"] = group.minute_speed_kmh.quantile(.25)
    windows["q75_speed_kmh"] = group.minute_speed_kmh.quantile(.75)
    windows = windows.reset_index()
    windows["window_end_utc"] = windows.window_start_utc + pd.Timedelta(minutes=settings.window_minutes)
    windows["span_seconds"] = (windows.last_sample_at - windows.first_sample_at).dt.total_seconds()
    windows["last_sample_age_minutes"] = (windows.window_end_utc - windows.last_sample_at).dt.total_seconds() / 60
    windows["iqr_kmh"] = windows.q75_speed_kmh - windows.q25_speed_kmh
    reasons = np.select([windows.occupied_minutes < settings.minimum_occupied_minutes,
        windows.span_seconds < settings.minimum_span_seconds,
        windows.last_sample_age_minutes > settings.maximum_last_sample_age_minutes,
        windows.iqr_kmh > settings.maximum_iqr_kmh],
        ["too_few_occupied_minutes", "too_short_sample_span", "last_sample_too_old", "speed_dispersion_too_high"], default="supported")
    windows["quality_status"] = reasons
    windows["supported"] = windows.quality_status.eq("supported")
    return windows


def refresh_labels(windows, settings, weather=None):
    """Compare supported windows only through an unbroken supported window chain.

    Quartiles define a conservative sensitivity band, not a confidence interval.
    No observation from the target window enters a predictor.
    """
    rows, diagnostics = [], Counter()
    delta = pd.Timedelta(minutes=settings.window_minutes)
    for unit_id, group in windows.groupby("unit_id", sort=True):
        supported = group[group.supported].sort_values("window_end_utc").copy()
        if supported.empty:
            continue
        blocks = supported.window_end_utc.diff().ne(delta).cumsum()
        for _, block in supported.groupby(blocks):
            records = list(block.itertuples(index=False))
            for i, current in enumerate(records):
                for offset in settings.cache_offsets:
                    if i < offset:
                        continue
                    cached = records[i - offset]
                    threshold = max(settings.absolute_change_kmh, settings.relative_change * cached.median_speed_kmh)
                    lower = max(0., current.q25_speed_kmh - cached.q75_speed_kmh,
                                cached.q25_speed_kmh - current.q75_speed_kmh)
                    upper = max(abs(current.q25_speed_kmh - cached.q75_speed_kmh),
                                abs(current.q75_speed_kmh - cached.q25_speed_kmh))
                    diagnostics["candidate_pairs"] += 1
                    if lower >= threshold:
                        label = 1
                    elif upper < threshold:
                        label = 0
                    else:
                        diagnostics["uncertain_change_pairs_withheld"] += 1
                        continue
                    local = current.window_end_utc.tz_convert("Asia/Beirut")
                    hour = local.hour + local.minute / 60
                    prior = records[i - offset - 1] if i > offset else None
                    row = {"unit_id": unit_id, "target_id": f"{unit_id}@{current.window_end_utc.isoformat()}",
                        "decision_at_utc": current.window_end_utc, "target_window_start_utc": current.window_start_utc,
                        "label_window_end_utc": current.window_end_utc, "cached_window_end_utc": cached.window_end_utc,
                        "cached_last_sample_at_utc": cached.last_sample_at,
                        "cache_offset": offset, "age_minutes": (current.window_end_utc - cached.last_sample_at).total_seconds() / 60,
                        "last_speed_kmh": cached.median_speed_kmh,
                        "last_speed_change_kmh": cached.median_speed_kmh - prior.median_speed_kmh if prior else np.nan,
                        "hour_sin": math.sin(2 * math.pi * hour / 24), "hour_cos": math.cos(2 * math.pi * hour / 24),
                        "day_of_week": local.weekday(), "rain_condition": np.nan, "rain_onset": np.nan,
                        "weather_age_minutes": np.nan, "weather_missing": 1,
                        "refresh_needed": label, "change_threshold_kmh": threshold,
                        "observed_median_change_kmh": current.median_speed_kmh - cached.median_speed_kmh,
                        "change_lower_band_kmh": lower, "change_upper_band_kmh": upper}
                    if weather is not None:
                        when = current.window_end_utc.floor("h")
                        if when in weather.index:
                            context = weather.loc[when]
                            row.update(rain_condition=context.rain_previous_hour,
                                rain_onset=context.rain_onset_previous_hour,
                                weather_age_minutes=(current.window_end_utc - when).total_seconds() / 60,
                                weather_missing=int(pd.isna(context.rain_previous_hour)))
                    rows.append(row)
    columns = ["unit_id", "target_id", "decision_at_utc", "target_window_start_utc", "label_window_end_utc",
        "cached_window_end_utc", "cached_last_sample_at_utc", "cache_offset", *CORE, *WEATHER,
        "refresh_needed", "change_threshold_kmh", "observed_median_change_kmh", "change_lower_band_kmh", "change_upper_band_kmh"]
    frame = pd.DataFrame(rows, columns=columns)
    frame["sample_weight"] = 1 / frame.groupby("target_id").target_id.transform("size") if len(frame) else pd.Series(dtype=float)
    return frame, dict(diagnostics)


def prepare(imported, output, settings=None, streets=None, weather=None, chunksize=100_000):
    settings = settings or Settings()
    settings.validate()
    imported, output = Path(imported), Path(output)
    if output.exists():
        raise ValueError("Output exists; choose a new directory")
    manifest = json.loads((imported / "report.json").read_text())
    streets = Path(streets or manifest["source_files"]["streets"]["path"])
    if file_hash(streets) != manifest["source_files"]["streets"]["sha256"]:
        raise ValueError("Historical street geometry changed since the import")
    region = load_region(imported / "region.geojson")
    roads = HistoricalRoads(streets, region)
    weather = Path(weather) if weather else None
    context = read_weather(weather) if weather else None
    output.mkdir(parents=True)
    counts, parts = Counter(), []
    for frame in pd.read_csv(imported / "traffic_points.csv", usecols=POINT_COLUMNS, chunksize=chunksize):
        accepted = roads.screen(frame, settings, counts)
        if not accepted.empty:
            parts.append(accepted)
    if counts["input_points"] != manifest["counts"]["retained_rows"]:
        raise ValueError("Point count differs from completed import")
    if not parts:
        raise ValueError("No points passed the geometry and speed screens")
    points = pd.concat(parts, ignore_index=True)
    duplicate_keys = ["unit_id", "observed_at_utc", "longitude", "latitude", "speed_kmh"]
    duplicate = points.duplicated(duplicate_keys)
    counts["exact_duplicate_points"] = int(duplicate.sum())
    points = points.loc[~duplicate].copy()
    counts["retained_unique_points"] = len(points)
    print(f"Screened {counts['input_points']} points; {len(points)} retained unique points. Aggregating windows...", flush=True)
    windows = aggregate_windows(points, settings)
    units = points[["unit_id", "source_street_id", "segment_index", "travel_direction"]].drop_duplicates()
    units.to_csv(output / "units.csv", index=False)
    del points, parts
    windows = windows.merge(units, on="unit_id", how="left", validate="many_to_one")
    windows.to_csv(output / "road_windows.csv", index=False)
    examples, labels = refresh_labels(windows, settings, context)
    examples.to_csv(output / "refresh_examples.csv", index=False)
    daily = windows.assign(date_local=windows.window_end_utc.dt.tz_convert("Asia/Beirut").dt.strftime("%Y-%m-%d"))
    coverage = daily.groupby("date_local").agg(candidate_windows=("unit_id", "size"), supported_windows=("supported", "sum"))
    labelled_days = pd.to_datetime(examples.decision_at_utc, utc=True).dt.tz_convert("Asia/Beirut").dt.strftime("%Y-%m-%d")
    coverage["labelled_targets"] = examples.assign(date_local=labelled_days).groupby("date_local").target_id.nunique()
    coverage["labelled_targets"] = coverage.labelled_targets.fillna(0).astype(int)
    coverage.to_csv(output / "coverage_by_day.csv")
    road_coverage = windows.groupby("source_street_id").agg(candidate_windows=("unit_id", "size"),
        supported_windows=("supported", "sum"), units_with_samples=("unit_id", "nunique"))
    unit_roads = units.set_index("unit_id").source_street_id
    labelled_roads = examples.unit_id.map(unit_roads)
    road_coverage["labelled_targets"] = examples.assign(source_street_id=labelled_roads).groupby("source_street_id").target_id.nunique()
    road_coverage["labelled_targets"] = road_coverage.labelled_targets.fillna(0).astype(int)
    road_coverage.to_csv(output / "coverage_by_street.csv")
    report = {"schema_version": 1, "data_mode": "historical_speed_refresh_proxy",
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(), "settings": asdict(settings),
        "input_files": {str(path): file_hash(path) for path in [imported / "traffic_points.csv", imported / "report.json",
                                                               imported / "region.geojson", streets]},
        "point_counts": dict(counts), "geometry_catalog_counts": dict(roads.catalog_counts), "candidate_windows": len(windows),
        "window_quality_counts": {str(k): int(v) for k, v in windows.quality_status.value_counts().items()},
        "supported_windows": int(windows.supported.sum()), "supported_units": int(windows.loc[windows.supported, "unit_id"].nunique()),
        "supported_streets": int(windows.loc[windows.supported, "source_street_id"].nunique()),
        "label_counts": {str(k): int(v) for k, v in examples.refresh_needed.value_counts().items()},
        "both_label_classes_present": set(examples.refresh_needed.unique()) == {0, 1},
        "label_diagnostics": labels, "examples": len(examples), "unique_targets": int(examples.target_id.nunique()),
        "labelled_units": int(examples.unit_id.nunique()), "labelled_streets": int(labelled_roads.nunique()),
        "labelled_local_days": int(labelled_days.nunique()), "feature_sets": {"core": CORE, "weather": CORE + WEATHER},
        "target_rule": "1 if quartile-range minimum speed difference >= max(absolute_change, relative_change*cached_median); "
                       "0 if maximum difference < threshold; otherwise withheld",
        "historical_traffic_available_at_verified": False, "historical_weather_available_at_verified": False,
        "weather_mode": "retrospective_ERA5_hour_ending_at_or_before_decision" if weather else "not_used",
        "speed_unit_basis": "Publisher documents m/s; import converts by 3.6; physical units not independently verified",
        "input_fraction_above_speed_cap": counts["speed_above_cap_diagnostic"] / counts["input_points"],
        "trained_model": False, "provider_requests": 0,
        "attribution": manifest.get("attribution"), "license": manifest.get("license"),
        "limitations": ["These are quality-screened historical speed proxies, not Google congestion categories or verified ground truth.",
            "Device IDs are absent; distinct timestamps/minutes do not certify independent vehicles.",
            "Direction uses recorded course relative to historical geometry; GPS/course/vertical-level errors remain possible.",
            "Segment/window statistics do not establish observation of the entire road or whole time window.",
            "Only observed windows are exported; absent windows remain unknown, not uncongested.",
            "Quartile ranges are sensitivity bands, not statistical confidence intervals.",
            "Decisions use the preceding window at its end: retrospective window-level change detection, not instantaneous traffic labels.",
            "Historical weather and source publication times are unverified; this is not an online-availability replay.",
            "Feature selection must exclude target/audit columns; all offsets of one target must share a chronological split.",
            "Support and ambiguity filters select a subset of roads/times; held-out performance would apply to that supported subset.",
            "Thresholds are declared engineering defaults, not fitted congestion thresholds or professor-assigned standards."]}
    if weather:
        report["input_files"][str(weather)] = file_hash(weather)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imported", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--streets", type=Path, help="Original uncut historical GeoJSON; defaults to import manifest")
    parser.add_argument("--weather", type=Path, help="Historical ERA5 CSV; rejoined at decision time")
    parser.add_argument("--chunksize", type=int, default=100_000)
    for field, value in asdict(Settings()).items():
        parser.add_argument("--" + field.replace("_", "-"), type=int if isinstance(value, (int, tuple)) else float,
                            default=value, **({"nargs": "+"} if field == "cache_offsets" else {}))
    args = vars(parser.parse_args(argv))
    values = {key: args.pop(key) for key in asdict(Settings())}
    values["cache_offsets"] = tuple(values["cache_offsets"])
    try:
        report = prepare(**args, settings=Settings(**values))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Aggregation stopped: {error}\nOutputs without report.json are incomplete.\n")
    print(json.dumps({key: report[key] for key in ["point_counts", "candidate_windows", "window_quality_counts",
        "supported_units", "examples", "unique_targets", "label_counts", "labelled_local_days", "label_diagnostics"]}, indent=2))


if __name__ == "__main__":
    main()
