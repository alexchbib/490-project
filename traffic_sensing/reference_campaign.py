"""Fixed repeated traffic/weather reference collection. Dry by default; no ML scheduling."""
import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, ROUND_DOWN
try:
    import fcntl
except ImportError:
    fcntl = None
    import msvcrt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time as timer
from zoneinfo import ZoneInfo

from shapely.geometry import box, shape

from .apify_fetch import ACTORS
from .apify_runtime import error_details, run_dataset
from .collect_region import build_plan, check_capture, inspect_footprint, patch_geojson, save_json
from .collected import normalize_traffic, normalize_weather
from .cost_accounting import capture_manifest, money
from .observation_time import CLOCK_FIELDS, as_utc
from .region import DEFAULT_REGION, load_region
from .road_graph import DEFAULT_GRAPH, load_road_graph
from .route_candidates import write_csv

LOCAL = ZoneInfo("Asia/Beirut")
TRAFFIC_TIMES = ["08:00", "08:30", "09:00", "16:00", "16:30", "17:00"]
WEATHER_TIMES = ["07:55", "15:55"]
UNSAFE = {"STARTING", "ERROR_OR_UNCERTAIN", "SOURCE_REJECTED"}


def now_utc():
    return datetime.now(timezone.utc)


@contextmanager
def exclusive_lock(lock_path, active_message):
    """Cross-platform non-blocking exclusive advisory file lock."""
    if fcntl is not None:
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(active_message) from None
            yield
    else:
        with lock_path.open("a+b") as lock:
            lock.seek(0, os.SEEK_END)
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise ValueError(active_message) from None
            try:
                yield
            finally:
                lock.seek(0)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass


def clean_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean_json(item) for item in value]
    return value


def version(plan):
    return "reference-campaign-" + hashlib.sha256(json.dumps({key: value for key, value in plan.items()
        if key != "plan_version"}, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def schedule_times(values):
    if len(values) != len(set(values)) or any(not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value) for value in values):
        raise ValueError("Schedule times require unique HH:MM values in Beirut local time")
    return sorted(values)


def build_campaign(region, graph_version, start_date, days=14, traffic_times=None, weather_times=None,
                   zoom=16, radius=2, max_tiles_per_round=100, total_cap=None,
                   traffic_run_cap=None, weather_run_cap=None, weather_location_id=None,
                   maximum_lateness_minutes=10, run_timeout=120):
    start = date.fromisoformat(start_date)
    if type(days) is not int or not 1 <= days <= 90 or type(run_timeout) is not int or run_timeout < 1:
        raise ValueError("Campaign needs 1–90 days and a positive integer run timeout")
    if (isinstance(maximum_lateness_minutes, bool) or not math.isfinite(maximum_lateness_minutes)
            or maximum_lateness_minutes <= 0):
        raise ValueError("Maximum lateness must be finite and positive")
    traffic_times = schedule_times(TRAFFIC_TIMES if traffic_times is None else traffic_times)
    weather_times = schedule_times(WEATHER_TIMES if weather_times is None else weather_times)
    if not traffic_times:
        raise ValueError("Reference campaign requires traffic observation times")
    # The temporary cap only invokes the established geographic subset planner;
    # it is discarded and never authorizes or prices a provider request.
    template = build_plan(region, zoom, radius, max_tiles_per_round, "1")
    patches = [{key: value for key, value in request.items() if key != "max_charge_usd"}
               for request in template["requests"]]
    weather_input = {"timeFrame": "today", "units": "metric", "maxItems": 1,
                     "proxyConfiguration": {"useApifyProxy": True},
                     **({"locationIds": [weather_location_id]} if weather_location_id else {"locations": ["Beirut, Lebanon"]})}
    jobs = []
    for offset in range(days):
        day = start + timedelta(days=offset)
        for source, times in (("traffic", traffic_times), ("weather", weather_times)):
            for clock in times:
                local = datetime.combine(day, time.fromisoformat(clock), LOCAL)
                if local.astimezone(timezone.utc).astimezone(LOCAL).replace(tzinfo=None) != local.replace(tzinfo=None):
                    raise ValueError("Schedule contains a nonexistent Beirut local time")
                if local.replace(fold=1).utcoffset() != local.replace(fold=0).utcoffset():
                    raise ValueError("Schedule contains an ambiguous Beirut local time")
                for patch in patches if source == "traffic" else [None]:
                    key = patch["patch_id"] if patch else "beirut-weather"
                    jobs.append({"job_id": local.strftime("%Y%m%dT%H%M") + "-" + source + "-" + key,
                                 "source": source, "actor": ACTORS[source], "scheduled_at": local.astimezone(timezone.utc).isoformat(),
                                 "beirut_time": local.isoformat(), "patch_id": key,
                                 "actor_input": patch["actor_input"] if patch else weather_input,
                                 "tile_units": patch["tile_units"] if patch else 0})
    jobs.sort(key=lambda row: (row["scheduled_at"], row["job_id"]))
    cap = money(total_cap, optional=True)
    if cap is not None and cap <= 0:
        raise ValueError("Campaign charge cap must be positive")
    if (traffic_run_cap is not None or weather_run_cap is not None) and cap is None:
        raise ValueError("Per-run caps require a total campaign cap")
    equal = (cap / len(jobs)).quantize(Decimal("0.000001"), rounding=ROUND_DOWN) if cap is not None else None
    caps = {"traffic": money(traffic_run_cap, optional=True) if traffic_run_cap is not None else equal,
            "weather": money(weather_run_cap, optional=True) if weather_run_cap is not None else equal}
    if any(caps[job["source"]] is not None and caps[job["source"]] <= 0 for job in jobs):
        raise ValueError("Campaign cap is too small for positive per-run caps at six-decimal precision")
    for job in jobs:
        value = caps[job["source"]]
        job["max_charge_usd"] = str(value) if value is not None else None
    reserved = sum((money(job["max_charge_usd"]) for job in jobs), Decimal(0)) if cap is not None else None
    if cap is not None and reserved > cap:
        raise ValueError("Sum of requested per-run caps exceeds the total campaign cap")
    plan = {"schema_version": 1, "kind": "independent_reference_campaign", "graph_version": graph_version,
            "region": region, "timezone": "Asia/Beirut", "start_date": str(start), "days": days,
            "traffic_times": traffic_times, "weather_times": weather_times, "patches": patches, "jobs": jobs,
            "planned_traffic_tile_units": sum(job["tile_units"] for job in jobs),
            "planned_weather_requests": sum(job["source"] == "weather" for job in jobs),
            "total_charge_cap_usd": str(cap) if cap is not None else None,
            "sum_requested_caps_usd": str(reserved) if reserved is not None else None,
            "maximum_lateness_minutes": maximum_lateness_minutes, "run_timeout_seconds": run_timeout,
            "selection": "Fixed geographically spread subset and times, independent of traffic predictions or weather outcomes",
            "scope": "Repeated subset reference, not complete Beirut coverage or continuous event ground truth",
            "execution_enabled": cap is not None, "estimated_bill_usd": None,
            "source_direction_verified": False, "source_ml_use_permission_verified": False}
    plan["plan_version"] = version(plan)
    return plan


def save_campaign(plan, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    save_json(directory / "plan.json", plan)
    save_json(directory / "planned_patches.geojson", patch_geojson({"requests": plan["patches"]}))
    write_csv(directory / "schedule.csv", ["job_id", "source", "beirut_time", "scheduled_at", "patch_id", "tile_units", "max_charge_usd"],
              [{key: row[key] for key in ("job_id", "source", "beirut_time", "scheduled_at", "patch_id", "tile_units", "max_charge_usd")}
               for row in plan["jobs"]])


def load_campaign(directory):
    plan = json.loads((Path(directory) / "plan.json").read_text())
    if (plan.get("schema_version") != 1 or plan.get("kind") != "independent_reference_campaign"
            or plan.get("plan_version") != version(plan)):
        raise ValueError("Campaign content/version mismatch; do not edit a started campaign")
    ids = [row["job_id"] for row in plan["jobs"]]
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", key) for key in ids):
        raise ValueError("Campaign job IDs are invalid or duplicated")
    if plan["execution_enabled"]:
        reserved = sum((money(row["max_charge_usd"]) for row in plan["jobs"]), Decimal(0))
        if reserved > money(plan["total_charge_cap_usd"]) or str(reserved) != plan["sum_requested_caps_usd"]:
            raise ValueError("Campaign reservations disagree with its cap")
    return plan


def capture_path(directory, job):
    return Path(directory) / "captures" / (job["job_id"] + ".json")


def capture_hashes(directory, job):
    path = capture_path(directory, job)
    return {"capture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "metadata_sha256": hashlib.sha256(path.with_suffix(".metadata.json").read_bytes()).hexdigest()}


def validate_capture(directory, plan, job):
    path = capture_path(directory, job)
    meta = json.loads(path.with_suffix(".metadata.json").read_text())
    if (meta.get("actor") != job["actor"] or meta.get("input") != job["actor_input"]
            or money(meta.get("max_charge_usd")) != money(job["max_charge_usd"])
            or meta.get("campaign_version") != plan["plan_version"] or meta.get("campaign_job_id") != job["job_id"]
            or meta.get("cost_purpose") != "reference" or meta.get("status") != "SUCCEEDED"
            or meta.get("client_error_type") or not meta.get("run_id")):
        raise ValueError("Capture identity, status, context or cap differs from its campaign job")
    received = as_utc(meta["response_received_at"])
    started = as_utc(meta["request_started_at"])
    ready = as_utc(meta.get("available_at", meta["response_received_at"]))
    scheduled = as_utc(job["scheduled_at"])
    if not scheduled <= started <= received <= ready or (started - scheduled).total_seconds() > plan["maximum_lateness_minutes"] * 60:
        raise ValueError("Capture occurred outside the scheduled acquisition window or has invalid clocks")
    usage = money(meta.get("reported_usage_usd"), optional=True)
    if usage is not None and usage > money(job["max_charge_usd"]):
        raise ValueError("Reported usage exceeded its job cap; inspect billing before continuing")
    raw = json.loads(path.read_text())
    if job["source"] == "traffic":
        patch = next(row for row in plan["patches"] if row["patch_id"] == job["patch_id"])
        footprint = inspect_footprint(path, patch)
        check_capture(meta, footprint, {**patch, "max_charge_usd": job["max_charge_usd"]})
        rows, diagnostics = normalize_traffic(raw, meta)
        context = box(*footprint["context_envelope_bounds"])
        rows = [row for row in rows if shape(json.loads(row["geometry"])).intersects(context)]
    else:
        rows, diagnostics = normalize_weather(raw, meta)
        rows = [row for row in rows if 0 <= (ready - as_utc(row["valid_at"])).total_seconds() <= 90 * 60]
    if not rows:
        raise ValueError("No usable current traffic/weather observations; missing output is not free-flow or dry weather")
    return meta, rows, diagnostics


def load_journal(directory, plan, audit=True):
    path = Path(directory) / "execution.json"
    journal = json.loads(path.read_text()) if path.exists() else {
        "plan_version": plan["plan_version"], "attempts": [], "missed_jobs": [], "reserved_attempt_caps_usd": "0"}
    if journal["plan_version"] != plan["plan_version"]:
        raise ValueError("Execution journal belongs to another campaign")
    jobs = {row["job_id"]: row for row in plan["jobs"]}
    seen, reservation = set(), Decimal(0)
    for attempt in journal["attempts"]:
        key = attempt["job_id"]
        if key not in jobs or key in seen or money(attempt["reserved_cap_usd"]) != money(jobs[key]["max_charge_usd"]):
            raise ValueError("Execution journal has unknown, duplicated or changed reservations")
        seen.add(key)
        if attempt["status"] not in UNSAFE | {"SUCCEEDED", "FAILED"}:
            raise ValueError("Journal has an unknown attempt status")
        reservation += money(attempt["reserved_cap_usd"])
        if audit and attempt["status"] == "SUCCEEDED":
            meta, _, _ = validate_capture(directory, plan, jobs[key])
            if meta["run_id"] != attempt.get("run_id"):
                raise ValueError("Saved successful run ID differs from the journal")
            if any(attempt.get(field) != value for field, value in capture_hashes(directory, jobs[key]).items()):
                raise ValueError("Saved successful capture/metadata hash changed; inspect before more collection")
        if audit and attempt["status"] == "FAILED":
            meta = json.loads(capture_path(directory, jobs[key]).with_suffix(".metadata.json").read_text())
            if (meta.get("run_id") != attempt.get("run_id") or not meta.get("run_id")
                    or meta.get("status") not in {"FAILED", "TIMED-OUT", "ABORTED"}
                    or meta.get("campaign_version") != plan["plan_version"] or meta.get("campaign_job_id") != key
                    or meta.get("input") != jobs[key]["actor_input"] or meta.get("actor") != jobs[key]["actor"]
                    or money(meta.get("max_charge_usd")) != money(jobs[key]["max_charge_usd"])):
                raise ValueError("Known failed job no longer has matching terminal run metadata")
            usage = money(meta.get("reported_usage_usd"), optional=True)
            if usage is not None and usage > money(jobs[key]["max_charge_usd"]):
                raise ValueError("A failed job exceeded its cap; inspect billing before further collection")
    missed = journal["missed_jobs"]
    if len(missed) != len(set(missed)) or any(key not in jobs or key in seen for key in missed):
        raise ValueError("Journal has invalid missed-job identities")
    if reservation != money(journal["reserved_attempt_caps_usd"]):
        raise ValueError("Journal reservation subtotal differs from attempted caps")
    if plan["execution_enabled"] and reservation > money(plan["total_charge_cap_usd"]):
        raise ValueError("Journal exceeds the campaign spending cap")
    return journal


def due_jobs(plan, journal, at):
    seen = {row["job_id"] for row in journal["attempts"]} | set(journal["missed_jobs"])
    due, expired = [], []
    for job in plan["jobs"]:
        if job["job_id"] in seen:
            continue
        age = (at - as_utc(job["scheduled_at"])).total_seconds() / 60
        if age > plan["maximum_lateness_minutes"]:
            expired.append(job)
        elif age >= 0:
            due.append(job)
    return due, expired


def run_due(directory, token=None, execute=False, max_jobs=5, clock=now_utc):
    directory = Path(directory)
    plan = load_campaign(directory)
    if type(max_jobs) is not int or max_jobs < 1:
        raise ValueError("Maximum jobs must be a positive integer")
    if not execute:
        journal = load_journal(directory, plan)
        due, expired = due_jobs(plan, journal, clock())
        return {"due_jobs": len(due), "expired_unattempted_jobs": len(expired), "executed": False,
                "execution_enabled": plan["execution_enabled"], "reserved_attempt_caps_usd": journal["reserved_attempt_caps_usd"]}
    if not plan["execution_enabled"]:
        raise ValueError("Paid execution is disabled: prepare a new campaign with an explicit total charge cap")
    if not token:
        raise ValueError("Set APIFY_TOKEN privately before --execute")
    with exclusive_lock(directory / ".campaign.lock", "Another process is executing this campaign"):
        journal = load_journal(directory, plan)
        if any(row["status"] in UNSAFE for row in journal["attempts"]):
            raise ValueError("An uncertain/rejected job blocks further collection; inspect its saved run and use --recover locally")
        due, expired = due_jobs(plan, journal, clock())
        journal["missed_jobs"].extend(job["job_id"] for job in expired)
        save_json(directory / "execution.json", journal)
        for job in due[:max_jobs]:
            at = clock()
            if at < as_utc(job["scheduled_at"]):
                continue
            if (at - as_utc(job["scheduled_at"])).total_seconds() > plan["maximum_lateness_minutes"] * 60:
                journal["missed_jobs"].append(job["job_id"])
                save_json(directory / "execution.json", journal)
                continue
            attempt = {"job_id": job["job_id"], "status": "STARTING", "started_at": at.isoformat(),
                       "reserved_cap_usd": job["max_charge_usd"], "run_id": None}
            journal["attempts"].append(attempt)
            journal["reserved_attempt_caps_usd"] = str(money(journal["reserved_attempt_caps_usd"]) + money(job["max_charge_usd"]))
            save_json(directory / "execution.json", journal)  # Persist reservation before a potentially billable start.
            try:
                run_dataset(job["actor"], job["actor_input"], capture_path(directory, job), token,
                    float(job["max_charge_usd"]), plan["run_timeout_seconds"], context={"cost_purpose": "reference",
                    "campaign_version": plan["plan_version"], "campaign_job_id": job["job_id"], "scheduled_at": job["scheduled_at"]})
                meta, rows, _ = validate_capture(directory, plan, job)
                ready = max(clock(), as_utc(meta.get("available_at", meta["response_received_at"])))
                meta.update(available_at=ready.isoformat(), campaign_validation_completed_at=ready.isoformat())
                save_json(capture_path(directory, job).with_suffix(".metadata.json"), meta)
                attempt.update(status="SUCCEEDED", run_id=meta["run_id"], available_at=meta.get("available_at", meta["response_received_at"]),
                               accepted_observations=len(rows), reported_usage_usd=meta.get("reported_usage_usd"),
                               **capture_hashes(directory, job))
            except (Exception, KeyboardInterrupt) as error:
                path = capture_path(directory, job).with_suffix(".metadata.json")
                meta = json.loads(path.read_text()) if path.exists() else {}
                status = ("FAILED" if meta.get("run_id") and meta.get("status") in {"FAILED", "TIMED-OUT", "ABORTED"}
                          else "SOURCE_REJECTED" if meta.get("status") == "SUCCEEDED" and not meta.get("client_error_type")
                          else "ERROR_OR_UNCERTAIN")
                attempt.update(status=status, run_id=meta.get("run_id"), error=error_details(error, token))
                save_json(directory / "execution.json", journal)
                raise RuntimeError("Campaign stopped; inspect execution.json and saved run metadata. No automatic retry.") from None
            save_json(directory / "execution.json", journal)
        return {"executed": True, "attempt_status_counts": dict(Counter(row["status"] for row in journal["attempts"])),
                "missed_jobs": len(journal["missed_jobs"]), "reserved_attempt_caps_usd": journal["reserved_attempt_caps_usd"],
                "campaign_complete": len(journal["attempts"]) + len(journal["missed_jobs"]) == len(plan["jobs"])}


def watch_due(directory, token, max_jobs=5, poll_seconds=60, maximum_watch_minutes=120,
              clock=now_utc, wait=timer.sleep, elapsed_clock=timer.monotonic, on_progress=None):
    """Wait locally for fixed slots; exit on completion, deadline or first error.

    Repeated local due checks do not retry provider jobs. No scheduler is installed,
    and stopping this foreground process leaves the saved campaign intact.
    """
    if (isinstance(poll_seconds, bool) or not math.isfinite(poll_seconds) or not 0 < poll_seconds <= 60
            or isinstance(maximum_watch_minutes, bool) or not math.isfinite(maximum_watch_minutes)
            or maximum_watch_minutes <= 0):
        raise ValueError("Watch requires polling in (0,60] seconds and a finite positive duration")
    started, previous, result = elapsed_clock(), None, {}
    while elapsed_clock() - started < maximum_watch_minutes * 60:
        result = run_due(directory, token, execute=True, max_jobs=max_jobs, clock=clock)
        if on_progress is not None and result != previous:
            on_progress(result)
        previous = result
        if result["campaign_complete"]:
            return {**result, "watch_timeout": False}
        remaining = maximum_watch_minutes * 60 - (elapsed_clock() - started)
        if remaining <= 0:
            break
        wait(min(poll_seconds, remaining))
    return {**result, "watch_timeout": True}


def recover_local(directory, job_id):
    directory = Path(directory)
    plan = load_campaign(directory)
    with exclusive_lock(directory / ".campaign.lock", "Campaign is active"):
        journal = load_journal(directory, plan, audit=False)
        attempt = next((row for row in journal["attempts"] if row["job_id"] == job_id), None)
        if attempt is None or attempt["status"] not in UNSAFE:
            raise ValueError("Local recovery requires an existing uncertain/rejected attempt")
        job = next(row for row in plan["jobs"] if row["job_id"] == job_id)
        meta, rows, _ = validate_capture(directory, plan, job)
        if attempt.get("run_id") and attempt["run_id"] != meta["run_id"]:
            raise ValueError("Recovery cannot substitute a new run for an existing attempt")
        attempt.update(status="SUCCEEDED", run_id=meta["run_id"], accepted_observations=len(rows),
                       available_at=meta.get("available_at", meta["response_received_at"]), recovered_locally_at=now_utc().isoformat(),
                       **capture_hashes(directory, job))
        save_json(directory / "execution.json", journal)
    return {"recovered_job": job_id, "provider_requests": 0}


def export_campaign(directory, output):
    directory, output = Path(directory), Path(output)
    plan = load_campaign(directory)
    journal = load_journal(directory, plan)
    attempts = {row["job_id"]: row for row in journal["attempts"]}
    traffic, weather, features, completeness = [], [], [], []
    for job in plan["jobs"]:
        attempt = attempts.get(job["job_id"])
        status = attempt["status"] if attempt else "MISSED" if job["job_id"] in journal["missed_jobs"] else "NOT_ATTEMPTED"
        count = 0
        if status == "SUCCEEDED":
            meta, rows, _ = validate_capture(directory, plan, job)
            raw_hash = hashlib.sha256(capture_path(directory, job).read_bytes()).hexdigest()
            count = len(rows)
            for row in rows:
                enriched = {**clean_json(row), "campaign_job_id": job["job_id"], "run_id": meta["run_id"],
                            "scheduled_at": job["scheduled_at"], "cost_purpose": "reference"}
                if job["source"] == "weather":
                    weather.append(enriched)
                else:
                    traffic.append(enriched)
                    features.append({"type": "Feature", "geometry": json.loads(row["geometry"]), "properties": {
                        **{key: enriched.get(key) for key in CLOCK_FIELDS}, "collected_at": row["capture_at"],
                        "collection_started_at": row["request_started_at"], "graph_version": plan["graph_version"],
                        "interval_id": row["interval_id"], "raw_speed_level": row["speed_level"], "source": row["source"],
                        "run_id": meta["run_id"], "campaign_job_id": job["job_id"], "raw_capture_sha256": raw_hash,
                        "source_payload_sha256": raw_hash, "edge_id": None, "direction": "unverified"}})
        completeness.append({"job_id": job["job_id"], "source": job["source"], "scheduled_at": job["scheduled_at"],
                             "status": status, "accepted_observations": count})
    output.mkdir(parents=True, exist_ok=False)
    for name, rows, default in (("traffic_intervals.csv", traffic, ["interval_id", "capture_at", "available_at"]),
                                ("weather.csv", weather, ["valid_at", "available_at", "city", "country"]),
                                ("completeness.csv", completeness, ["job_id", "status"])):
        fields = sorted(set().union(*(row.keys() for row in rows))) if rows else default
        write_csv(output / name, fields, rows)
    save_json(output / "intervals.geojson", {"type": "FeatureCollection", "metadata": {
        "graph_version": plan["graph_version"], "campaign_version": plan["plan_version"],
        "matching_status": "unmatched", "scope": plan["scope"]}, "features": features})
    save_json(output / "expenses.json", capture_manifest(directory / "captures"))
    report = {"campaign_version": plan["plan_version"], "planned_jobs": len(plan["jobs"]),
              "job_status_counts": dict(Counter(row["status"] for row in completeness)),
              "traffic_intervals": len(traffic), "weather_observations": len(weather),
              "confirmed_directed_observations": 0, "trained_model": False, "provider_requests": 0,
              "note": "Only completed validated captures exported; missing observations are not imputed. Direction/source-use review and reviewed graph event construction remain required before real graph-model training."}
    save_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("plan")
    prepare.add_argument("--start-date", required=True, help="First YYYY-MM-DD in Asia/Beirut")
    prepare.add_argument("--days", type=int, default=14)
    prepare.add_argument("--traffic-times", nargs="+", default=TRAFFIC_TIMES)
    prepare.add_argument("--weather-times", nargs="*", default=WEATHER_TIMES)
    prepare.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    prepare.add_argument("--region", type=Path, default=DEFAULT_REGION)
    prepare.add_argument("--zoom", type=int, default=16)
    prepare.add_argument("--radius", type=int, default=2)
    prepare.add_argument("--max-tiles-per-round", type=int, default=100)
    prepare.add_argument("--max-total-charge-usd")
    prepare.add_argument("--traffic-run-cap-usd")
    prepare.add_argument("--weather-run-cap-usd")
    prepare.add_argument("--weather-location-id")
    prepare.add_argument("--maximum-lateness-minutes", type=float, default=10)
    prepare.add_argument("--run-timeout", type=int, default=120)
    prepare.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("run-due")
    run.add_argument("--campaign", type=Path, required=True)
    run.add_argument("--execute", action="store_true")
    run.add_argument("--max-jobs", type=int, default=5)
    run.add_argument("--watch", action="store_true", help="Wait for due slots and stop on completion or first error; requires --execute")
    run.add_argument("--poll-seconds", type=float, default=60)
    run.add_argument("--maximum-watch-minutes", type=float, default=120)
    recover = commands.add_parser("recover")
    recover.add_argument("--campaign", type=Path, required=True)
    recover.add_argument("--job-id", required=True)
    export = commands.add_parser("export")
    export.add_argument("--campaign", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "plan":
            network = load_road_graph(args.graph)
            plan = build_campaign(load_region(args.region), network.graph_version, args.start_date, args.days,
                args.traffic_times, args.weather_times, args.zoom, args.radius, args.max_tiles_per_round,
                args.max_total_charge_usd, args.traffic_run_cap_usd, args.weather_run_cap_usd,
                args.weather_location_id, args.maximum_lateness_minutes, args.run_timeout)
            save_campaign(plan, args.output)
            result = {"campaign": str(args.output), "jobs": len(plan["jobs"]),
                      "traffic_tile_units": plan["planned_traffic_tile_units"], "weather_requests": plan["planned_weather_requests"],
                      "requested_cap_total_usd": plan["sum_requested_caps_usd"], "execution_enabled": plan["execution_enabled"],
                      "provider_requests": 0}
        elif args.command == "run-due":
            if args.watch:
                if not args.execute:
                    raise ValueError("--watch requires --execute; use a normal dry due audit otherwise")
                print("Watching fixed collection slots. Keep this terminal open and the computer awake. "
                      "Stops on campaign completion, first error, or the watch deadline.", flush=True)
                result = watch_due(args.campaign, os.environ.get("APIFY_TOKEN"), args.max_jobs, args.poll_seconds,
                    args.maximum_watch_minutes, on_progress=lambda state: print(json.dumps(state), flush=True))
            else:
                result = run_due(args.campaign, os.environ.get("APIFY_TOKEN") if args.execute else None, args.execute, args.max_jobs)
        elif args.command == "recover":
            result = recover_local(args.campaign, args.job_id)
        else:
            result = export_campaign(args.campaign, args.output)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Reference campaign stopped: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Watch stopped. Saved campaign remains; inspect any active run before recovery.\n")


if __name__ == "__main__":
    main()
