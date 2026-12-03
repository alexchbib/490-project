"""Dockerized FastAPI serving endpoint for Greater Beirut traffic inference & map UI (Path A).

Exposes Stage B refresh classification, budgeted corridor batch scheduling, guarded Stage C
spatial traffic inference, model/validation metadata, and the interactive Beirut Leaflet map.

Run locally:
    uvicorn traffic_sensing.api:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
import joblib
import pandas as pd
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from .corridor_study import (
    LOCAL_TZ, TIER_NAMES, _predict_pos_prob, classify_tier, rank_refresh_corridors, sentinel_block,
)
from .spatial_inference import (
    API_SPATIAL_ESTIMATOR, API_SPATIAL_RADIUS_M, ARTERIAL_HIGHWAYS,
    estimate_midpoint_delay, midpoint_catalog, norm_highway, rank_midpoint_probes,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
# Shipped defaults: the final model (models/), the committed Stage C report (results/), and the
# ready-built map (serving/). Regenerated artifacts under outputs/ are used only when pointed to.
DEFAULT_MODEL_PATH = Path(
    os.environ.get("MODEL_PATH", REPO_ROOT / "models" / "selected_model.joblib")
)
DEFAULT_CORRIDORS_CONFIG = Path(
    os.environ.get("CORRIDORS_CONFIG", REPO_ROOT / "config" / "beirut_corridors.json")
)
DEFAULT_SPATIAL_REPORT = Path(
    os.environ.get("SPATIAL_REPORT_PATH", REPO_ROOT / "results" / "stage_c" / "report.json")
)
DEFAULT_EXTERNAL_VAL = Path(
    os.environ.get("EXTERNAL_VAL_PATH", REPO_ROOT / "outputs" / "external_validation" / "validation_report.json")
)
DEFAULT_MAP_DIR = Path(
    os.environ.get("MAP_DIR", REPO_ROOT / "serving" / "beirut_corridor_map")
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_manifest_check(model_path: Path, sha256: str) -> dict[str, Any]:
    """Compare the loaded model file with the manifest committed next to it, when there is one."""
    manifest_path = Path(model_path).with_suffix(".json")
    if not manifest_path.is_file():
        return {"status": "no_manifest"}
    expected = json.loads(manifest_path.read_text(encoding="utf-8")).get("sha256")
    return {"status": "matches_manifest" if expected == sha256 else "differs_from_manifest",
            "manifest": manifest_path.name}


CALENDAR_FIELDS = ("hour_beirut", "day_of_week", "is_weekend")
# Supplied hours may include seconds; the Stage B features use hour + minute / 60.
CALENDAR_HOUR_TOLERANCE = 1.0 / 60.0


def beirut_calendar(at: pd.Timestamp) -> dict[str, Any]:
    """Calendar features exactly as `compute_single_leg_feature_row` derives them."""
    local = pd.Timestamp(at).tz_convert(LOCAL_TZ)
    return {
        "hour_beirut": local.hour + local.minute / 60.0,
        "day_of_week": int(local.weekday()),
        "is_weekend": int(local.weekday() >= 5),
    }


def _calendar_conflicts(item: BaseModel, derived: dict[str, Any]) -> list[dict[str, Any]]:
    """Explicitly supplied calendar fields that disagree with the derived ones."""
    conflicts = []
    for field in CALENDAR_FIELDS:
        supplied = getattr(item, field, None)
        if field not in item.model_fields_set or supplied is None:
            continue
        if field == "hour_beirut":
            gap = abs(float(supplied) - derived[field]) % 24.0
            agrees = min(gap, 24.0 - gap) <= CALENDAR_HOUR_TOLERANCE + 1e-9
        else:
            agrees = int(supplied) == derived[field]
        if not agrees:
            conflicts.append({"field": field, "supplied": supplied, "derived": round(derived[field], 4)})
    return conflicts


def _calendar_report(calendar: dict[str, Any], source: str, at: pd.Timestamp | None) -> dict[str, Any]:
    return {
        "hour_beirut": round(calendar["hour_beirut"], 4),
        "day_of_week": calendar["day_of_week"],
        "is_weekend": calendar["is_weekend"],
        "source": source,
        "decision_at_beirut": None if at is None else pd.Timestamp(at).tz_convert(LOCAL_TZ).isoformat(),
    }


class LegFeatureInput(BaseModel):
    """Stage B input features. The selected artifact determines which features are used."""

    model_config = ConfigDict(allow_inf_nan=False)

    corridor_id: str | None = Field(default=None, description="Optional corridor ID to auto-populate defaults.")
    age_minutes: float = Field(ge=0.0, description="Minutes elapsed since the cached observation.")
    last_delay_ratio: float = Field(gt=0, description="Last observed delay ratio against the Stage B free-flow baseline.")
    last_speed_kph: float | None = Field(default=None, gt=0, description="Last observed speed (km/h).")
    last_delay_delta: float = Field(default=0.0, description="Recent change in delay ratio.")
    last_tier: int = Field(default=0, ge=0, le=3, description="Congestion tier 0 (Free Flow) to 3 (Severe).")
    hour_beirut: float | None = Field(
        default=None, ge=0.0, lt=24.0,
        description="Beirut local hour in [0, 24). Derived from the decision time when one is given; "
                    "a supplied value must agree with it.",
    )
    day_of_week: int | None = Field(
        default=None, ge=0, le=6,
        description="Monday=0 .. Sunday=6. Derived from the decision time when one is given.",
    )
    is_weekend: int | None = Field(
        default=None, ge=0, le=1,
        description="1 for Saturday/Sunday else 0. Derived from the decision time when one is given.",
    )
    hist_mean_delay_ratio: float | None = Field(default=None, description="Historical mean delay ratio for corridor.")
    hist_p90_delay_ratio: float | None = Field(default=None, description="Historical 90th-percentile delay ratio.")
    hist_change_rate_per_hr: float | None = Field(default=None, description="Historical change rate per hour.")
    hist_support_days: float | None = Field(default=None, description="Number of distinct observed history days.")
    rain_condition: float = Field(default=0.0, ge=0, le=1)
    rain_onset: float = Field(default=0.0, ge=0, le=1)
    weather_age_minutes: float | None = Field(default=None, ge=0)
    weather_missing: float = Field(default=1.0, ge=0, le=1)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Decision threshold for POLL_NOW.")


class RefreshPredictionRequest(LegFeatureInput):
    decision_at: AwareDatetime | None = Field(
        default=None,
        description="Decision time. When given, hour_beirut/day_of_week/is_weekend are derived from it in "
                    "Asia/Beirut; otherwise hour_beirut is required and day_of_week defaults to 0 (Monday).",
    )

    @model_validator(mode="after")
    def require_calendar_source(self):
        if self.decision_at is None and self.hour_beirut is None:
            raise ValueError("hour_beirut is required unless decision_at is given")
        return self


class CorridorScheduleItem(LegFeatureInput):
    corridor_id: str


class LegScheduleItem(LegFeatureInput):
    leg_id: str


class SchedulePredictionRequest(BaseModel):
    budget_calls: int = Field(ge=1, le=500, description="Maximum number of corridors to poll in this slot.")
    corridors: list[CorridorScheduleItem] | None = Field(default=None, min_length=1)
    legs: list[LegScheduleItem] | None = Field(
        default=None, description="Canonical scheduler input. Omitted legs are treated as uncached."
    )
    decision_at: AwareDatetime | None = Field(
        default=None,
        description="Decision time (defaults to the server clock). Every item's hour_beirut/day_of_week/"
                    "is_weekend is derived from it in Asia/Beirut; supplied values that disagree are rejected.",
    )
    last_sentinel_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def validate_schedule_input(self):
        if (self.corridors is None) == (self.legs is None):
            raise ValueError("provide either legs or corridor summaries")
        if self.last_sentinel_at is not None and (
            self.decision_at is None or self.last_sentinel_at > self.decision_at
        ):
            raise ValueError("last_sentinel_at requires a decision_at at or after it")
        return self


class SpatialInferenceRequest(BaseModel):
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    highway: str = Field(default="unclassified", description="OSM road class (e.g., motorway, primary, secondary).")
    bearing_deg: float | None = Field(default=None, ge=0.0, lt=360.0, description="Optional road heading in degrees.")
    snapshot_index: int | None = Field(default=None, description="Optional snapshot index in snapshots.json (-1 = latest).")
    live_leg_delays: dict[str, float] | None = Field(default=None, description="Caller-supplied ratios in static graph free-flow units.")
    leg_ages_minutes: dict[str, float] | None = Field(default=None, description="With caller ratios, omit probes older than 60 minutes or without a valid age.")


class TrafficInferenceService:
    """Thread-safe read-only holder of trained models, corridor config, validation stats, and snapshots."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        config_path: Path = DEFAULT_CORRIDORS_CONFIG,
        spatial_report_path: Path = DEFAULT_SPATIAL_REPORT,
        external_val_path: Path = DEFAULT_EXTERNAL_VAL,
        map_dir: Path = DEFAULT_MAP_DIR,
    ) -> None:
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        self.spatial_report_path = Path(spatial_report_path)
        self.external_val_path = Path(external_val_path)
        self.map_dir = Path(map_dir)

        if not self.config_path.exists():
            raise FileNotFoundError(f"Missing corridor config: {self.config_path}")
        self.config: dict[str, Any] = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.corridors: list[dict[str, Any]] = self.config["corridors"]

        self.leg_catalog = midpoint_catalog(self.config)
        self.corridor_legs = {
            c["corridor_id"]: [leg["leg_id"] for leg in c["legs"]] for c in self.corridors
        }
        self.leg_lengths = {
            leg["leg_id"]: float(leg["expected_distance_m"])
            for c in self.corridors for leg in c["legs"]
        }

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Missing trained model artifact: {self.model_path}. "
                "The final model ships as models/selected_model.joblib; set MODEL_PATH only to serve another one."
            )
        self.model_sha256 = file_sha256(self.model_path)
        self.model_manifest = model_manifest_check(self.model_path, self.model_sha256)
        self.model_bundle: dict[str, Any] = joblib.load(self.model_path)
        self._check_versions(self.model_bundle, self.model_path)
        self.estimator = self.model_bundle["estimator"]
        self.model_features: list[str] = list(self.model_bundle["features"])

        self.spatial_report: dict[str, Any] = (
            json.loads(self.spatial_report_path.read_text(encoding="utf-8"))
            if self.spatial_report_path.exists()
            else {}
        )
        self.spatial_evaluation = self.spatial_report.get("api_midpoint_estimator")
        if self.spatial_evaluation and (
            self.spatial_evaluation.get("estimator") != API_SPATIAL_ESTIMATOR
            or self.spatial_evaluation.get("radius_m") != API_SPATIAL_RADIUS_M
            or self.spatial_report.get("corridors_version") != self.config.get("corridors_version")
            or self.spatial_report.get("graph_version") != self.config.get("graph_version")
        ):
            self.spatial_evaluation = None

        self.external_val: dict[str, Any] = (
            json.loads(self.external_val_path.read_text(encoding="utf-8"))
            if self.external_val_path.exists()
            else {}
        )

        self.snapshots: list[dict[str, Any]] = []
        snap_file = self.map_dir / "snapshots.json"
        if snap_file.exists():
            snap_payload = json.loads(snap_file.read_text(encoding="utf-8"))
            self._check_versions(snap_payload, snap_file)
            self.snapshots = list(snap_payload.get("snapshots", []))

    def _check_versions(self, artifact, path):
        for key in ("corridors_version", "graph_version"):
            if key in artifact and artifact[key] != self.config[key]:
                raise ValueError(f"Incompatible {key} in {path}. Regenerate the demo artifacts.")

    def _build_feature_row(self, req: LegFeatureInput, calendar: dict[str, Any]) -> dict[str, float]:
        angle = 2.0 * math.pi * float(calendar["hour_beirut"]) / 24.0
        row = {
            "age_minutes": float(req.age_minutes),
            "last_delay_ratio": float(req.last_delay_ratio),
            "last_speed_kph": req.last_speed_kph,
            "last_delay_delta": float(req.last_delay_delta),
            "last_tier": float(req.last_tier),
            "hour_sin": math.sin(angle),
            "hour_cos": math.cos(angle),
            "day_of_week": float(calendar["day_of_week"]),
            "is_weekend": float(calendar["is_weekend"]),
            "hist_mean_delay_ratio": float("nan") if req.hist_mean_delay_ratio is None else float(req.hist_mean_delay_ratio),
            "hist_p90_delay_ratio": float("nan") if req.hist_p90_delay_ratio is None else float(req.hist_p90_delay_ratio),
            "hist_change_rate_per_hr": float("nan") if req.hist_change_rate_per_hr is None else float(req.hist_change_rate_per_hr),
            "hist_support_days": float("nan") if req.hist_support_days is None else float(req.hist_support_days),
            "rain_condition": req.rain_condition,
            "rain_onset": req.rain_onset,
            "weather_age_minutes": req.weather_age_minutes,
            "weather_missing": req.weather_missing,
        }
        return {col: float(row[col]) if row.get(col) is not None else float("nan") for col in self.model_features}

    def predict_refresh(self, req: RefreshPredictionRequest) -> dict[str, Any]:
        at = None if req.decision_at is None else pd.Timestamp(req.decision_at)
        if at is not None:
            calendar, source = beirut_calendar(at), "decision_at"
            message = "calendar fields contradict decision_at (Asia/Beirut)"
        else:
            day = 0 if req.day_of_week is None else req.day_of_week
            calendar = {"hour_beirut": req.hour_beirut, "day_of_week": day, "is_weekend": int(day >= 5)}
            source = "caller_fields"
            message = "is_weekend contradicts day_of_week (Monday=0 when omitted); send decision_at instead"
        conflicts = _calendar_conflicts(req, calendar)
        if conflicts:
            raise HTTPException(422, {"message": message, "conflicts": conflicts})
        frame = pd.DataFrame([self._build_feature_row(req, calendar)], columns=self.model_features)
        prob = float(_predict_pos_prob(self.estimator, frame)[0])
        return {
            "corridor_id": req.corridor_id,
            "refresh_probability": round(prob, 4),
            "recommended_action": "POLL_NOW" if prob >= req.threshold else "USE_CACHE",
            "threshold": req.threshold,
            "model_candidate": self.model_bundle.get("candidate_id"),
            "calendar_features": _calendar_report(calendar, source, at),
        }

    def predict_schedule(self, req: SchedulePredictionRequest) -> dict[str, Any]:
        if req.legs is not None:
            items = req.legs
            ids = [item.leg_id for item in items]
            if any(lid not in self.leg_catalog for lid in ids):
                raise HTTPException(422, "unknown leg ID")
            candidates = self.corridor_legs
            groups = [[lid] for lid in ids]
        else:
            items = req.corridors
            ids = [item.corridor_id for item in items]
            if any(cid not in self.corridor_legs for cid in ids):
                raise HTTPException(422, "unknown corridor ID")
            candidates = {cid: legs for cid, legs in self.corridor_legs.items() if cid in ids}
            groups = [candidates[cid] for cid in ids]
        if len(set(ids)) != len(ids):
            raise HTTPException(422, "duplicate scheduling IDs")
        decision = pd.Timestamp(req.decision_at) if req.decision_at else pd.Timestamp.now(tz="UTC")
        calendar = beirut_calendar(decision)
        source = "decision_at" if req.decision_at else "server_clock"
        conflicts = [
            {"index": i, **conflict}
            for i, item in enumerate(items) for conflict in _calendar_conflicts(item, calendar)
        ]
        if conflicts:
            raise HTTPException(422, {
                "message": f"calendar fields contradict the decision time ({source}, Asia/Beirut); "
                           "omit them or send a matching decision_at",
                "decision_at": decision.isoformat(),
                "conflicts": conflicts,
            })
        frame = pd.DataFrame([self._build_feature_row(item, calendar) for item in items], columns=self.model_features)
        probs = _predict_pos_prob(self.estimator, frame) if items else []
        leg_probs = {lid: float(prob) for group, prob in zip(groups, probs) for lid in group}
        ages = {lid: item.age_minutes for group, item in zip(groups, items) for lid in group}
        due = req.last_sentinel_at is None or sentinel_block(pd.Timestamp(req.last_sentinel_at)) != sentinel_block(decision)
        order, scores, sentinel = rank_refresh_corridors(
            candidates, self.leg_lengths, leg_probs, ages, req.budget_calls, due,
        )
        summaries = {item.corridor_id: item for item in (req.corridors or [])}
        scored = []
        for cid in order:
            length = sum(self.leg_lengths[lid] for lid in candidates[cid])
            row = {
                "corridor_id": cid,
                "expected_changed_length_m": round(scores[cid], 2),
                "refresh_probability": round(scores[cid] / length, 4) if length else None,
                "sentinel": cid == sentinel,
            }
            if cid in summaries:
                row.update(age_minutes=summaries[cid].age_minutes, last_delay_ratio=summaries[cid].last_delay_ratio)
            scored.append(row)
        return {
            "budget_calls": req.budget_calls,
            "total_candidates": len(scored),
            "model_candidate": self.model_bundle.get("candidate_id"),
            "input_mode": "leg_features" if req.legs is not None else "corridor_summary",
            "decision_at": decision.isoformat(),
            "calendar_features": _calendar_report(calendar, source, decision),
            "sentinel_selected": sentinel,
            "last_sentinel_at_if_dispatched": decision.isoformat() if sentinel else req.last_sentinel_at,
            "selected_to_poll": scored[:req.budget_calls],
            "deferred_to_cache": scored[req.budget_calls:],
        }

    def predict_spatial(self, req: SpatialInferenceRequest) -> dict[str, Any]:
        hw = norm_highway(req.highway)
        metadata = {
            "highway": hw,
            "estimator": API_SPATIAL_ESTIMATOR,
            "search_radius_m": API_SPATIAL_RADIUS_M,
        }
        unknown = {**metadata, "estimated_delay_ratio": None,
                   "congestion_tier": None, "congestion_label": "Unknown"}
        if hw not in ARTERIAL_HIGHWAYS:
            return {**unknown, "status": "UNSUPPORTED_LOCAL_STREET"}

        if req.live_leg_delays is not None:
            delays_map = req.live_leg_delays
            snapshot_label = "caller_override"
            freshness = "caller_age_unspecified"
            if req.leg_ages_minutes is not None:
                delays_map = {lid: value for lid, value in delays_map.items()
                              if 0 <= req.leg_ages_minutes.get(lid, math.inf) <= 60}
                freshness = "caller_age_at_most_60_minutes"
        elif self.snapshots:
            idx = -1 if req.snapshot_index is None else req.snapshot_index
            if idx < -len(self.snapshots) or idx >= len(self.snapshots):
                raise HTTPException(400, f"snapshot_index {idx} out of range")
            snap = self.snapshots[idx]
            delays_map = {}
            for lid, rec in snap.get("legs", {}).items():
                if lid not in self.leg_catalog or rec.get("detour_flag"):
                    continue
                ratio = rec.get("static_delay_ratio")
                duration = rec.get("duration_sec")
                if ratio is None and isinstance(duration, (int, float)) and math.isfinite(duration) and duration > 0:
                    baseline = self.leg_catalog[lid]["expected_free_flow_sec"]
                    ratio = min(6.0, max(0.5, duration / baseline))
                if isinstance(ratio, (int, float)):
                    delays_map[lid] = ratio
            snapshot_label = str(snap.get("beirut_label", snap.get("snapshot_id", "unknown")))
            freshness = "archived_snapshot"
        else:
            raise HTTPException(503, "No snapshot delay data loaded and no live_leg_delays provided")

        candidates = rank_midpoint_probes((req.lon, req.lat), hw, req.bearing_deg, self.leg_catalog)
        if not candidates:
            return {**unknown, "status": "OUTSIDE_SEARCH_RADIUS"}
        est_ratio, probes = estimate_midpoint_delay(candidates, delays_map)
        if est_ratio is None:
            return {**unknown, "status": "NO_USABLE_PROBES"}

        tier = classify_tier(est_ratio)
        weight_sum = sum(w for w, _, _, _ in probes)
        return {
            **metadata,
            "status": "INFERRED",
            "snapshot": snapshot_label,
            "freshness": freshness,
            "nearest_probe_m": round(min(d for _, d, _, _ in probes), 1),
            "estimated_delay_ratio": round(est_ratio, 3),
            "congestion_tier": tier,
            "congestion_label": TIER_NAMES[tier],
            "validation_benchmark": self.spatial_evaluation,
            "contributing_legs": [
                {
                    "leg_id": lid, "corridor_id": self.leg_catalog[lid]["corridor_id"],
                    "distance_m": round(d, 1), "weight": round(w / weight_sum, 4),
                    "observed_delay_ratio": round(val, 3),
                }
                for w, d, lid, val in probes
            ],
        }


_service_holder: dict[str, TrafficInferenceService | None] = {"instance": None}


def get_service() -> TrafficInferenceService:
    if _service_holder["instance"] is None:
        _service_holder["instance"] = TrafficInferenceService()
    return _service_holder["instance"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_service()
    yield
    _service_holder["instance"] = None


app = FastAPI(
    title="Greater Beirut Budget-Constrained Traffic Sensing API",
    description="EECE 490 Path A inference API serving Stage B refresh predictions, budgeted scheduling, and Stage C guarded spatial inference.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def root():
    if DEFAULT_MAP_DIR.exists() and (DEFAULT_MAP_DIR / "index.html").exists():
        return RedirectResponse(url="/map/")
    return JSONResponse({"service": "beirut-traffic-sensing", "docs": "/docs", "health": "/health"})


@app.get("/health")
def health() -> dict[str, Any]:
    svc = get_service()
    return {
        "status": "ok",
        "model_loaded": svc.estimator is not None,
        "candidate_id": svc.model_bundle.get("candidate_id"),
        "model_sha256": svc.model_sha256,
        "model_manifest": svc.model_manifest["status"],
        "corridor_count": len(svc.corridors),
        "leg_count": len(svc.leg_catalog),
        "snapshots_loaded": len(svc.snapshots),
        "spatial_search_radius_m": API_SPATIAL_RADIUS_M,
        "map_mounted": DEFAULT_MAP_DIR.exists() and (DEFAULT_MAP_DIR / "index.html").exists(),
    }


@app.get("/model/info")
def model_info() -> dict[str, Any]:
    svc = get_service()
    return {
        "corridors_version": svc.config.get("corridors_version"),
        "graph_version": svc.config.get("graph_version"),
        "stage_b_model": {
            "candidate_id": svc.model_bundle.get("candidate_id"),
            "model_family": svc.model_bundle.get("model_family"),
            "feature_set": svc.model_bundle.get("feature_set"),
            "features": svc.model_features,
            "train_before": svc.model_bundle.get("train_before"),
            "test_from": svc.model_bundle.get("test_from"),
            "val_metrics": svc.model_bundle.get("val_metrics"),
            "sha256": svc.model_sha256,
            "manifest_check": svc.model_manifest,
        },
        "stage_c_spatial": {
            "deployed_estimator": API_SPATIAL_ESTIMATOR,
            "search_radius_m": API_SPATIAL_RADIUS_M,
            "deployed_estimator_benchmark": svc.spatial_evaluation,
        },
        "external_validation_google_vs_mapbox": svc.external_val,
    }


@app.get("/corridors")
def list_corridors(
    sector: str | None = Query(default=None),
    stratum: str | None = Query(default=None),
) -> dict[str, Any]:
    svc = get_service()
    filtered = [
        {
            "corridor_id": c["corridor_id"],
            "name": c["name"],
            "sector": c["sector"],
            "direction": c["direction"],
            "stratum": c["stratum"],
            "leg_count": c["leg_count"],
            "expected_distance_m": c["expected_distance_m"],
            "expected_free_flow_sec": c["expected_free_flow_sec"],
        }
        for c in svc.corridors
        if (sector is None or c["sector"] == sector) and (stratum is None or c["stratum"] == stratum)
    ]
    return {"corridors_version": svc.config.get("corridors_version"), "count": len(filtered), "corridors": filtered}


@app.post("/predict/refresh")
def predict_refresh(req: RefreshPredictionRequest) -> dict[str, Any]:
    return get_service().predict_refresh(req)


@app.post("/predict/schedule")
def predict_schedule(req: SchedulePredictionRequest) -> dict[str, Any]:
    return get_service().predict_schedule(req)


@app.post("/predict/spatial")
def predict_spatial(req: SpatialInferenceRequest) -> dict[str, Any]:
    return get_service().predict_spatial(req)


@app.exception_handler(RequestValidationError)
async def handle_request_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Overflowed numbers can also occur inside nested validation-error inputs.
    errors = jsonable_encoder(exc.errors(), custom_encoder={
        float: lambda value: value if math.isfinite(value) else str(value)
    })
    return JSONResponse(status_code=422, content={"detail": errors})


if DEFAULT_MAP_DIR.exists() and (DEFAULT_MAP_DIR / "index.html").exists():
    app.mount("/map", StaticFiles(directory=str(DEFAULT_MAP_DIR), html=True), name="beirut_map")
