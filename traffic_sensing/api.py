"""Dockerized FastAPI serving endpoint for Greater Beirut traffic inference & map UI (Path A).

Exposes Stage B refresh classification, budgeted corridor batch scheduling, guarded Stage C
spatial traffic inference, model/validation metadata, and the interactive Beirut Leaflet map.

Run locally:
    uvicorn traffic_sensing.api:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import math
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .corridor_study import TIER_NAMES, classify_tier
from .road_graph import haversine_m
from .spatial_inference import ARTERIAL_HIGHWAYS, highway_rank, kernel_weight, norm_highway

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = Path(
    os.environ.get("MODEL_PATH", REPO_ROOT / "outputs" / "corridor_study_nov28" / "selected_model.joblib")
)
DEFAULT_CORRIDORS_CONFIG = Path(
    os.environ.get("CORRIDORS_CONFIG", REPO_ROOT / "config" / "beirut_corridors.json")
)
DEFAULT_SPATIAL_REPORT = Path(
    os.environ.get("SPATIAL_REPORT_PATH", REPO_ROOT / "outputs" / "spatial_inference" / "report.json")
)
DEFAULT_EXTERNAL_VAL = Path(
    os.environ.get("EXTERNAL_VAL_PATH", REPO_ROOT / "outputs" / "external_validation" / "validation_report.json")
)
DEFAULT_MAP_DIR = Path(
    os.environ.get("MAP_DIR", REPO_ROOT / "outputs" / "beirut_corridor_map")
)


class RefreshPredictionRequest(BaseModel):
    """Feature payload matching Stage B `hist_gbdt__history` inputs (unknown history falls back cleanly to NaN)."""

    corridor_id: str | None = Field(default=None, description="Optional corridor ID to auto-populate defaults.")
    age_minutes: float = Field(ge=0.0, description="Minutes elapsed since the cached observation.")
    last_delay_ratio: float = Field(ge=0.5, le=10.0, description="Last observed delay ratio vs. 03:00 AM baseline.")
    last_speed_kph: float = Field(gt=0.0, le=150.0, description="Last observed corridor speed (km/h).")
    last_delay_delta: float = Field(default=0.0, description="Recent change in delay ratio.")
    last_tier: int = Field(default=0, ge=0, le=3, description="Congestion tier 0 (Free Flow) to 3 (Severe).")
    hour_beirut: float = Field(ge=0.0, lt=24.0, description="Beirut local hour in [0, 24).")
    day_of_week: int = Field(default=0, ge=0, le=6, description="Monday=0 .. Sunday=6.")
    is_weekend: int = Field(default=0, ge=0, le=1, description="1 for Saturday/Sunday else 0.")
    hist_mean_delay_ratio: float | None = Field(default=None, description="Historical mean delay ratio for corridor.")
    hist_p90_delay_ratio: float | None = Field(default=None, description="Historical 90th-percentile delay ratio.")
    hist_change_rate_per_hr: float | None = Field(default=None, description="Historical change rate per hour.")
    hist_support_days: float | None = Field(default=None, description="Number of distinct observed history days.")
    threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Decision threshold for POLL_NOW.")


class CorridorScheduleItem(RefreshPredictionRequest):
    corridor_id: str


class SchedulePredictionRequest(BaseModel):
    budget_calls: int = Field(ge=1, le=500, description="Maximum number of corridors to poll in this slot.")
    corridors: list[CorridorScheduleItem] = Field(min_length=1)


class SpatialInferenceRequest(BaseModel):
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    highway: str = Field(default="secondary", description="OSM road class (e.g., motorway, primary, secondary).")
    bearing_deg: float | None = Field(default=None, ge=0.0, lt=360.0, description="Optional road heading in degrees.")
    snapshot_index: int | None = Field(default=None, description="Optional snapshot index in snapshots.json (-1 = latest).")
    live_leg_delays: dict[str, float] | None = Field(default=None, description="Optional override map of leg_id -> delay_ratio.")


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

        self.leg_catalog: list[dict[str, Any]] = []
        for c in self.corridors:
            for leg in c["legs"]:
                mid_lat = 0.5 * (float(leg["start_lat"]) + float(leg["end_lat"]))
                mid_lon = 0.5 * (float(leg["start_lon"]) + float(leg["end_lon"]))
                sb = float(leg.get("start_bearing", 0.0))
                hw = norm_highway(leg.get("dominant_highway"))
                self.leg_catalog.append(
                    {
                        "leg_id": str(leg["leg_id"]),
                        "corridor_id": str(c["corridor_id"]),
                        "mid_lat": mid_lat,
                        "mid_lon": mid_lon,
                        "bearing_deg": sb,
                        "highway": hw,
                        "highway_rank": highway_rank(hw),
                    }
                )

        if not self.model_path.exists():
            raise FileNotFoundError(f"Missing trained model artifact: {self.model_path}")
        self.model_bundle: dict[str, Any] = joblib.load(self.model_path)
        self.estimator = self.model_bundle["estimator"]
        self.model_features: list[str] = list(self.model_bundle["features"])

        self.spatial_report: dict[str, Any] = (
            json.loads(self.spatial_report_path.read_text(encoding="utf-8"))
            if self.spatial_report_path.exists()
            else {}
        )
        self.validated_radius_m: float = float(self.spatial_report.get("validated_radius_m", 750.0))

        self.external_val: dict[str, Any] = (
            json.loads(self.external_val_path.read_text(encoding="utf-8"))
            if self.external_val_path.exists()
            else {}
        )

        self.snapshots: list[dict[str, Any]] = []
        snap_file = self.map_dir / "snapshots.json"
        if snap_file.exists():
            snap_payload = json.loads(snap_file.read_text(encoding="utf-8"))
            self.snapshots = list(snap_payload.get("snapshots", []))

    def _build_feature_row(self, req: RefreshPredictionRequest) -> dict[str, float]:
        angle = 2.0 * math.pi * float(req.hour_beirut) / 24.0
        row = {
            "age_minutes": float(req.age_minutes),
            "last_delay_ratio": float(req.last_delay_ratio),
            "last_speed_kph": float(req.last_speed_kph),
            "last_delay_delta": float(req.last_delay_delta),
            "last_tier": float(req.last_tier),
            "hour_sin": math.sin(angle),
            "hour_cos": math.cos(angle),
            "day_of_week": float(req.day_of_week),
            "is_weekend": float(req.is_weekend),
            "hist_mean_delay_ratio": float("nan") if req.hist_mean_delay_ratio is None else float(req.hist_mean_delay_ratio),
            "hist_p90_delay_ratio": float("nan") if req.hist_p90_delay_ratio is None else float(req.hist_p90_delay_ratio),
            "hist_change_rate_per_hr": float("nan") if req.hist_change_rate_per_hr is None else float(req.hist_change_rate_per_hr),
            "hist_support_days": float("nan") if req.hist_support_days is None else float(req.hist_support_days),
        }
        return {col: row.get(col, float("nan")) for col in self.model_features}

    def predict_refresh(self, req: RefreshPredictionRequest) -> dict[str, Any]:
        frame = pd.DataFrame([self._build_feature_row(req)], columns=self.model_features)
        prob = float(np.clip(self.estimator.predict_proba(frame)[0, 1], 0.0, 1.0))
        return {
            "corridor_id": req.corridor_id,
            "refresh_probability": round(prob, 4),
            "recommended_action": "POLL_NOW" if prob >= req.threshold else "USE_CACHE",
            "threshold": req.threshold,
            "model_candidate": self.model_bundle.get("candidate_id"),
        }

    def predict_schedule(self, req: SchedulePredictionRequest) -> dict[str, Any]:
        rows = [self._build_feature_row(item) for item in req.corridors]
        frame = pd.DataFrame(rows, columns=self.model_features)
        probs = np.clip(self.estimator.predict_proba(frame)[:, 1], 0.0, 1.0)
        scored = [
            {
                "corridor_id": item.corridor_id,
                "refresh_probability": round(float(p), 4),
                "age_minutes": item.age_minutes,
                "last_delay_ratio": item.last_delay_ratio,
            }
            for item, p in zip(req.corridors, probs)
        ]
        scored.sort(key=lambda r: (-r["refresh_probability"], r["corridor_id"]))
        k = min(req.budget_calls, len(scored))
        return {
            "budget_calls": req.budget_calls,
            "total_candidates": len(scored),
            "model_candidate": self.model_bundle.get("candidate_id"),
            "selected_to_poll": scored[:k],
            "deferred_to_cache": scored[k:],
        }

    def predict_spatial(self, req: SpatialInferenceRequest) -> dict[str, Any]:
        hw = norm_highway(req.highway)
        if hw not in ARTERIAL_HIGHWAYS:
            return {
                "status": "UNSUPPORTED_LOCAL_STREET",
                "highway": hw,
                "estimated_delay_ratio": None,
                "congestion_tier": None,
                "congestion_label": "Unknown",
                "validated_radius_m": self.validated_radius_m,
                "warning": (
                    f"Highway class '{hw}' is outside the monitored arterial/tertiary hierarchy. "
                    "Local residential streets are never guessed without direct calibration."
                ),
            }

        if req.live_leg_delays is not None:
            delays_map = {str(k): float(v) for k, v in req.live_leg_delays.items()}
            snapshot_label = "caller_override"
        elif self.snapshots:
            idx = -1 if req.snapshot_index is None else req.snapshot_index
            if idx < -len(self.snapshots) or idx >= len(self.snapshots):
                raise HTTPException(status_code=400, detail=f"snapshot_index {idx} out of range [0, {len(self.snapshots) - 1}]")
            snap = self.snapshots[idx]
            delays_map = {
                str(lid): float(rec["delay_ratio"])
                for lid, rec in snap.get("legs", {}).items()
                if rec.get("delay_ratio") is not None
            }
            snapshot_label = str(snap.get("beirut_label", snap.get("snapshot_id", "unknown")))
        else:
            raise HTTPException(status_code=503, detail="No snapshot delay data loaded and no live_leg_delays provided.")

        req_rank = highway_rank(hw)
        candidates: list[tuple[float, float, dict[str, Any], float]] = []
        nearest_m = float("inf")
        for leg in self.leg_catalog:
            d = float(haversine_m((req.lon, req.lat), (leg["mid_lon"], leg["mid_lat"])))
            if d < nearest_m:
                nearest_m = d
            if d <= self.validated_radius_m and leg["leg_id"] in delays_map:
                align = (
                    math.cos(math.radians(req.bearing_deg - leg["bearing_deg"]))
                    if req.bearing_deg is not None
                    else 1.0
                )
                same_cls = 1.0 if abs(req_rank - leg["highway_rank"]) <= 1.0 else 0.0
                w = kernel_weight(d, align, same_cls, length_scale_m=600.0, use_abs_bearing=True)
                candidates.append((w, d, leg, delays_map[leg["leg_id"]]))

        if nearest_m > self.validated_radius_m or not candidates:
            return {
                "status": "OUTSIDE_VALIDATED_RADIUS",
                "highway": hw,
                "nearest_probe_m": round(nearest_m, 1) if math.isfinite(nearest_m) else None,
                "validated_radius_m": self.validated_radius_m,
                "estimated_delay_ratio": None,
                "congestion_tier": None,
                "congestion_label": "Unknown",
                "warning": (
                    f"Query location is {round(nearest_m, 1)} m from the nearest monitored leg, "
                    f"exceeding the Stage C validated inference radius of {self.validated_radius_m:.0f} m."
                ),
            }

        candidates.sort(key=lambda item: (-item[0], item[1]))
        top_k = candidates[:3]
        w_sum = sum(item[0] for item in top_k)
        est_ratio = sum(item[0] * item[3] for item in top_k) / max(1e-12, w_sum)
        tier = classify_tier(est_ratio)
        bm = self.spatial_report.get("best_model_metrics", {})

        return {
            "status": "INFERRED",
            "highway": hw,
            "snapshot": snapshot_label,
            "nearest_probe_m": round(min(item[1] for item in top_k), 1),
            "validated_radius_m": self.validated_radius_m,
            "estimated_delay_ratio": round(est_ratio, 3),
            "congestion_tier": tier,
            "congestion_label": TIER_NAMES[tier],
            "validation_benchmark": {
                "model": self.spatial_report.get("best_model", "graph_idw"),
                "lso_delay_ratio_mae": bm.get("delay_ratio_mae"),
                "lso_speed_mae_kph": bm.get("speed_mae_kph"),
                "lso_tier_within1_acc": bm.get("tier_within1_acc"),
            },
            "contributing_legs": [
                {
                    "leg_id": leg["leg_id"],
                    "corridor_id": leg["corridor_id"],
                    "distance_m": round(d, 1),
                    "weight": round(w / w_sum, 4),
                    "observed_delay_ratio": round(val, 3),
                }
                for w, d, leg, val in top_k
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
        "corridor_count": len(svc.corridors),
        "leg_count": len(svc.leg_catalog),
        "snapshots_loaded": len(svc.snapshots),
        "validated_radius_m": svc.validated_radius_m,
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
        },
        "stage_c_spatial": {
            "best_model": svc.spatial_report.get("best_model"),
            "validated_radius_m": svc.validated_radius_m,
            "best_model_metrics": svc.spatial_report.get("best_model_metrics"),
            "network_extension": svc.spatial_report.get("network_extension"),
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


if DEFAULT_MAP_DIR.exists() and (DEFAULT_MAP_DIR / "index.html").exists():
    app.mount("/map", StaticFiles(directory=str(DEFAULT_MAP_DIR), html=True), name="beirut_map")
