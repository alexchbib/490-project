"""Real Greater Beirut corridor ML study, budgeted replay & learning-curve benchmark (Phase 6).

Consumes collected multi-corridor observations (`observations.csv` + `weather.csv`, either
locally or directly from a git branch like `origin/data-collection`), computes leakage-free
training baselines, evaluates 4 model families across 3 feature ablations, and runs a
corridor-level budgeted replay using time-weighted metrics.

Example:
    python -m traffic_sensing.corridor_study --git-ref origin/data-collection --min-train-days 2 --min-val-days 1 --learning-curve
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import heapq
import io
from itertools import count
import json
import math
import os
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

os.environ.setdefault("MPLCONFIGDIR", "/tmp/traffic-sensing-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import dump
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .corridor_audit import AUDIT_KEYS, _read_text_from_git_or_dir

DEFAULT_CORRIDORS_CONFIG = Path(__file__).resolve().parent.parent / "config" / "beirut_corridors.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "corridor_study"
LOCAL_TZ = ZoneInfo("Asia/Beirut")

CORE_FEATURES = [
    "age_minutes",
    "last_delay_ratio",
    "last_speed_kph",
    "last_delay_delta",
    "last_tier",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
]
HISTORY_FEATURES = [
    "hist_mean_delay_ratio",
    "hist_p90_delay_ratio",
    "hist_change_rate_per_hr",
    "hist_support_days",
]
WEATHER_FEATURES = [
    "rain_condition",
    "rain_onset",
    "weather_age_minutes",
    "weather_missing",
]

FEATURE_SETS: dict[str, list[str]] = {
    "core": CORE_FEATURES,
    "history": CORE_FEATURES + HISTORY_FEATURES,
    "weather": CORE_FEATURES + HISTORY_FEATURES + WEATHER_FEATURES,
}

MODEL_FAMILIES = ("constant_prior", "logistic", "random_forest", "hist_gbdt")
COMPLEXITY_RANK = {"constant_prior": 0, "logistic": 1, "random_forest": 2, "hist_gbdt": 3}

TIER_NAMES = {
    0: "Free Flow (<1.20x)",
    1: "Moderate (1.20-1.55x)",
    2: "Heavy (1.55-2.10x)",
    3: "Severe (>=2.10x)",
}


def utc_ts(value: str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def classify_tier(delay_ratio: float) -> int:
    if delay_ratio < 1.20:
        return 0
    if delay_ratio < 1.55:
        return 1
    if delay_ratio < 2.10:
        return 2
    return 3


def is_material_change(
    cached_dur: float,
    cached_ratio: float,
    cached_tier: int,
    target_dur: float,
    target_ratio: float,
    target_tier: int,
) -> int:
    """Noise-resistant hybrid change label combining numerical shift and tier hysteresis."""
    abs_shift = abs(target_dur - cached_dur)
    rel_shift = abs_shift / max(1.0, cached_dur)
    ratio_shift = abs(target_ratio - cached_ratio)
    if abs_shift < 15.0:
        return 0
    if rel_shift >= 0.20:
        return 1
    if target_tier != cached_tier and ratio_shift >= 0.18:
        return 1
    return 0


def load_corridor_dataset(
    config_path: Path = DEFAULT_CORRIDORS_CONFIG,
    data_dir: Path | None = None,
    git_ref: str | None = None,
    git_subdir: str = "data/beirut_corridors_live",
    route_audit: Path | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Load corridors config, observations.csv, and weather.csv cleanly."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    obs_text = _read_text_from_git_or_dir("observations.csv", data_dir, git_ref, git_subdir)
    if not obs_text or not obs_text.strip():
        raise FileNotFoundError("Could not find observations.csv in data source")

    obs_df = pd.read_csv(io.StringIO(obs_text))
    if obs_df.empty:
        raise ValueError("observations.csv contains zero rows")

    version = config["corridors_version"]
    leg_keys = {(c["corridor_id"], leg["leg_id"]) for c in config["corridors"] for leg in c["legs"]}
    obs_df = obs_df.loc[(obs_df["status"] == "SUCCEEDED") & (obs_df["corridors_version"] == version)].copy()
    if obs_df.empty:
        raise ValueError(f"No successful observations for corridor configuration {version}")
    if set(zip(obs_df["corridor_id"], obs_df["leg_id"])) - leg_keys:
        raise ValueError(f"Observations contain unknown legs for {version}")
    if obs_df["provider"].isna().any() or obs_df["provider"].nunique() != 1:
        raise ValueError("Study one traffic provider at a time")
    obs_df["detour_flag"] = obs_df["detour_flag"].astype(str).str.lower().ne("false")
    if route_audit is not None:
        audit = pd.read_csv(route_audit)
        if set(audit["graph_version"]) != {config["graph_version"]}:
            raise ValueError("Route audit graph version differs from the study graph")
        keys = AUDIT_KEYS + ["request_started_at", "available_at"]
        obs_df = obs_df.merge(audit[keys + ["route_status"]], on=keys, how="left", validate="many_to_one")
        if not obs_df["route_status"].isin(("usable", "diverted", "uncertain")).all():
            raise ValueError("Route audit must cover every selected observation. Regenerate it from the same data.")
        obs_df["detour_flag"] |= obs_df["route_status"].ne("usable")
    obs_df["duration_sec"] = pd.to_numeric(obs_df["duration_sec"], errors="coerce")
    obs_df["distance_m"] = pd.to_numeric(obs_df["distance_m"], errors="coerce")
    obs_df["expected_distance_m"] = pd.to_numeric(obs_df["expected_distance_m"], errors="coerce")
    obs_df["expected_free_flow_sec"] = pd.to_numeric(obs_df["expected_free_flow_sec"], errors="coerce")
    obs_df["live_speed_kph"] = pd.to_numeric(obs_df["live_speed_kph"], errors="coerce")
    required = obs_df[["duration_sec", "distance_m", "expected_distance_m", "expected_free_flow_sec"]]
    obs_df = obs_df.loc[(np.isfinite(required) & (required > 0)).all(axis=1)].copy()
    speed = obs_df["live_speed_kph"]
    obs_df.loc[~np.isfinite(speed) | (speed <= 0), "live_speed_kph"] = np.nan

    obs_df["req_ts"] = pd.to_datetime(obs_df["request_started_at"], utc=True, format="mixed")
    obs_df["avail_ts"] = pd.to_datetime(obs_df["available_at"], utc=True, format="mixed")
    if (obs_df["avail_ts"].isna() | obs_df["req_ts"].isna() | (obs_df["avail_ts"] < obs_df["req_ts"])).any():
        raise ValueError("Each observation needs a response time at or after its request time")
    obs_df["beirut_dt"] = obs_df["req_ts"].dt.tz_convert(LOCAL_TZ)
    obs_df["local_date"] = obs_df["beirut_dt"].dt.date
    obs_df = (
        obs_df.sort_values(["req_ts", "leg_id"])
        .drop_duplicates(subset=["snapshot_id", "leg_id"], keep="first")
        .reset_index(drop=True)
    )

    weather_text = _read_text_from_git_or_dir("weather.csv", data_dir, git_ref, git_subdir)
    if weather_text and weather_text.strip():
        weather_df = pd.read_csv(io.StringIO(weather_text))
        if not weather_df.empty:
            weather_df["cap_ts"] = pd.to_datetime(weather_df["captured_at"], utc=True, format="mixed")
            weather_df["rain_condition"] = pd.to_numeric(
                weather_df["rain_condition"], errors="coerce"
            ).fillna(0.0)
            weather_df["weather_missing"] = pd.to_numeric(
                weather_df["weather_missing"], errors="coerce"
            ).fillna(1.0)
            weather_df = weather_df.sort_values("cap_ts").reset_index(drop=True)
        else:
            weather_df = pd.DataFrame(columns=["cap_ts", "rain_condition", "weather_missing"])
    else:
        weather_df = pd.DataFrame(columns=["cap_ts", "rain_condition", "weather_missing"])

    return config, obs_df, weather_df


def build_weather_lookup(weather_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert weather DataFrame into a sorted list of valid weather dicts for fast causal lookup."""
    if weather_df is None or weather_df.empty:
        return []
    valid = weather_df[weather_df["weather_missing"] == 0].sort_values("cap_ts")
    records: list[dict[str, Any]] = []
    for row in valid.itertuples(index=False):
        records.append(
            {
                "cap_ts": row.cap_ts,
                "rain_condition": float(row.rain_condition),
            }
        )
    return records


def causal_weather_at(weather_records: list[dict[str, Any]], decision_at: pd.Timestamp) -> dict[str, float]:
    """Strictly causal Open-Meteo weather lookup (`captured_at <= decision_at`, <= 90 min old)."""
    if not weather_records:
        return {
            "rain_condition": 0.0,
            "rain_onset": 0.0,
            "weather_age_minutes": float("nan"),
            "weather_missing": 1.0,
        }
    eligible = [r for r in weather_records if r["cap_ts"] <= decision_at]
    if not eligible:
        return {
            "rain_condition": 0.0,
            "rain_onset": 0.0,
            "weather_age_minutes": float("nan"),
            "weather_missing": 1.0,
        }
    latest = eligible[-1]
    age_min = (decision_at - latest["cap_ts"]).total_seconds() / 60.0
    if age_min > 90.0:
        return {
            "rain_condition": 0.0,
            "rain_onset": 0.0,
            "weather_age_minutes": float("nan"),
            "weather_missing": 1.0,
        }
    rain_now = float(latest["rain_condition"])
    rain_onset = 0.0
    if rain_now == 1.0 and len(eligible) >= 2:
        prev = eligible[-2]
        gap_min = (latest["cap_ts"] - prev["cap_ts"]).total_seconds() / 60.0
        if 0.0 < gap_min <= 180.0 and float(prev["rain_condition"]) == 0.0:
            rain_onset = 1.0
    return {
        "rain_condition": rain_now,
        "rain_onset": rain_onset,
        "weather_age_minutes": round(age_min, 2),
        "weather_missing": 0.0,
    }


def resolve_chronological_splits(
    obs_df: pd.DataFrame,
    train_before: str | None = None,
    test_from: str | None = None,
    train_days: int | None = None,
    val_days: int | None = None,
) -> tuple[pd.Timestamp, pd.Timestamp, dict[str, Any]]:
    """Determine strict UTC train/validation/test cutoffs."""
    if train_before and test_from:
        t_b = utc_ts(train_before)
        t_f = utc_ts(test_from)
        if t_b >= t_f:
            raise ValueError("--train-before must precede --test-from")
        return t_b, t_f, {"mode": "explicit_cutoffs"}

    unique_dates = sorted(obs_df["local_date"].unique())
    n_days = len(unique_dates)
    if n_days < 3:
        raise ValueError(
            f"Need at least 3 distinct Beirut local dates for train/val/test splits (found {n_days})"
        )

    if train_days is not None and val_days is not None:
        if train_days < 1 or val_days < 1 or train_days + val_days >= n_days:
            raise ValueError(
                f"Invalid day counts (train={train_days}, val={val_days}) for {n_days} observed dates"
            )
        tr_d, va_d = train_days, val_days
    else:
        if n_days == 3:
            tr_d, va_d = 1, 1
        elif n_days == 4:
            tr_d, va_d = 2, 1
        else:
            te_d = max(1, min(2, round(0.22 * n_days)))
            va_d = max(1, min(2, (n_days - te_d) // 3))
            tr_d = n_days - va_d - te_d

    val_start_date = unique_dates[tr_d]
    test_start_date = unique_dates[tr_d + va_d]
    t_b = pd.Timestamp(val_start_date, tz=LOCAL_TZ).tz_convert("UTC")
    t_f = pd.Timestamp(test_start_date, tz=LOCAL_TZ).tz_convert("UTC")
    return t_b, t_f, {
        "mode": "auto_local_days",
        "total_local_dates": n_days,
        "train_dates": [str(d) for d in unique_dates[:tr_d]],
        "val_dates": [str(d) for d in unique_dates[tr_d : tr_d + va_d]],
        "test_dates": [str(d) for d in unique_dates[tr_d + va_d :]],
    }


def apply_training_free_flow_baseline(
    obs_df: pd.DataFrame,
    train_before: pd.Timestamp,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Compute fixed per-leg baseline_ff_sec & baseline_distance_m from TRAINING data ONLY."""
    df = obs_df.copy()
    train_mask = (df["req_ts"] < train_before) & (df["avail_ts"] < train_before)
    train_only = df[train_mask & ~df["detour_flag"]]
    if not train_mask.any():
        raise ValueError("No observations fall before train_before to establish baselines")

    baselines: dict[str, dict[str, float]] = {}
    for leg_id, grp in df.groupby("leg_id"):
        tr_grp = train_only[train_only["leg_id"] == leg_id]
        if tr_grp.empty:
            ff_sec = float(grp["expected_free_flow_sec"].iloc[0])
            base_dist = float(grp["expected_distance_m"].iloc[0])
            source = "osm_expected_fallback"
        else:
            overnight = tr_grp[tr_grp["beirut_dt"].dt.hour < 5]
            if len(overnight) >= 2:
                ff_sec = float(overnight["duration_sec"].median())
                source = "train_overnight_median"
            else:
                ff_sec = float(np.percentile(tr_grp["duration_sec"], 5))
                source = "train_p05"
            base_dist = float(tr_grp["distance_m"].median())
        baselines[str(leg_id)] = {
            "baseline_ff_sec": max(1.0, round(ff_sec, 2)),
            "baseline_distance_m": max(1.0, round(base_dist, 1)),
            "source": source,
        }

    df["baseline_ff_sec"] = df["leg_id"].map(lambda lid: baselines[str(lid)]["baseline_ff_sec"])
    df["baseline_distance_m"] = df["leg_id"].map(lambda lid: baselines[str(lid)]["baseline_distance_m"])
    df["delay_ratio"] = df["duration_sec"] / df["baseline_ff_sec"]
    df["detour_pct"] = (df["distance_m"] - df["baseline_distance_m"]) / df["baseline_distance_m"]
    df["detour_flag"] |= df["detour_pct"].abs() > 0.15
    df["tier"] = df["delay_ratio"].map(classify_tier).astype(int)
    return df, baselines


def _compute_historical_profile(
    leg_records: list[dict[str, Any]],
    cached: dict[str, Any],
    decision_at: pd.Timestamp,
) -> dict[str, float]:
    """Compute prior-day leg history strictly available before decision & cached availability."""
    dec_local = decision_at.tz_convert(LOCAL_TZ)
    dec_date = dec_local.date()
    min_date = (dec_local - pd.Timedelta(days=28)).date()
    cutoff_avail = min(decision_at, cached["avail_ts"])

    eligible_by_day: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in leg_records:
        if row["detour_flag"]:
            continue
        rdate = row["local_date"]
        if not (min_date <= rdate < dec_date):
            continue
        if row["avail_ts"] <= cutoff_avail and row["req_ts"] < decision_at:
            eligible_by_day[rdate].append(row)

    support_days = len(eligible_by_day)
    if support_days < 1:
        return {
            "hist_mean_delay_ratio": float("nan"),
            "hist_p90_delay_ratio": float("nan"),
            "hist_change_rate_per_hr": float("nan"),
            "hist_support_days": 0.0,
        }

    dec_bucket = dec_local.hour // 2
    dec_weekend = dec_local.weekday() >= 5

    all_ratios: list[float] = []
    bucket_ratios: list[float] = []
    total_changes = 0.0
    total_exp_hr = 0.0
    bucket_changes = 0.0
    bucket_exp_hr = 0.0

    for day_rows in eligible_by_day.values():
        day_rows.sort(key=lambda r: r["req_ts"])
        for r in day_rows:
            all_ratios.append(float(r["delay_ratio"]))
            rdt = r["beirut_dt"]
            if (rdt.hour // 2 == dec_bucket) and ((rdt.weekday() >= 5) == dec_weekend):
                bucket_ratios.append(float(r["delay_ratio"]))
        for a, b in zip(day_rows, day_rows[1:]):
            gap_hr = (b["req_ts"] - a["req_ts"]).total_seconds() / 3600.0
            if 0.0 < gap_hr <= 2.5:
                chg = is_material_change(
                    a["duration_sec"], a["delay_ratio"], a["tier"],
                    b["duration_sec"], b["delay_ratio"], b["tier"],
                )
                total_changes += chg
                total_exp_hr += gap_hr
                bdt = b["beirut_dt"]
                if (bdt.hour // 2 == dec_bucket) and ((bdt.weekday() >= 5) == dec_weekend):
                    bucket_changes += chg
                    bucket_exp_hr += gap_hr

    broad_mean = float(np.mean(all_ratios))
    broad_p90 = float(np.percentile(all_ratios, 90))
    prior_n = 3.0
    if bucket_ratios:
        hist_mean = (sum(bucket_ratios) + prior_n * broad_mean) / (len(bucket_ratios) + prior_n)
        hist_p90 = (float(np.percentile(bucket_ratios, 90)) * len(bucket_ratios) + prior_n * broad_p90) / (
            len(bucket_ratios) + prior_n
        )
    else:
        hist_mean = broad_mean
        hist_p90 = broad_p90

    if total_exp_hr > 0:
        broad_rate = total_changes / total_exp_hr
        prior_hr = 2.0
        hist_rate = (bucket_changes + prior_hr * broad_rate) / (bucket_exp_hr + prior_hr)
    else:
        hist_rate = float("nan")

    return {
        "hist_mean_delay_ratio": round(hist_mean, 4),
        "hist_p90_delay_ratio": round(hist_p90, 4),
        "hist_change_rate_per_hr": round(hist_rate, 4) if math.isfinite(hist_rate) else float("nan"),
        "hist_support_days": float(support_days),
    }


def compute_single_leg_feature_row(
    leg_records: list[dict[str, Any]],
    cached: dict[str, Any],
    prev_cached: dict[str, Any] | None,
    decision_at: pd.Timestamp,
    weather_ctx: dict[str, float],
) -> dict[str, Any]:
    """Shared causal feature vector for both training examples and live replay scoring."""
    dec_local = decision_at.tz_convert(LOCAL_TZ)
    hour_float = dec_local.hour + dec_local.minute / 60.0
    age_min = max(0.0, (decision_at - cached["req_ts"]).total_seconds() / 60.0)
    delta = (
        float(cached["delay_ratio"]) - float(prev_cached["delay_ratio"])
        if prev_cached is not None
        else 0.0
    )
    hist = _compute_historical_profile(leg_records, cached, decision_at)
    return {
        "age_minutes": round(age_min, 2),
        "last_delay_ratio": float(cached["delay_ratio"]),
        "last_speed_kph": float(cached["live_speed_kph"]) if pd.notna(cached["live_speed_kph"]) else float("nan"),
        "last_delay_delta": round(delta, 4),
        "last_tier": float(cached["tier"]),
        "hour_sin": math.sin(2.0 * math.pi * hour_float / 24.0),
        "hour_cos": math.cos(2.0 * math.pi * hour_float / 24.0),
        "day_of_week": float(dec_local.weekday()),
        "is_weekend": float(dec_local.weekday() >= 5),
        **hist,
        **weather_ctx,
    }


def build_supervised_examples(
    obs_df: pd.DataFrame,
    weather_records: list[dict[str, Any]],
    offsets: tuple[int, ...] = (1, 2, 4, 8),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build supervised refresh-needed examples across cached lags (excluding detour anomalies)."""
    non_detour = obs_df[~obs_df["detour_flag"]].copy()
    excluded_detours = int(obs_df["detour_flag"].sum())

    records_by_leg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in non_detour.to_dict("records"):
        records_by_leg[str(rec["leg_id"])].append(rec)

    # Cache weather lookups per unique snapshot timestamp
    weather_cache: dict[pd.Timestamp, dict[str, float]] = {}
    rows: list[dict[str, Any]] = []

    for leg_id, group in sorted(records_by_leg.items()):
        group.sort(key=lambda r: r["req_ts"])
        for target_idx, target in enumerate(group):
            dec_at = target["req_ts"]
            if dec_at not in weather_cache:
                weather_cache[dec_at] = causal_weather_at(weather_records, dec_at)
            w_ctx = weather_cache[dec_at]
            known = [r for r in group[:target_idx] if r["avail_ts"] < dec_at]
            if not known:
                continue

            variants = []
            for off in offsets:
                if len(known) < off:
                    continue
                cached = known[-off]
                prev_cached = known[-off - 1] if len(known) > off else None
                feat = compute_single_leg_feature_row(group, cached, prev_cached, dec_at, w_ctx)
                label = is_material_change(
                    float(cached["duration_sec"]),
                    float(cached["delay_ratio"]),
                    int(cached["tier"]),
                    float(target["duration_sec"]),
                    float(target["delay_ratio"]),
                    int(target["tier"]),
                )
                variants.append(
                    {
                        "leg_id": leg_id,
                        "corridor_id": str(target["corridor_id"]),
                        "snapshot_id": str(target["snapshot_id"]),
                        "decision_at": dec_at,
                        "label_available_at": target["avail_ts"],
                        "cached_at": cached["req_ts"],
                        "cached_available_at": cached["avail_ts"],
                        "local_date": target["local_date"],
                        "cache_offset": off,
                        "refresh_needed": int(label),
                        **feat,
                    }
                )
            if variants:
                w = 1.0 / len(variants)
                for v in variants:
                    v["sample_weight"] = w
                    rows.append(v)

    examples_df = pd.DataFrame(rows)
    return examples_df, {
        "excluded_detour_rows": excluded_detours,
        "total_examples": len(examples_df),
        "distinct_targets": int(
            examples_df[["leg_id", "decision_at"]].drop_duplicates().shape[0]
        )
        if not examples_df.empty
        else 0,
    }


def _build_estimator(family: str):
    if family == "constant_prior":
        return DummyClassifier(strategy="prior")
    if family == "logistic":
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=500, random_state=42),
        )
    if family == "random_forest":
        return make_pipeline(
            SimpleImputer(strategy="constant", fill_value=-1.0, keep_empty_features=True),
            RandomForestClassifier(
                n_estimators=120,
                max_depth=6,
                max_leaf_nodes=24,
                min_samples_leaf=10,
                max_features=0.7,
                random_state=42,
                n_jobs=1,
            ),
        )
    if family == "hist_gbdt":
        return HistGradientBoostingClassifier(
            max_depth=4,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            learning_rate=0.05,
            max_iter=150,
            random_state=42,
        )
    raise ValueError(f"Unknown model family: {family}")


def _fit_estimator(estimator, family: str, X: pd.DataFrame, y: np.ndarray, weights: np.ndarray):
    if family == "logistic":
        estimator.fit(X, y, logisticregression__sample_weight=weights)
    elif family == "random_forest":
        estimator.fit(X, y, randomforestclassifier__sample_weight=weights)
    else:
        estimator.fit(X, y, sample_weight=weights)
    return estimator


def _predict_pos_prob(estimator, X: pd.DataFrame) -> np.ndarray:
    classes = list(estimator.classes_)
    if 1 not in classes:
        return np.zeros(len(X), dtype=float)
    return estimator.predict_proba(X)[:, classes.index(1)]


def _evaluate_probabilities(frame: pd.DataFrame, probs: np.ndarray) -> dict[str, Any]:
    y = frame["refresh_needed"].to_numpy(dtype=int)
    ev = frame[["leg_id", "decision_at", "local_date"]].copy()
    ev["sq_err"] = (probs - y) ** 2
    ev["p"] = probs
    ev["y"] = y
    grouped = ev.groupby(["leg_id", "decision_at", "local_date"], as_index=False).agg(
        sq_err=("sq_err", "mean"), p=("p", "mean"), y=("y", "mean")
    )
    daily = grouped.groupby("local_date")["sq_err"].mean()
    brier_daily_mean = float(daily.mean())
    daily_se = float(daily.std(ddof=1) / math.sqrt(len(daily))) if len(daily) > 1 else 0.0
    p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
    weights = frame["sample_weight"].to_numpy(dtype=float)

    pr_auc = None
    if len(np.unique(y)) == 2:
        pr_auc = round(float(average_precision_score(y, probs, sample_weight=weights)), 4)

    bins = []
    for low in np.linspace(0.0, 0.8, 5):
        high = low + 0.2
        mask = (probs >= low) & (probs <= high if low > 0.79 else probs < high)
        bins.append(
            {
                "bin": f"{low:.1f}-{high:.1f}",
                "count": int(mask.sum()),
                "mean_pred": round(float(probs[mask].mean()), 4) if mask.any() else None,
                "observed_rate": round(float(y[mask].mean()), 4) if mask.any() else None,
            }
        )

    return {
        "brier_score": round(brier_daily_mean, 5),
        "row_brier_score": round(float(brier_score_loss(y, probs, sample_weight=weights)), 5),
        "daily_standard_error": round(daily_se, 5),
        "log_loss": round(float(log_loss(y, p_clip, labels=[0, 1], sample_weight=weights)), 5),
        "pr_auc": pr_auc,
        "positive_prevalence": round(float(np.average(y, weights=weights)), 4),
        "calibration_bins": bins,
    }


def train_and_select_models(
    examples_df: pd.DataFrame,
    train_before: pd.Timestamp,
    test_from: pd.Timestamp,
    min_train_targets: int = 100,
    min_train_days: int = 2,
    min_val_targets: int = 30,
    min_val_days: int = 1,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Train 4 model families x 3 feature sets chronologically, freeze best on validation, evaluate test."""
    dec = examples_df["decision_at"]
    avail = examples_df["label_available_at"]
    train_df = examples_df[(dec < train_before) & (avail < train_before)].copy()
    val_df = examples_df[(dec >= train_before) & (dec < test_from) & (avail < test_from)].copy()
    test_df = examples_df[dec >= test_from].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            f"Empty partition (train={len(train_df)}, val={len(val_df)}, test={len(test_df)}). "
            "Collect more days or adjust split cutoffs."
        )

    def _part_stats(df: pd.DataFrame) -> dict[str, int]:
        return {
            "rows": int(len(df)),
            "unique_targets": int(df[["leg_id", "decision_at"]].drop_duplicates().shape[0]),
            "days": int(df["local_date"].nunique()),
            "positive_rows": int((df["refresh_needed"] == 1).sum()),
        }

    part_info = {
        "train": _part_stats(train_df),
        "validation": _part_stats(val_df),
        "test": _part_stats(test_df),
    }

    y_train = train_df["refresh_needed"].to_numpy(dtype=int)
    w_train = train_df["sample_weight"].to_numpy(dtype=float)

    enough = (
        part_info["train"]["unique_targets"] >= min_train_targets
        and part_info["train"]["days"] >= min_train_days
        and part_info["validation"]["unique_targets"] >= min_val_targets
        and part_info["validation"]["days"] >= min_val_days
        and len(np.unique(y_train)) == 2
    )

    candidate_specs: list[tuple[str, str, list[str]]] = [("constant_prior", "core", CORE_FEATURES)]
    for feat_name, cols in FEATURE_SETS.items():
        for family in ("logistic", "random_forest", "hist_gbdt"):
            candidate_specs.append((family, feat_name, cols))

    records: list[dict[str, Any]] = []
    artifacts: dict[str, dict[str, Any]] = {}

    for family, feat_name, cols in candidate_specs:
        cid = f"{family}__{feat_name}" if family != "constant_prior" else "constant_prior"
        eligible = enough or family == "constant_prior"
        effective_family = family if eligible else "constant_prior"
        est = _fit_estimator(_build_estimator(effective_family), effective_family, train_df[cols], y_train, w_train)

        tr_metrics = _evaluate_probabilities(train_df, _predict_pos_prob(est, train_df[cols]))
        va_metrics = _evaluate_probabilities(val_df, _predict_pos_prob(est, val_df[cols]))

        rec = {
            "candidate_id": cid,
            "model_family": family,
            "effective_model_family": effective_family,
            "feature_set": feat_name,
            "feature_count": len(cols) if eligible and family != "constant_prior" else 0,
            "eligible": eligible,
            "train_brier": tr_metrics["brier_score"],
            "val_brier": va_metrics["brier_score"],
            "val_daily_se": va_metrics["daily_standard_error"],
            "val_pr_auc": va_metrics["pr_auc"],
            "val_log_loss": va_metrics["log_loss"],
        }
        records.append(rec)
        artifacts[cid] = {
            "candidate_id": cid,
            "model_family": effective_family,
            "feature_set": feat_name,
            "features": cols,
            "estimator": est,
            "eligible": eligible,
            "train_before": train_before.isoformat(),
            "test_from": test_from.isoformat(),
            "val_metrics": va_metrics,
        }

    eligible_recs = [r for r in records if r["eligible"]]
    best_rec = min(eligible_recs, key=lambda r: r["val_brier"])
    tol = max(0.002, float(best_rec["val_daily_se"]))
    threshold = float(best_rec["val_brier"]) + tol
    competitive = [r for r in eligible_recs if float(r["val_brier"]) <= threshold]
    selected_rec = min(
        competitive,
        key=lambda r: (
            COMPLEXITY_RANK[r["model_family"]],
            r["feature_count"],
            r["val_brier"],
        ),
    )

    chosen_artifact = artifacts[selected_rec["candidate_id"]]
    baseline_artifact = artifacts["constant_prior"]

    # Freeze selection before touching final held-out test set
    chosen_test_metrics = _evaluate_probabilities(
        test_df, _predict_pos_prob(chosen_artifact["estimator"], test_df[chosen_artifact["features"]])
    )
    baseline_test_metrics = _evaluate_probabilities(
        test_df, _predict_pos_prob(baseline_artifact["estimator"], test_df[baseline_artifact["features"]])
    )

    summary = {
        "data_sufficient_for_ml": enough,
        "evidence_floors": {
            "min_train_targets": min_train_targets,
            "min_train_days": min_train_days,
            "min_val_targets": min_val_targets,
            "min_val_days": min_val_days,
        },
        "partitions": part_info,
        "selected_candidate": selected_rec["candidate_id"],
        "selection_rule": f"Simplest eligible candidate within max(0.002, val_daily_se={tol:.5f}) of best val Brier",
        "selected_validation_metrics": chosen_artifact["val_metrics"],
        "selected_test_metrics": chosen_test_metrics,
        "baseline_test_metrics": baseline_test_metrics,
    }
    return chosen_artifact, records, summary


def _difference(a: dict[str, Any], b: dict[str, Any]) -> int:
    return is_material_change(
        a["duration_sec"], a["delay_ratio"], a["tier"],
        b["duration_sec"], b["delay_ratio"], b["tier"],
    )


def _history_band(at: pd.Timestamp) -> int:
    return at.tz_convert(LOCAL_TZ).hour // 4


def fit_historical_change_weights(obs_df: pd.DataFrame, train_before: pd.Timestamp):
    """Fit relative change rates by corridor and Beirut time band on training data only."""
    training = obs_df.loc[
        (obs_df["req_ts"] < train_before) & (obs_df["avail_ts"] < train_before) & ~obs_df["detour_flag"]
    ].sort_values("req_ts")
    counts = defaultdict(int)
    exposure_hours = defaultdict(float)
    changes = defaultdict(int)
    support_days = defaultdict(set)
    for _, group in training.groupby(["corridor_id", "leg_id"]):
        records = group.to_dict("records")
        for old, new in zip(records, records[1:]):
            gap_hours = (new["req_ts"] - old["req_ts"]).total_seconds() / 3600
            if old["local_date"] != new["local_date"] or not 1 / 6 <= gap_hours <= 1.5:
                continue
            key = (new["corridor_id"], _history_band(new["req_ts"]))
            counts[key] += 1
            exposure_hours[key] += gap_hours
            changes[key] += _difference(old, new)
            support_days[key].add(new["local_date"])

    total_exposure = sum(exposure_hours.values())
    mean_rate = sum(changes.values()) / total_exposure if total_exposure else 0.0
    # Shrink noisy rates toward the training-wide rate. Sparse bands have weight 1
    # at replay time, the same priority they receive under oldest-first.
    prior_hours = 3.0
    weights = {
        key: (changes[key] + prior_hours * mean_rate) / (exposure + prior_hours) / mean_rate
        for key, exposure in exposure_hours.items()
        if mean_rate > 0 and counts[key] >= 4 and len(support_days[key]) >= 2
    }
    return weights, {
        "fit_before": train_before.isoformat(),
        "training_pairs": sum(counts.values()),
        "training_changes": sum(changes.values()),
        "supported_corridor_bands": len(weights),
        "corridors_with_supported_history": len({cid for cid, _ in weights}),
        "local_band_hours": 4,
        "fallback": "optimized_oldest_first",
    }


def _peak_hour(at: pd.Timestamp) -> bool:
    local = at.tz_convert(LOCAL_TZ)
    minute = 60 * local.hour + local.minute
    return 7 * 60 <= minute < 10 * 60 or 16 * 60 <= minute < 19 * 60 + 30


def _daily_quotas(snap_times, corridor_count, fraction, peak_weighted):
    """Give every policy the same integer budget per Beirut day, capped at one call per route per slot."""
    if not 0 <= fraction <= 1:
        raise ValueError("Budget fractions must be between 0 and 1")
    days = defaultdict(list)
    for index, at in enumerate(snap_times):
        days[at.tz_convert(LOCAL_TZ).date()].append(index)
    quotas = [0] * len(snap_times)
    daily_budgets = {}
    for day, indices in days.items():
        budget = round(len(indices) * corridor_count * fraction)
        daily_budgets[day.isoformat()] = budget
        peak = [peak_weighted and _peak_hour(snap_times[i]) for i in indices]
        n_peak = sum(peak)
        n_off_peak = len(indices) - n_peak
        if n_peak and n_off_peak:
            peak_allowance = min(corridor_count, 3 * budget / (3 * n_peak + n_off_peak))
            off_peak_allowance = (budget - n_peak * peak_allowance) / n_off_peak
        else:
            peak_allowance = off_peak_allowance = budget / len(indices)
        cumulative = 0.0
        assigned = 0
        for i, during_peak in zip(indices, peak):
            cumulative += peak_allowance if during_peak else off_peak_allowance
            awarded = math.floor(cumulative + 1e-8)
            quotas[i] = awarded - assigned
            assigned = awarded
    return quotas, daily_budgets


def sentinel_block(at: pd.Timestamp) -> int:
    return int(at.timestamp() // (3 * 3600))


def rank_refresh_corridors(
    corridor_legs: dict[str, list[str]],
    leg_length_m: dict[str, float],
    leg_probabilities: dict[str, float],
    leg_ages: dict[str, float],
    budget: int,
    sentinel_due: bool,
) -> tuple[list[str], dict[str, float], str | None]:
    """Order candidates by expected changed length and optionally reserve the first call."""
    scores = {
        cid: sum(leg_length_m[lid] * leg_probabilities.get(lid, 1.0) for lid in legs)
        for cid, legs in corridor_legs.items()
    }
    order = sorted(scores, key=lambda cid: (-scores[cid], cid))
    sentinel = None
    if budget > 0 and sentinel_due and corridor_legs:
        sentinel = max(
            corridor_legs,
            key=lambda cid: sum(leg_length_m[lid] * leg_ages.get(lid, 1440.0) for lid in corridor_legs[cid]),
        )
        order.remove(sentinel)
        order.insert(0, sentinel)
    return order, scores, sentinel


def replay_corridor_policies(
    config: dict[str, Any],
    obs_df: pd.DataFrame,
    weather_records: list[dict[str, Any]],
    selected_artifact: dict[str, Any],
    test_from: pd.Timestamp,
    budget_fractions: tuple[float, ...] = (0.10, 0.20, 0.35, 0.50, 0.75, 1.00),
    random_seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    *,
    historical_change_weights: dict[tuple[str, int], float] | None = None,
    policies: tuple[str, ...] = ("random_fixed", "optimized_fixed", "peak_hour", "optimized_oldest_first",
                                "historical_change", "optimized_ml", "hindsight_oracle"),
    cache_observer=None,
    decision_observer=None,
    sweep_observer=None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Replay fixed, peak-hour, oldest-first, historical-change and ML policies.

    sweep_observer, when given, is called once per policy run and sweep with that sweep's
    selection, the cache before the decision and each supported leg's scoring terms
    (supported, outdated, unknown, fresh60, eta_err, eta_pct_err, known length-minutes).
    It only reads the replay state; the returned rows are the same with or without it.
    """
    history_weights = historical_change_weights or {}
    corridors = config["corridors"]
    corridor_ids = [c["corridor_id"] for c in corridors]
    corridor_legs: dict[str, list[str]] = {
        c["corridor_id"]: [leg["leg_id"] for leg in c["legs"]] for c in corridors
    }
    leg_length_m: dict[str, float] = {}
    for c in corridors:
        for leg in c["legs"]:
            leg_length_m[leg["leg_id"]] = float(leg["expected_distance_m"])
    all_legs = sorted(leg_length_m)
    total_target_len_m = sum(leg_length_m.values())

    # Greedy spatial ordering of corridors by marginal unique directed edge length
    remaining_cids = list(corridor_ids)
    covered_edges: set[int] = set()
    corridor_edges = {
        c["corridor_id"]: {eid for leg in c["legs"] for eid in leg["edge_ids"]} for c in corridors
    }
    edge_len_lookup: dict[int, float] = {}
    for c in corridors:
        for leg in c["legs"]:
            per_e = float(leg["expected_distance_m"]) / max(1, len(leg["edge_ids"]))
            for eid in leg["edge_ids"]:
                edge_len_lookup.setdefault(eid, per_e)
    spatial_order: list[str] = []
    while remaining_cids:
        best_cid = max(
            remaining_cids,
            key=lambda cid: sum(edge_len_lookup[e] for e in (corridor_edges[cid] - covered_edges)),
        )
        spatial_order.append(best_cid)
        covered_edges.update(corridor_edges[best_cid])
        remaining_cids.remove(best_cid)

    # Index pre-test history per leg so warm-start history is known only up to test_from
    pre_test_df = obs_df[(obs_df["req_ts"] < test_from) & (obs_df["avail_ts"] <= test_from)
                         & (~obs_df["detour_flag"])].copy()
    pre_test_by_leg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in pre_test_df.to_dict("records"):
        pre_test_by_leg[str(rec["leg_id"])].append(rec)
    for lid in pre_test_by_leg:
        pre_test_by_leg[lid].sort(key=lambda r: r["req_ts"])

    # Organize test snapshots chronologically
    test_df = obs_df[obs_df["req_ts"] >= test_from].copy()
    if test_df.empty:
        raise ValueError("No test-period observations available for replay")

    snap_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    snap_ts_map: dict[str, pd.Timestamp] = {}
    for rec in test_df.to_dict("records"):
        sid = str(rec["snapshot_id"])
        snap_groups[sid].append(rec)
        if sid not in snap_ts_map or rec["req_ts"] < snap_ts_map[sid]:
            snap_ts_map[sid] = rec["req_ts"]

    ordered_snaps = sorted(snap_ts_map.keys(), key=lambda sid: snap_ts_map[sid])
    snap_times = [snap_ts_map[sid] for sid in ordered_snaps]
    n_snaps = len(ordered_snaps)
    test_span_days = len({t.tz_convert(LOCAL_TZ).date() for t in snap_times})

    # Time-weights (Audit Fix #4): elapsed minutes between snapshot k and snapshot k+1
    raw_dts = [
        min(360.0, (snap_times[i + 1] - snap_times[i]).total_seconds() / 60.0)
        for i in range(n_snaps - 1)
    ]
    positive_dts = [dt for dt in raw_dts if dt > 0]
    default_dt = float(np.median(positive_dts)) if positive_dts else 30.0
    dt_minutes = raw_dts + [default_dt]
    total_eval_minutes = sum(dt_minutes)

    # Build reference lookup per snapshot
    snap_ref: list[dict[str, dict[str, Any]]] = []
    snap_corridor_obs: list[dict[str, list[dict[str, Any]]]] = []
    for sid in ordered_snaps:
        by_leg: dict[str, dict[str, Any]] = {}
        by_cor: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in snap_groups[sid]:
            by_leg[str(rec["leg_id"])] = rec
            by_cor[str(rec["corridor_id"])].append(rec)
        snap_ref.append(by_leg)
        snap_corridor_obs.append(by_cor)

    # Compare against the state first observed in an eligible reference sweep.
    # A subsequent material change ends the window for detecting this episode.
    ref_changes = []
    last_ref_state = {}
    open_changes = {}
    for by_leg in snap_ref:
        for lid, rec in by_leg.items():
            if rec["detour_flag"]:
                continue
            prev = last_ref_state.get(lid)
            if prev is not None and _difference(prev, rec):
                onset = rec["req_ts"]
                if lid in open_changes:
                    open_changes[lid]["end"] = onset
                event = {"leg_id": lid, "onset": onset, "reference": rec, "end": None}
                ref_changes.append(event)
                open_changes[lid] = event
            last_ref_state[lid] = rec

    est = selected_artifact["estimator"]
    feat_cols = selected_artifact["features"]
    if not any(not row["detour_flag"] for refs in snap_ref for row in refs.values()):
        raise ValueError("No eligible reference readings in the test period")

    def _run_one_policy(
        policy_name: str,
        budget_fraction: float,
        seed: int = 42,
    ) -> dict[str, Any]:
        quotas, daily_budgets = _daily_quotas(
            snap_times, len(corridors), budget_fraction, peak_weighted=policy_name == "peak_hour",
        )
        total_budget = sum(daily_budgets.values())
        # Pre-test observations supply history. All policies start with an empty map cache.
        policy_history: dict[str, list[dict[str, Any]]] = {
            lid: list(pre_test_by_leg[lid]) for lid in all_legs
        }
        latest_cached: dict[str, dict[str, Any]] = {}
        prev_cached: dict[str, dict[str, Any]] = {}

        rng = np.random.default_rng(seed)
        if policy_name == "random_fixed":
            order = list(corridor_ids)
            rng.shuffle(order)
        else:
            order = list(spatial_order)
        cursor = 0
        spent = 0
        last_sentinel_hour = None

        outdated_min_len = 0.0
        unknown_min_len = 0.0
        fresh60_min_len = 0.0
        supported_ref_min_len = 0.0
        eta_err_min_len = 0.0
        eta_pct_err_min_len = 0.0
        known_ref_min_len = 0.0
        peak_calls = 0
        pending = []
        sequence = count()
        delivered_by_leg = defaultdict(list)

        def deliver_until(at, inclusive=True):
            updates = defaultdict(list)
            while pending and (pending[0][0] < at or (inclusive and pending[0][0] == at)):
                available, _, obs = heapq.heappop(pending)
                lid = obs["leg_id"]
                previous = latest_cached.get(lid)
                if previous is not None and previous["req_ts"] >= obs["req_ts"]:
                    continue
                if previous is not None:
                    prev_cached[lid] = previous
                latest_cached[lid] = obs
                policy_history[lid].append(obs)
                delivered_by_leg[lid].append((available, obs))
                updates[lid].append((available, obs))
            return updates

        for k in range(n_snaps):
            t_k = snap_times[k]
            dt_k = dt_minutes[k]
            deliver_until(t_k)
            quota = quotas[k]
            latest_cached_before = None if sweep_observer is None else dict(latest_cached)

            chosen_cids: list[str] = []
            decision_scores = leg_probabilities = leg_features = sentinel = None
            if quota > 0:
                if policy_name in ("random_fixed", "optimized_fixed", "peak_hour"):
                    for _ in range(quota):
                        chosen_cids.append(order[cursor % len(order)])
                        cursor += 1
                elif policy_name in ("optimized_oldest_first", "historical_change"):
                    scores = []
                    band = _history_band(t_k)
                    for cid in corridor_ids:
                        gain = 0.0
                        for lid in corridor_legs[cid]:
                            c_obs = latest_cached.get(lid)
                            age_m = 1440.0 if c_obs is None else max(0.0, (t_k - c_obs["req_ts"]).total_seconds() / 60.0)
                            gain += leg_length_m[lid] * age_m
                        if policy_name == "historical_change":
                            gain *= history_weights.get((cid, band), 1.0)
                        scores.append((gain, cid))
                    scores.sort(key=lambda item: (-item[0], item[1]))
                    chosen_cids = [cid for _, cid in scores[:quota]]
                    decision_scores = {cid: gain for gain, cid in scores}
                elif policy_name == "optimized_ml":
                    w_ctx = causal_weather_at(weather_records, t_k)
                    hour_block = sentinel_block(t_k)
                    feat_lids = [lid for lid in all_legs if lid in latest_cached]
                    feat_rows = [
                        compute_single_leg_feature_row(
                            policy_history[lid], latest_cached[lid], prev_cached.get(lid), t_k, w_ctx,
                        )
                        for lid in feat_lids
                    ]
                    probs = _predict_pos_prob(est, pd.DataFrame(feat_rows)[feat_cols]) if feat_rows else []
                    leg_ages = {
                        lid: max(0.0, (t_k - obs["req_ts"]).total_seconds() / 60)
                        for lid, obs in latest_cached.items()
                    }
                    leg_probabilities = dict(zip(feat_lids, probs))
                    leg_features = dict(zip(feat_lids, feat_rows))
                    ranked, decision_scores, sentinel = rank_refresh_corridors(
                        corridor_legs, leg_length_m, leg_probabilities, leg_ages,
                        quota, last_sentinel_hour != hour_block,
                    )
                    chosen_cids = ranked[:quota]
                    if sentinel is not None:
                        last_sentinel_hour = hour_block
                elif policy_name == "hindsight_oracle":
                    oracle_scores = []
                    for cid in corridor_ids:
                        gain = 0.0
                        tie_err = 0.0
                        for lid in corridor_legs[cid]:
                            ref = snap_ref[k].get(lid)
                            if ref is None or ref["detour_flag"]:
                                continue
                            c_obs = latest_cached.get(lid)
                            if c_obs is None:
                                gain += leg_length_m[lid]
                            else:
                                gain += leg_length_m[lid] * _difference(c_obs, ref)
                                tie_err += leg_length_m[lid] * abs(float(c_obs["duration_sec"]) - float(ref["duration_sec"]))
                        oracle_scores.append((gain, tie_err, cid))
                    oracle_scores.sort(key=lambda item: (-item[0], -item[1], item[2]))
                    chosen_cids = [cid for _, _, cid in oracle_scores[:quota]]

            if decision_observer is not None:
                decision_observer({
                    "policy": policy_name, "budget_fraction": budget_fraction, "seed": seed,
                    "snapshot_id": ordered_snaps[k], "decision_at": t_k, "quota": quota,
                    "calls_spent_before": spent, "selected": list(chosen_cids),
                    "corridor_scores": decision_scores, "sentinel": sentinel,
                    "leg_probabilities": leg_probabilities, "leg_features": leg_features,
                    "cache": dict(latest_cached),
                    "sweep_readings": snap_corridor_obs[k],
                })

            # Spend at selection. Only eligible returned readings can enter the cache.
            spent += len(chosen_cids)
            if _peak_hour(t_k):
                peak_calls += len(chosen_cids)
            for cid in chosen_cids:
                for obs in snap_corridor_obs[k].get(cid, []):
                    if not obs["detour_flag"]:
                        heapq.heappush(pending, (max(t_k, obs["avail_ts"]), next(sequence), obs))

            deliver_until(t_k)
            start_cache = latest_cached.copy()
            interval_end = t_k + pd.Timedelta(minutes=dt_k)
            arrivals = deliver_until(interval_end, inclusive=False)
            if cache_observer is not None:
                # Score a dispatcher query one minute after dispatch. Later arrivals
                # still enter the real replay cache at their recorded timestamps.
                query_at = t_k + pd.Timedelta(minutes=1)
                if query_at >= interval_end:
                    raise ValueError("Cache observation requires at least one minute between sweeps")
                observed = start_cache.copy()
                for lid, updates in arrivals.items():
                    for available, obs in updates:
                        if available <= query_at:
                            observed[lid] = obs
                cache_observer(policy_name, budget_fraction, ordered_snaps[k], query_at, observed)
            # Hold the sampled reference constant during its scoring interval.
            # Split each leg's score when a selected reading actually arrives.
            # With a sweep_observer, each term added to the running totals is also recorded per leg;
            # the totals themselves receive exactly the same terms in the same order.
            sweep_legs = None if sweep_observer is None else {}
            for lid, ref in snap_ref[k].items():
                if ref["detour_flag"]:
                    continue
                length = leg_length_m[lid]
                supported_ref_min_len += length * dt_k
                parts = None
                if sweep_legs is not None:
                    parts = sweep_legs[lid] = {"supported": length * dt_k, "outdated": 0.0, "unknown": 0.0,
                                               "fresh60": 0.0, "eta_err": 0.0, "eta_pct_err": 0.0, "known": 0.0}
                start, cached = t_k, start_cache.get(lid)
                for end, newer in [*arrivals.get(lid, ()), (interval_end, None)]:
                    w_len = length * (end - start).total_seconds() / 60.0
                    if cached is None:
                        unknown_min_len += w_len
                        outdated_min_len += w_len
                        if parts is not None:
                            parts["unknown"] += w_len
                            parts["outdated"] += w_len
                    else:
                        fresh_until = min(end, cached["req_ts"] + pd.Timedelta(minutes=60))
                        fresh_term = length * max(0.0, (fresh_until - start).total_seconds()) / 60.0
                        outdated_term = w_len * _difference(cached, ref)
                        abs_err = abs(cached["duration_sec"] - ref["duration_sec"])
                        eta_term = abs_err * w_len
                        eta_pct_term = abs_err / max(1.0, ref["duration_sec"]) * 100.0 * w_len
                        fresh60_min_len += fresh_term
                        outdated_min_len += outdated_term
                        eta_err_min_len += eta_term
                        eta_pct_err_min_len += eta_pct_term
                        known_ref_min_len += w_len
                        if parts is not None:
                            parts["fresh60"] += fresh_term
                            parts["outdated"] += outdated_term
                            parts["eta_err"] += eta_term
                            parts["eta_pct_err"] += eta_pct_term
                            parts["known"] += w_len
                    start, cached = end, newer
            if sweep_observer is not None:
                sweep_observer({
                    "policy": policy_name, "budget_fraction": budget_fraction, "seed": seed,
                    "sweep_index": k, "snapshot_id": ordered_snaps[k], "decision_at": t_k,
                    "interval_minutes": dt_k, "calls": len(chosen_cids), "peak_hour": _peak_hour(t_k),
                    "selected": list(chosen_cids), "sentinel": sentinel,
                    "pre_decision_cache": dict(latest_cached_before),
                    "legs": sweep_legs,
                })

        delays = []
        for event in ref_changes:
            onset, end = event["onset"], event["end"]
            for received, obs in delivered_by_leg[event["leg_id"]]:
                if end is not None and received >= end:
                    break
                if obs["req_ts"] >= onset and not _difference(event["reference"], obs):
                    delays.append((received - onset).total_seconds() / 60.0)
                    break
        detected_60 = sum(delay <= 60.0 for delay in delays)

        proj_30d_calls = spent * (30.0 / test_span_days)
        mapbox_usd = max(0.0, (proj_30d_calls - 100000.0) / 1000.0 * 2.0)
        google_pro_usd = max(0.0, (proj_30d_calls - 5000.0) / 1000.0 * 10.0)

        return {
            "budget_fraction": round(budget_fraction, 2),
            "policy": policy_name,
            "allowed_calls": total_budget,
            "actual_api_calls": spent,
            "mean_calls_per_beirut_day": round(spent / test_span_days, 2),
            "peak_hour_calls": peak_calls,
            "projected_30d_calls": round(proj_30d_calls, 1),
            "projected_30d_mapbox_usd": round(mapbox_usd, 2),
            "projected_30d_google_pro_usd": round(google_pro_usd, 2),
            "time_weighted_outdated_rate": round(outdated_min_len / max(1e-9, supported_ref_min_len), 4),
            "time_weighted_unknown_rate": round(unknown_min_len / max(1e-9, supported_ref_min_len), 4),
            "fresh_60min_fraction": round(fresh60_min_len / max(1e-9, supported_ref_min_len), 4),
            "eta_mae_sec": round(eta_err_min_len / max(1e-9, known_ref_min_len), 2) if known_ref_min_len > 0 else None,
            "eta_mape_pct": round(eta_pct_err_min_len / max(1e-9, known_ref_min_len), 2) if known_ref_min_len > 0 else None,
            "mean_detection_delay_min": round(float(np.mean(delays)), 1) if delays else None,
            "detected_changes": len(delays),
            "reference_changes": len(ref_changes),
            "change_detected_within_60m_pct": round(detected_60 / max(1, len(ref_changes)), 4) if ref_changes else None,
        }

    rows: list[dict[str, Any]] = []
    for frac in budget_fractions:
        if "random_fixed" not in policies:
            rows.extend(_run_one_policy(pol, frac) for pol in policies)
            continue
        # Average random_fixed across multiple seeds
        rand_runs = [_run_one_policy("random_fixed", frac, seed=s) for s in random_seeds]
        avg_rand = dict(rand_runs[0])
        for key in (
            "actual_api_calls",
            "mean_calls_per_beirut_day",
            "peak_hour_calls",
            "projected_30d_calls",
            "projected_30d_mapbox_usd",
            "projected_30d_google_pro_usd",
            "time_weighted_outdated_rate",
            "time_weighted_unknown_rate",
            "fresh_60min_fraction",
            "eta_mae_sec",
            "eta_mape_pct",
            "mean_detection_delay_min",
            "detected_changes",
            "change_detected_within_60m_pct",
        ):
            vals = [r[key] for r in rand_runs if r[key] is not None]
            avg_rand[key] = round(float(np.mean(vals)), 4) if vals else None
        rows.append(avg_rand)

        for pol in policies:
            if pol == "random_fixed":
                continue
            rows.append(_run_one_policy(pol, frac))

    meta = {
        "test_snapshots": n_snaps,
        "test_span_days": round(test_span_days, 2),
        "total_eval_minutes": round(total_eval_minutes, 1),
        "corridor_count": len(corridors),
        "leg_count": len(all_legs),
        "total_directed_km": round(total_target_len_m / 1000.0, 2),
        "reference_change_events": len(ref_changes),
        "reference_support_fraction": round(
            sum(leg_length_m[lid] * dt for refs, dt in zip(snap_ref, dt_minutes)
                for lid, ref in refs.items() if not ref["detour_flag"])
            / (total_target_len_m * total_eval_minutes), 4,
        ),
        "daily_full_poll_calls": _daily_quotas(snap_times, len(corridors), 1.0, False)[1],
        "peak_hours_local": ["07:00–10:00", "16:00–19:30"],
        "reference_scoring": "Hold sampled eligible leg estimates until the next sweep, capped at 360 minutes",

    }
    return rows, meta


def _budgets_meeting_limits(policy_rows, max_outdated_rate: float, max_eta_mae_sec: float):
    """Report the cheapest observed passing result per policy and for the whole comparison."""
    by_policy = dict.fromkeys(row["policy"] for row in policy_rows)

    def ranking(row):
        return row["actual_api_calls"], row["time_weighted_outdated_rate"], row["eta_mae_sec"], row["budget_fraction"]

    for row in policy_rows:
        mae = row["eta_mae_sec"]
        if mae is None or not math.isfinite(mae):
            continue
        if row["time_weighted_outdated_rate"] <= max_outdated_rate and mae <= max_eta_mae_sec:
            policy = row["policy"]
            if by_policy[policy] is None or ranking(row) < ranking(by_policy[policy]):
                by_policy[policy] = row
    passing = [row for pol, row in by_policy.items() if row is not None and pol != "hindsight_oracle"]
    return {
        "max_outdated_rate": max_outdated_rate,
        "max_eta_mae_sec": max_eta_mae_sec,
        "lowest_tested_by_policy": by_policy,
        "lowest_tested_overall": min(passing, key=ranking) if passing else None,
    }


def _render_study_plots(
    policy_df: pd.DataFrame,
    selected_artifact: dict[str, Any],
    output_dir: Path,
    learning_df: pd.DataFrame | None = None,
    budget_results: dict[str, Any] | None = None,
) -> None:
    # 1. Budget Tradeoff (Outdated Rate, ETA MAE, Freshness 60m)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    styles = {
        "random_fixed": ("o--", "#64748b", "Random Corridors + Fixed"),
        "optimized_fixed": ("s-", "#2563eb", "Optimized Corridors + Fixed"),
        "peak_hour": ("v-", "#7c3aed", "Peak-Hour Polling"),
        "optimized_oldest_first": ("^-", "#059669", "Optimized + Oldest-First"),
        "historical_change": ("P-", "#b45309", "Historical Change"),
        "optimized_ml": ("D-", "#dc2626", "Optimized + ML Refresh"),
        "hindsight_oracle": ("*:", "#0f172a", "Hindsight Oracle (Ceiling)"),
    }
    for pol, (fmt, color, label) in styles.items():
        sub = policy_df[policy_df["policy"] == pol].sort_values("budget_fraction")
        x = sub["mean_calls_per_beirut_day"]
        axes[0].plot(x, sub["time_weighted_outdated_rate"] * 100.0, fmt, color=color, label=label, linewidth=2)
        axes[1].plot(x, sub["eta_mae_sec"], fmt, color=color, label=label, linewidth=2)
        axes[2].plot(x, sub["fresh_60min_fraction"] * 100.0, fmt, color=color, label=label, linewidth=2)

    axes[0].set(xlabel="Simulated requests per observed Beirut day", ylabel="Time-Weighted Outdated / Unknown (%)", title="Outdated Rate (Lower is Better)")
    axes[1].set(xlabel="Simulated requests per observed Beirut day", ylabel="Known Corridor ETA MAE (sec)", title="Live ETA Error (Lower is Better)")
    axes[2].set(xlabel="Simulated requests per observed Beirut day", ylabel="Observed Within 60 Min (%)", title="60-Minute Freshness (Higher is Better)")
    if budget_results is not None:
        axes[0].axhline(100 * budget_results["max_outdated_rate"], color="#475569", linestyle=":", label="Quality limit")
        axes[1].axhline(budget_results["max_eta_mae_sec"], color="#475569", linestyle=":", label="Quality limit")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"Greater Beirut Directed Corridors — Policy Budget Tradeoff ({selected_artifact['candidate_id']})", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_dir / "budget_tradeoff.png", dpi=160)
    plt.close(fig)

    # 2. Calibration Curve
    bins = [b for b in selected_artifact["val_metrics"]["calibration_bins"] if b["count"] > 0 and b["mean_pred"] is not None]
    if bins:
        fig, ax = plt.subplots(figsize=(6, 5.5))
        ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Perfect Calibration")
        ax.plot([b["mean_pred"] for b in bins], [b["observed_rate"] for b in bins], "o-", color="#2563eb", linewidth=2, label=selected_artifact["candidate_id"])
        ax.set(xlabel="Predicted Refresh Probability", ylabel="Observed Change Frequency", title="Validation Reliability Diagram", xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "model_calibration.png", dpi=150)
        plt.close(fig)

    # 3. Learning Curve (if computed)
    if learning_df is not None and not learning_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        axes[0].plot(learning_df["train_days"], learning_df["selected_test_brier"], "o-", color="#dc2626", label="Selected ML Model")
        axes[0].plot(learning_df["train_days"], learning_df["baseline_test_brier"], "s--", color="#64748b", label="Constant Prior")
        axes[0].set(xlabel="Training Days Collected", ylabel="Held-Out Test Brier Score", title="Model Probability Calibration vs. Training Days")
        axes[0].grid(alpha=0.25)
        axes[0].legend()

        axes[1].plot(learning_df["train_days"], learning_df["ml_outdated_at_35pct"] * 100.0, "o-", color="#dc2626", label="Optimized + ML (35% budget)")
        axes[1].plot(learning_df["train_days"], learning_df["oldest_outdated_at_35pct"] * 100.0, "^--", color="#059669", label="Oldest-First (35% budget)")
        axes[1].set(xlabel="Training Days Collected", ylabel="Time-Weighted Outdated Rate (%)", title="Scheduling Quality vs. Training Days (35% Budget)")
        axes[1].grid(alpha=0.25)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(output_dir / "learning_curve.png", dpi=150)
        plt.close(fig)


def run_corridor_study(
    config_path: Path = DEFAULT_CORRIDORS_CONFIG,
    data_dir: Path | None = None,
    git_ref: str | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    train_before: str | None = None,
    test_from: str | None = None,
    min_train_days: int = 2,
    min_val_days: int = 1,
    min_train_targets: int = 100,
    min_val_targets: int = 30,
    budget_fractions: tuple[float, ...] = (0.10, 0.20, 0.35, 0.50, 0.75, 1.00),
    compute_learning_curve: bool = False,
    plot: bool = True,
    route_audit: Path | None = None,
    max_outdated_rate: float | None = None,
    max_eta_mae_sec: float | None = None,
) -> dict[str, Any]:
    """Run the full Greater Beirut corridor ML training, selection, replay & report generation."""
    if (max_outdated_rate is None) != (max_eta_mae_sec is None):
        raise ValueError("Provide both quality limits or omit both")
    if max_outdated_rate is not None and not (
        0 <= max_outdated_rate <= 1 and math.isfinite(max_eta_mae_sec) and max_eta_mae_sec >= 0
    ):
        raise ValueError("Outdated-rate limit must be between 0 and 1 and ETA MAE limit must be finite and nonnegative")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config, obs_df, weather_df = load_corridor_dataset(config_path, data_dir, git_ref, route_audit=route_audit)
    weather_records = build_weather_lookup(weather_df)

    t_b, t_f, split_meta = resolve_chronological_splits(
        obs_df.loc[~obs_df["detour_flag"]], train_before, test_from,
    )
    obs_df, baselines = apply_training_free_flow_baseline(obs_df, t_b)
    examples_df, prep_meta = build_supervised_examples(obs_df, weather_records)

    chosen_artifact, model_records, train_summary = train_and_select_models(
        examples_df,
        t_b,
        t_f,
        min_train_targets=min_train_targets,
        min_train_days=min_train_days,
        min_val_targets=min_val_targets,
        min_val_days=min_val_days,
    )

    history_weights, history_meta = fit_historical_change_weights(obs_df, t_b)
    policy_rows, replay_meta = replay_corridor_policies(
        config, obs_df, weather_records, chosen_artifact, t_f, budget_fractions=budget_fractions,
        historical_change_weights=history_weights,
    )
    budget_results = (
        _budgets_meeting_limits(policy_rows, max_outdated_rate, max_eta_mae_sec)
        if max_outdated_rate is not None else None
    )

    # Optional prefix learning curve on fixed final validation+test cutoffs
    learning_rows: list[dict[str, Any]] = []
    if compute_learning_curve:
        unique_dates = sorted(obs_df["local_date"].unique())
        train_dates = [d for d in unique_dates if pd.Timestamp(d, tz=LOCAL_TZ).tz_convert("UTC") < t_b]
        if len(train_dates) >= 2:
            for k_days in range(1, len(train_dates) + 1):
                prefix_start = pd.Timestamp(train_dates[-k_days], tz=LOCAL_TZ).tz_convert("UTC")
                sub_obs = obs_df[obs_df["req_ts"] >= prefix_start].copy()
                sub_obs, _ = apply_training_free_flow_baseline(sub_obs, t_b)
                sub_ex, _ = build_supervised_examples(sub_obs, weather_records)
                sub_art, _, sub_sum = train_and_select_models(
                    sub_ex,
                    t_b,
                    t_f,
                    min_train_targets=min_train_targets,
                    min_train_days=min_train_days,
                    min_val_targets=min_val_targets,
                    min_val_days=min_val_days,
                )
                sub_history, _ = fit_historical_change_weights(sub_obs, t_b)
                sub_pol, _ = replay_corridor_policies(
                    config, sub_obs, weather_records, sub_art, t_f, budget_fractions=(0.35,),
                    historical_change_weights=sub_history,
                )
                ml_row = next(r for r in sub_pol if r["policy"] == "optimized_ml")
                old_row = next(r for r in sub_pol if r["policy"] == "optimized_oldest_first")
                learning_rows.append(
                    {
                        "train_days": k_days,
                        "selected_candidate": sub_sum["selected_candidate"],
                        "selected_test_brier": sub_sum["selected_test_metrics"]["brier_score"],
                        "baseline_test_brier": sub_sum["baseline_test_metrics"]["brier_score"],
                        "ml_outdated_at_35pct": ml_row["time_weighted_outdated_rate"],
                        "oldest_outdated_at_35pct": old_row["time_weighted_outdated_rate"],
                    }
                )

    model_df = pd.DataFrame(model_records)
    policy_df = pd.DataFrame(policy_rows)
    learning_df = pd.DataFrame(learning_rows) if learning_rows else None

    model_df.to_csv(output_dir / "model_comparison.csv", index=False)
    policy_df.to_csv(output_dir / "policy_comparison.csv", index=False)
    pd.DataFrame(chosen_artifact["val_metrics"]["calibration_bins"]).to_csv(
        output_dir / "calibration_bins.csv", index=False
    )
    if learning_df is not None:
        learning_df.to_csv(output_dir / "learning_curve.csv", index=False)

    chosen_artifact.update({key: config[key] for key in ("corridors_version", "graph_version")})
    dump(chosen_artifact, output_dir / "selected_model.joblib")

    if plot:
        _render_study_plots(policy_df, chosen_artifact, output_dir, learning_df, budget_results)

    report = {
        "data_ref": git_ref,
        "corridors_version": config["corridors_version"],
        "graph_version": config["graph_version"],
        "split": {"train_before": t_b.isoformat(), "test_from": t_f.isoformat(), **split_meta},
        "preparation": {**prep_meta, "route_geometry_audited": route_audit is not None},
        "training": train_summary,
        "replay": replay_meta,
        "historical_change_policy": history_meta,
        "quality_limits": budget_results,
        "baselines_sample_count": len(baselines),
        "models": model_records,
        "policies": policy_rows,
        "learning_curve": learning_rows,
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Write concise human-readable STUDY_SUMMARY.md
    lines = [
        "# Greater Beirut Directed-Corridor Traffic Study",
        "",
        f"- **Corridors Version:** `{config['corridors_version']}` ({replay_meta['corridor_count']} directed routes, {replay_meta['leg_count']} legs, {replay_meta['total_directed_km']} km)",
        f"- **Selected Model:** `{train_summary['selected_candidate']}` (sufficient data: `{train_summary['data_sufficient_for_ml']}`)",
        f"- **Held-Out Test Brier:** `{train_summary['selected_test_metrics']['brier_score']}` vs. Constant Prior `{train_summary['baseline_test_metrics']['brier_score']}`",
        "",
        "## Policy Budget Tradeoff (Time-Weighted on Held-Out Test)",
        "",
        "| Budget | Policy | API Calls | Outdated Rate | ETA MAE (s) | 60m Freshness |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in policy_rows:
        mae = f"{r['eta_mae_sec']:.1f}" if r["eta_mae_sec"] is not None else "n/a"
        lines.append(
            f"| {r['budget_fraction']:.0%} | {r['policy']} | {r['actual_api_calls']} | "
            f"{r['time_weighted_outdated_rate']:.1%} | {mae} | {r['fresh_60min_fraction']:.1%} |"
        )
    if budget_results is not None:
        lines.extend([
            "", "## Lowest tested budgets meeting both quality limits", "",
            f"Outdated or unknown ≤ {max_outdated_rate:.1%} and ETA MAE ≤ {max_eta_mae_sec:g} seconds.",
            "", "| Policy | Requests per observed day | Budget fraction |", "| --- | ---: | ---: |",
        ])
        for policy, row in budget_results["lowest_tested_by_policy"].items():
            if row is None:
                lines.append(f"| {policy} | No tested budget passed | — |")
            else:
                lines.append(f"| {policy} | {row['mean_calls_per_beirut_day']:g} | {row['budget_fraction']:.0%} |")
    (output_dir / "STUDY_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir", type=Path, help="Local directory containing observations.csv and weather.csv")
    src.add_argument("--git-ref", help="Git ref (e.g., origin/data-collection) to read data/beirut_corridors_live/*")
    parser.add_argument("--config", type=Path, default=DEFAULT_CORRIDORS_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--route-audit", type=Path, help="Leg geometry audit CSV from the same data and config")
    parser.add_argument("--train-before", help="Explicit UTC/ISO train cutoff")
    parser.add_argument("--test-from", help="Explicit UTC/ISO test cutoff")
    parser.add_argument("--min-train-days", type=int, default=2)
    parser.add_argument("--min-val-days", type=int, default=1)
    parser.add_argument("--min-train-targets", type=int, default=100)
    parser.add_argument("--min-val-targets", type=int, default=30)
    parser.add_argument("--budget-fractions", type=float, nargs="+", default=[0.10, 0.20, 0.35, 0.50, 0.75, 1.00])
    parser.add_argument("--max-outdated-rate", type=float, help="Optional quality limit as a fraction (0–1)")
    parser.add_argument("--max-eta-mae-sec", type=float, help="Optional ETA mean absolute error limit in seconds")
    parser.add_argument("--learning-curve", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    try:
        report = run_corridor_study(
            config_path=args.config,
            data_dir=args.data_dir,
            git_ref=args.git_ref,
            output_dir=args.output,
            train_before=args.train_before,
            test_from=args.test_from,
            min_train_days=args.min_train_days,
            min_val_days=args.min_val_days,
            min_train_targets=args.min_train_targets,
            min_val_targets=args.min_val_targets,
            budget_fractions=tuple(args.budget_fractions),
            compute_learning_curve=args.learning_curve,
            plot=not args.no_plot,
            route_audit=args.route_audit,
            max_outdated_rate=args.max_outdated_rate,
            max_eta_mae_sec=args.max_eta_mae_sec,
        )
    except (OSError, ValueError, RuntimeError) as err:
        parser.exit(1, f"Corridor study error: {err}\n")

    print(f"Selected candidate: {report['training']['selected_candidate']}")
    print(
        f"Test Brier: {report['training']['selected_test_metrics']['brier_score']} "
        f"(Constant Prior: {report['training']['baseline_test_metrics']['brier_score']})"
    )
    print(f"Study artifacts saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
