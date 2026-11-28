"""Quantitative external validation comparing simultaneous Mapbox driving-traffic vs. Google Maps (Apify) probes.

Supports both leg-level `observations.csv` comparison and corridor-level parsing of raw
`boncross~google-maps-directions` JSON outputs (where `alternatives[0]` carries route totals).

Example:
    python -m traffic_sensing.external_validation \
        --mapbox-dir outputs/external_validation/mapbox \
        --google-dir outputs/external_validation/apify \
        --output outputs/external_validation
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/traffic-sensing-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_CORRIDORS_CONFIG = Path(__file__).resolve().parent.parent / "config" / "beirut_corridors.json"


def _load_latest_succeeded(data_dir: Path) -> tuple[str, pd.Timestamp, pd.DataFrame]:
    obs_path = Path(data_dir) / "observations.csv"
    if not obs_path.exists():
        raise FileNotFoundError(f"Missing observations.csv in {data_dir}")
    df = pd.read_csv(obs_path)
    df = df[df["status"] == "SUCCEEDED"].copy()
    if df.empty:
        raise ValueError(f"Zero SUCCEEDED rows in {obs_path}")
    df["req_ts"] = pd.to_datetime(df["request_started_at"], utc=True, format="mixed")
    latest_sid = df.sort_values("req_ts")["snapshot_id"].iloc[-1]
    latest = df[df["snapshot_id"] == latest_sid].copy()
    latest["duration_sec"] = pd.to_numeric(latest["duration_sec"], errors="coerce")
    latest["distance_m"] = pd.to_numeric(latest["distance_m"], errors="coerce")
    latest["live_speed_kph"] = pd.to_numeric(latest["live_speed_kph"], errors="coerce")
    latest["expected_distance_m"] = pd.to_numeric(latest["expected_distance_m"], errors="coerce")
    latest = latest.dropna(subset=["duration_sec", "distance_m"])
    latest = latest[latest["duration_sec"] > 0].copy()
    comp_spd = latest["distance_m"] / np.maximum(1.0, latest["duration_sec"]) * 3.6
    latest["speed_kph"] = np.where(latest["live_speed_kph"].notna(), latest["live_speed_kph"], comp_spd)
    return str(latest_sid), latest["req_ts"].mean(), latest


def _load_google_corridors_from_raw(google_dir: Path, config_path: Path) -> tuple[str, pd.Timestamp, pd.DataFrame, float | None]:
    raw_dir = Path(google_dir) / "raw"
    raw_files = sorted(raw_dir.glob("*apify_directions.json"))
    if not raw_files:
        raise FileNotFoundError(f"No Apify raw JSON files found in {raw_dir}")
    raw_file = raw_files[-1]
    meta_files = sorted(raw_dir.glob("*apify_directions.metadata.json"))
    usage_usd: float | None = None
    if meta_files:
        meta = json.loads(meta_files[-1].read_text(encoding="utf-8"))
        if meta.get("reported_usage_usd") is not None:
            usage_usd = float(meta["reported_usage_usd"])

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    coord_to_cid: dict[tuple[str, str], str] = {}
    for c in config["corridors"]:
        cps = c["checkpoints"]
        orig = f"{cps[0]['lat']},{cps[0]['lon']}"
        dest = f"{cps[-1]['lat']},{cps[-1]['lon']}"
        coord_to_cid[(orig, dest)] = str(c["corridor_id"])

    items = json.loads(raw_file.read_text(encoding="utf-8"))
    rows = []
    timestamps = []
    for item in items:
        if item.get("error"):
            continue
        orig = str(item.get("origin", "")).strip()
        dest = str(item.get("destination", "")).strip()
        cid = coord_to_cid.get((orig, dest))
        if cid is None:
            continue
        alt = (item.get("alternatives") or [item.get("best") or {}])[0]
        dur = alt.get("durationSeconds")
        dist = alt.get("distanceMeters")
        if dur is None or dist is None or float(dur) <= 0:
            continue
        ts = pd.to_datetime(item.get("scrapedAt"), utc=True, format="mixed") if item.get("scrapedAt") else None
        if ts is not None and pd.notna(ts):
            timestamps.append(ts)
        dur_f = float(dur)
        dist_f = float(dist)
        rows.append(
            {
                "corridor_id": cid,
                "duration_sec_google": dur_f,
                "distance_m_google": dist_f,
                "speed_kph_google": dist_f / dur_f * 3.6,
                "via_google": str(alt.get("via", "")),
                "maps_url": str(item.get("mapsUrl", "")),
            }
        )
    if not rows:
        raise ValueError(f"Zero valid driving routes parsed from {raw_file}")
    mean_ts = pd.Series(timestamps).mean() if timestamps else pd.Timestamp.utcnow().tz_localize("UTC")
    sid = raw_file.stem.split("_")[0]
    return sid, mean_ts, pd.DataFrame(rows), usage_usd


def _corr_pair(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    if len(x) < 2 or x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0, 0.0
    pearson = float(x.corr(y, method="pearson"))
    spearman = float(x.rank().corr(y.rank(), method="pearson"))
    return round(pearson, 4), round(spearman, 4)


def _compute_metrics(df: pd.DataFrame, dur_a: str, dur_b: str, spd_a: str, spd_b: str) -> dict[str, Any]:
    if df.empty:
        return {"n": 0}
    a_d = df[dur_a].astype(float)
    b_d = df[dur_b].astype(float)
    a_s = df[spd_a].astype(float)
    b_s = df[spd_b].astype(float)

    pr_d, sp_d = _corr_pair(a_d, b_d)
    pr_s, _ = _corr_pair(a_s, b_s)
    dur_mae = float(np.mean(np.abs(b_d - a_d)))
    dur_bias = float(np.mean(b_d - a_d))
    dur_mape = float(np.mean(np.abs(b_d - a_d) / np.maximum(1.0, a_d)) * 100.0)
    spd_mae = float(np.mean(np.abs(b_s - a_s)))
    spd_bias = float(np.mean(b_s - a_s))
    return {
        "n": int(len(df)),
        "pearson_r_dur": pr_d,
        "spearman_rho_dur": sp_d,
        "dur_mae_sec": round(dur_mae, 2),
        "dur_bias_sec": round(dur_bias, 2),
        "dur_mape_pct": round(dur_mape, 2),
        "speed_mae_kph": round(spd_mae, 2),
        "mean_speed_bias_kph": round(spd_bias, 2),
        "pearson_r_speed": pr_s,
    }


def _plot_validation(corr_df: pd.DataFrame, corr_metrics: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))

    ax0 = axes[0]
    mb_min = corr_df["duration_mapbox_sec"] / 60.0
    gg_min = corr_df["duration_google_sec"] / 60.0
    ax0.scatter(mb_min, gg_min, s=80, color="#0284c7", edgecolor="#0f172a", zorder=4)
    lim_max = max(float(mb_min.max()), float(gg_min.max())) * 1.12
    lim_min = max(0.0, min(float(mb_min.min()), float(gg_min.min())) * 0.82)
    ax0.plot([lim_min, lim_max], [lim_min, lim_max], "--", color="#64748b", linewidth=1.5, label="Unity (y = x)")
    for row in corr_df.itertuples(index=False):
        label = str(row.corridor_id).replace("_north_coastal", "_N").replace("_south_airport", "_S").replace("_inbound", "_in").replace("_outbound", "_out").replace("_westbound", "_W").replace("_eastbound", "_E").replace("_southbound", "_S")
        ax0.annotate(
            label,
            (row.duration_mapbox_sec / 60.0, row.duration_google_sec / 60.0),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8.0,
        )
    ax0.set_xlim(lim_min, lim_max)
    ax0.set_ylim(lim_min, lim_max)
    ax0.set_xlabel("Mapbox driving-traffic Corridor ETA (min)")
    ax0.set_ylabel("Google Maps Live Driving ETA (min)")
    ax0.set_title(
        f"Simultaneous Mapbox vs. Google Maps ETA (N={corr_metrics['n']})\n"
        f"Pearson r={corr_metrics['pearson_r_dur']:.3f}, Spearman rho={corr_metrics['spearman_rho_dur']:.3f}, "
        f"MAPE={corr_metrics['dur_mape_pct']:.1f}%"
    )
    ax0.grid(alpha=0.25)
    ax0.legend()

    ax1 = axes[1]
    ordered = corr_df.sort_values("duration_google_sec", ascending=True).reset_index(drop=True)
    y = np.arange(len(ordered))
    h = 0.36
    ax1.barh(y - h / 2, ordered["duration_mapbox_sec"] / 60.0, height=h, color="#0284c7", label="Mapbox driving-traffic")
    ax1.barh(y + h / 2, ordered["duration_google_sec"] / 60.0, height=h, color="#ea580c", label="Google Maps (Apify)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(ordered["corridor_id"], fontsize=8.5)
    ax1.set_xlabel("Live Corridor Travel Time (min)")
    ax1.set_title("Paired Travel Times Across 10 Beirut Arteries")
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_external_validation(
    mapbox_dir: Path,
    google_dir: Path,
    output_dir: Path,
    config_path: Path = DEFAULT_CORRIDORS_CONFIG,
) -> dict[str, Any]:
    mb_sid, mb_ts, mb_df = _load_latest_succeeded(mapbox_dir)
    google_obs_path = Path(google_dir) / "observations.csv"
    usage_usd: float | None = None

    all_leg_metrics: dict[str, Any] = {"n": 0}
    matched_leg_metrics: dict[str, Any] = {"n": 0}
    joined_legs: pd.DataFrame | None = None

    if google_obs_path.exists():
        gg_sid, gg_ts, gg_df = _load_latest_succeeded(google_dir)
        joined_legs = mb_df.merge(
            gg_df,
            on=["corridor_id", "leg_id"],
            suffixes=("_mapbox", "_google"),
            how="inner",
        )
        if joined_legs.empty:
            raise ValueError("No overlapping (corridor_id, leg_id) rows between Mapbox and Google datasets")
        joined_legs["dist_rel_diff"] = np.abs(
            joined_legs["distance_m_google"] - joined_legs["distance_m_mapbox"]
        ) / np.maximum(1.0, joined_legs["distance_m_mapbox"])
        joined_legs["route_matched"] = joined_legs["dist_rel_diff"] <= 0.15
        joined_legs["dur_diff_sec"] = joined_legs["duration_sec_google"] - joined_legs["duration_sec_mapbox"]
        joined_legs["speed_diff_kph"] = joined_legs["speed_kph_google"] - joined_legs["speed_kph_mapbox"]

        all_leg_metrics = _compute_metrics(
            joined_legs, "duration_sec_mapbox", "duration_sec_google", "speed_kph_mapbox", "speed_kph_google"
        )
        matched_legs = joined_legs[joined_legs["route_matched"]].copy()
        matched_leg_metrics = _compute_metrics(
            matched_legs, "duration_sec_mapbox", "duration_sec_google", "speed_kph_mapbox", "speed_kph_google"
        )

        corr_rows = []
        for cid, grp in joined_legs.groupby("corridor_id"):
            dur_mb = float(grp["duration_sec_mapbox"].sum())
            dur_gg = float(grp["duration_sec_google"].sum())
            dist_mb = float(grp["distance_m_mapbox"].sum())
            dist_gg = float(grp["distance_m_google"].sum())
            spd_mb = dist_mb / max(1.0, dur_mb) * 3.6
            spd_gg = dist_gg / max(1.0, dur_gg) * 3.6
            dist_rel = abs(dist_gg - dist_mb) / max(1.0, dist_mb)
            corr_rows.append(
                {
                    "corridor_id": cid,
                    "legs": int(len(grp)),
                    "route_matched": bool(dist_rel <= 0.15),
                    "distance_mapbox_km": round(dist_mb / 1000.0, 2),
                    "distance_google_km": round(dist_gg / 1000.0, 2),
                    "dist_diff_pct": round((dist_gg - dist_mb) / max(1.0, dist_mb) * 100.0, 1),
                    "duration_mapbox_sec": round(dur_mb, 1),
                    "duration_google_sec": round(dur_gg, 1),
                    "dur_diff_sec": round(dur_gg - dur_mb, 1),
                    "dur_pct_diff": round((dur_gg - dur_mb) / max(1.0, dur_mb) * 100.0, 1),
                    "speed_mapbox_kph": round(spd_mb, 1),
                    "speed_google_kph": round(spd_gg, 1),
                    "speed_diff_kph": round(spd_gg - spd_mb, 1),
                    "via_google": "",
                }
            )
    else:
        gg_sid, gg_ts, gg_corr_df, usage_usd = _load_google_corridors_from_raw(google_dir, config_path)
        mb_corr = (
            mb_df.groupby("corridor_id", as_index=False)
            .agg(
                legs=("leg_id", "count"),
                duration_mapbox_sec=("duration_sec", "sum"),
                distance_m_mapbox=("distance_m", "sum"),
                detours_mapbox=("detour_flag", lambda s: int(s.astype(str).str.lower().eq("true").sum())),
            )
        )
        merged = mb_corr.merge(gg_corr_df, on="corridor_id", how="inner")
        if merged.empty:
            raise ValueError("No overlapping corridors between Mapbox CSV and raw Apify JSON")
        corr_rows = []
        for row in merged.itertuples(index=False):
            dur_mb = float(row.duration_mapbox_sec)
            dur_gg = float(row.duration_sec_google)
            dist_mb = float(row.distance_m_mapbox)
            dist_gg = float(row.distance_m_google)
            spd_mb = dist_mb / max(1.0, dur_mb) * 3.6
            spd_gg = dist_gg / max(1.0, dur_gg) * 3.6
            dist_rel = abs(dist_gg - dist_mb) / max(1.0, dist_mb)
            corr_rows.append(
                {
                    "corridor_id": row.corridor_id,
                    "legs": int(row.legs),
                    "route_matched": bool(dist_rel <= 0.15),
                    "distance_mapbox_km": round(dist_mb / 1000.0, 2),
                    "distance_google_km": round(dist_gg / 1000.0, 2),
                    "dist_diff_pct": round((dist_gg - dist_mb) / max(1.0, dist_mb) * 100.0, 1),
                    "duration_mapbox_sec": round(dur_mb, 1),
                    "duration_google_sec": round(dur_gg, 1),
                    "dur_diff_sec": round(dur_gg - dur_mb, 1),
                    "dur_pct_diff": round((dur_gg - dur_mb) / max(1.0, dur_mb) * 100.0, 1),
                    "speed_mapbox_kph": round(spd_mb, 1),
                    "speed_google_kph": round(spd_gg, 1),
                    "speed_diff_kph": round(spd_gg - spd_mb, 1),
                    "via_google": row.via_google,
                }
            )

    time_gap_sec = abs((gg_ts - mb_ts).total_seconds())
    corr_df = pd.DataFrame(corr_rows).sort_values("corridor_id").reset_index(drop=True)
    corr_metrics_all = _compute_metrics(
        corr_df, "duration_mapbox_sec", "duration_google_sec", "speed_mapbox_kph", "speed_google_kph"
    )
    corr_matched = corr_df[corr_df["route_matched"]].copy()
    corr_metrics_matched = _compute_metrics(
        corr_matched, "duration_mapbox_sec", "duration_google_sec", "speed_mapbox_kph", "speed_google_kph"
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corr_df.to_csv(out_dir / "corridor_comparison.csv", index=False)
    if joined_legs is not None:
        joined_legs[
            [
                "corridor_id",
                "leg_id",
                "distance_m_mapbox",
                "distance_m_google",
                "route_matched",
                "duration_sec_mapbox",
                "duration_sec_google",
                "dur_diff_sec",
                "speed_kph_mapbox",
                "speed_kph_google",
                "speed_diff_kph",
            ]
        ].to_csv(out_dir / "leg_comparison.csv", index=False)
    _plot_validation(corr_df, corr_metrics_all, out_dir / "mapbox_vs_google_validation.png")

    report = {
        "mapbox_snapshot_id": mb_sid,
        "google_snapshot_id": gg_sid,
        "mapbox_utc": mb_ts.isoformat(),
        "google_utc": gg_ts.isoformat(),
        "time_gap_sec": round(time_gap_sec, 1),
        "apify_usage_usd": usage_usd,
        "corridor_level_all": corr_metrics_all,
        "corridor_level_route_matched": corr_metrics_matched,
        "leg_level_all": all_leg_metrics,
        "leg_level_route_matched": matched_leg_metrics,
    }
    (out_dir / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# External Validation: Simultaneous Mapbox vs. Google Maps (Apify Driving)",
        "",
        f"- **Mapbox Snapshot:** `{mb_sid}` (`{mb_ts.strftime('%Y-%m-%d %H:%M:%S UTC')}`)",
        f"- **Google Maps Snapshot:** `{gg_sid}` (`{gg_ts.strftime('%Y-%m-%d %H:%M:%S UTC')}`)",
        f"- **Simultaneity Gap:** `{round(time_gap_sec, 1)} s`",
        f"- **Apify Cost:** `${usage_usd:.4f} USD`" if usage_usd is not None else "- **Apify Cost:** `n/a`",
        "",
        "## 1. Aggregate Agreement Summary",
        "",
        "| Granularity | Count | Pearson r (Dur) | Spearman rho | Dur MAE (s) | Dur Bias (G-M) | Dur MAPE | Speed MAE (km/h) | Speed Bias (G-M) | Pearson r (Speed) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, m in (
        ("Corridor Total (All 10)", corr_metrics_all),
        ("Corridor Total (Dist <=15%)", corr_metrics_matched),
        ("Leg Level (All)", all_leg_metrics),
        ("Leg Level (Dist <=15%)", matched_leg_metrics),
    ):
        if m.get("n", 0) > 0:
            lines.append(
                f"| {label} | {m['n']} | {m['pearson_r_dur']:.4f} | {m['spearman_rho_dur']:.4f} | "
                f"{m['dur_mae_sec']:.1f} | {m['dur_bias_sec']:+.1f}s | {m['dur_mape_pct']:.2f}% | "
                f"{m['speed_mae_kph']:.2f} | {m['mean_speed_bias_kph']:+.2f} km/h | {m['pearson_r_speed']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 2. Per-Corridor Comparison (Simultaneous Live Beirut Arteries)",
            "",
            "| Corridor ID | Mapbox Dist | Google Dist | Mapbox ETA | Google ETA | ETA Diff | Mapbox Speed | Google Speed | Google Via |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for r in corr_rows:
        lines.append(
            f"| {r['corridor_id']} | {r['distance_mapbox_km']:.2f} km | {r['distance_google_km']:.2f} km | "
            f"{r['duration_mapbox_sec']:.0f} s | {r['duration_google_sec']:.0f} s | {r['dur_pct_diff']:+.1f}% | "
            f"{r['speed_mapbox_kph']:.1f} km/h | {r['speed_google_kph']:.1f} km/h | {r['via_google']} |"
        )
    (out_dir / "VALIDATION_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapbox-dir", type=Path, required=True)
    parser.add_argument("--google-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CORRIDORS_CONFIG)
    args = parser.parse_args()
    rep = run_external_validation(args.mapbox_dir, args.google_dir, args.output, config_path=args.config)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
