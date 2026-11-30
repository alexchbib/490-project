"""Export collected Greater Beirut directed corridor snapshots into an interactive Leaflet viewer.

Works immediately with even 1 live snapshot (e.g., from `origin/data-collection`) and scales
automatically as multi-day snapshots accumulate.

Example:
    python -m traffic_sensing.corridor_map_export --git-ref origin/data-collection --output outputs/beirut_corridor_map
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import shutil
from typing import Any

from shapely.geometry import LineString, mapping
from shapely.ops import linemerge

from .corridor_study import classify_tier, load_corridor_dataset
from .road_graph import DEFAULT_GRAPH, load_road_graph
from .spatial_inference import ARTERIAL_HIGHWAYS, build_unmonitored_edge_inference_refs, midpoint_catalog, norm_highway

DEFAULT_CORRIDORS_CONFIG = Path(__file__).resolve().parent.parent / "config" / "beirut_corridors.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "beirut_corridor_map"
VENDOR_DIR = Path(__file__).resolve().parent.parent / "map_viewer" / "dist" / "vendor"
MAX_UNMONITORED_GEOJSON_BYTES = 5_000_000


def _opt_float(val: Any) -> float | None:
    """Parse an optional numeric value cleanly, returning None only when absent or NaN."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        num = float(val)
        return None if math.isnan(num) else num
    text = str(val).strip()
    if text.lower() in ("", "nan", "none", "null"):
        return None
    num = float(text)
    return None if math.isnan(num) else num


def _opt_int(val: Any, default: int) -> int:
    """Parse an integer flag without treating valid zero values as missing."""
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low == "true":
            return 1
        if low == "false":
            return 0
    num = _opt_float(val)
    if num is None:
        return default
    return int(num)


def _round_coords(coords: Any, precision: int = 5) -> list[list[float]]:
    """Round coordinate sequences to 5 decimals (~1m) to keep GeoJSON compact."""
    return [[round(float(x), precision), round(float(y), precision)] for x, y, *_ in coords]


def _build_unmonitored_background_geojson(
    network,
    config: dict[str, Any],
    spatial_radius_m: float = 750.0,
) -> dict[str, Any]:
    """Build compact GeoJSON of Greater Beirut graph edges not covered by monitored corridors."""
    covered_edges: set[int] = set()
    for corridor in config["corridors"]:
        for leg in corridor["legs"]:
            covered_edges.update(int(eid) for eid in leg["edge_ids"])

    if spatial_radius_m > 0:
        leg_id_list, refs_by_pair = build_unmonitored_edge_inference_refs(
            network, config, max_radius_m=float(spatial_radius_m), top_k=3
        )
    else:
        leg_id_list, refs_by_pair = [], {}

    def _collect_features(arterial_only: bool) -> list[dict[str, Any]]:
        seen_pairs: set[tuple[int, int, str]] = set()
        feats: list[dict[str, Any]] = []
        for u, v, _key, data in network.graph.edges(keys=True, data=True):
            eid = int(data["edge_id"])
            if eid in covered_edges:
                continue
            hw = norm_highway(data.get("highway"))
            is_arterial = hw in ARTERIAL_HIGHWAYS
            if arterial_only and not is_arterial:
                continue
            pair_key = (min(int(u), int(v)), max(int(u), int(v)), hw)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            geom = data.get("geometry")
            if geom is None:
                continue
            coords = _round_coords(geom.coords)
            if len(coords) < 2:
                continue
            props: dict[str, Any] = {
                "highway": hw,
                "road_class": "arterial" if is_arterial else "local",
            }
            ref_info = refs_by_pair.get(pair_key)
            if ref_info is not None:
                props["infer_dist_m"] = ref_info["nearest_dist_m"]
                props["infer_refs"] = ref_info["refs"]
            feats.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "LineString", "coordinates": coords},
                    "properties": props,
                }
            )
        return feats

    features = _collect_features(arterial_only=False)
    payload: dict[str, Any] = {
        "type": "FeatureCollection",
        "infer_radius_m": float(spatial_radius_m),
        "infer_leg_ids": leg_id_list,
        "features": features,
    }
    if len(json.dumps(payload, separators=(",", ":")).encode("utf-8")) > MAX_UNMONITORED_GEOJSON_BYTES:
        features = _collect_features(arterial_only=True)
        payload["features"] = features
    return payload


def _build_leg_geometries(network, config: dict[str, Any]) -> dict[str, LineString]:
    """Assemble continuous WGS84 LineStrings for every corridor leg from the frozen graph."""
    geoms: dict[str, LineString] = {}
    for corridor in config["corridors"]:
        for leg in corridor["legs"]:
            coords: list[tuple[float, float]] = []
            for idx, eid in enumerate(leg["edge_ids"]):
                edge_geom: LineString = network.graph.edges[network.edge_index[int(eid)]]["geometry"]
                pts = list(edge_geom.coords)
                if idx == 0:
                    coords.extend(pts)
                elif coords and pts[0] == coords[-1]:
                    coords.extend(pts[1:])
                else:
                    coords.extend(pts)
            line = LineString(coords) if len(coords) >= 2 else LineString(
                [(leg["start_lon"], leg["start_lat"]), (leg["end_lon"], leg["end_lat"])]
            )
            # Slightly offset opposing directions (approx 15m right-hand shift) so both
            # directions remain visually distinct and independently clickable on divided roads
            try:
                shifted = line.parallel_offset(0.00014, "right", join_style=2)
                if not shifted.is_empty:
                    if shifted.geom_type == "MultiLineString":
                        merged = linemerge(shifted)
                        if merged.geom_type == "LineString":
                            line = merged
                    elif shifted.geom_type == "LineString":
                        line = shifted
            except Exception:
                pass
            geoms[str(leg["leg_id"])] = line
    return geoms


def _build_html_page(has_local_vendor: bool) -> str:
    css_tag = (
        '<link rel="stylesheet" href="vendor/leaflet.css" />'
        if has_local_vendor
        else '<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />'
    )
    js_tag = (
        '<script src="vendor/leaflet.js"></script>'
        if has_local_vendor
        else '<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>'
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Greater Beirut Directed Corridors — Archived Traffic Observations</title>
{css_tag}
<style>
  html, body, #map {{ margin: 0; padding: 0; width: 100%; height: 100%; background: #0f172a; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #f8fafc; }}
  body.dark-basemap .leaflet-tile-pane {{
    filter: invert(100%) hue-rotate(180deg) brightness(92%) contrast(90%) grayscale(25%);
  }}
  .panel {{
    position: fixed; top: 14px; right: 14px; z-index: 1000; width: 350px; max-width: calc(100vw - 28px);
    background: rgba(15, 23, 42, 0.94); border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 10px; padding: 14px 16px; box-shadow: 0 10px 25px rgba(0,0,0,0.5);
  }}
  .panel h2 {{ margin: 0 0 6px; font-size: 15px; color: #38bdf8; }}
  .panel label.field {{ display: block; font-size: 11px; color: #94a3b8; margin-top: 8px; margin-bottom: 3px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .panel select, .panel input[type=range] {{ width: 100%; box-sizing: border-box; background: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 6px; padding: 6px 8px; font-size: 12px; }}
  .stats-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 10px; font-size: 12px; }}
  .stat-box {{ background: #1e293b; border-radius: 6px; padding: 7px 9px; }}
  .stat-label {{ font-size: 10px; color: #94a3b8; }}
  .stat-val {{ font-size: 14px; font-weight: 700; color: #f1f5f9; }}
  .controls-row {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-top: 10px; font-size: 12px; }}
  .chk-col {{ display: flex; flex-direction: column; gap: 4px; }}
  .chk-label {{ display: flex; align-items: center; gap: 6px; color: #cbd5e1; cursor: pointer; }}
  .theme-btn {{
    background: #1e293b; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px;
    padding: 4px 9px; font-size: 11px; cursor: pointer; white-space: nowrap;
  }}
  .theme-btn:hover {{ background: #334155; }}
  .baseline-note {{
    margin-top: 9px; padding: 7px 9px; border-radius: 6px; font-size: 11px; line-height: 1.4;
    background: rgba(245, 158, 11, 0.14); border: 1px solid rgba(245, 158, 11, 0.35); color: #fde68a;
  }}
  .baseline-note.ok {{
    background: rgba(56, 189, 248, 0.12); border-color: rgba(56, 189, 248, 0.3); color: #bae6fd;
  }}
  .legend {{
    position: fixed; bottom: 22px; left: 14px; z-index: 1000;
    background: rgba(15, 23, 42, 0.94); border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 8px; padding: 10px 14px; font-size: 12px; line-height: 1.6;
  }}
  .swatch {{ display: inline-block; width: 14px; height: 4px; margin-right: 7px; vertical-align: middle; border-radius: 2px; }}
  .swatch-dashed {{ display: inline-block; width: 14px; height: 0; border-top: 2.5px dashed #38bdf8; margin-right: 7px; vertical-align: middle; }}
  .leaflet-popup-content {{ color: #0f172a; font-size: 12px; line-height: 1.45; }}
</style>
</head>
<body class="dark-basemap">
<div id="map"></div>
<div class="panel">
  <h2>Greater Beirut Corridors</h2>
  <div id="meta-line" style="font-size:11px;color:#cbd5e1;">Loading snapshots...</div>
  <label class="field" for="snap-select">Snapshot (Beirut Local Time)</label>
  <select id="snap-select"></select>
  <input id="snap-slider" type="range" min="0" max="0" value="0" style="margin-top:6px;" />
  <label class="field" for="corridor-filter">Filter Corridor</label>
  <select id="corridor-filter"><option value="ALL">All Directed Corridors</option></select>
  <div class="stats-grid">
    <div class="stat-box"><div class="stat-label">Mean Speed</div><div class="stat-val" id="st-speed">--</div></div>
    <div class="stat-box"><div class="stat-label">Known congestion annotations</div><div class="stat-val" id="st-probe">--</div></div>
    <div class="stat-box"><div class="stat-label">Beirut Weather</div><div class="stat-val" id="st-weather">--</div></div>
    <div class="stat-box"><div class="stat-label">Detours Flagged</div><div class="stat-val" id="st-detour">--</div></div>
  </div>
  <div class="controls-row">
    <div class="chk-col">
      <label class="chk-label"><input id="toggle-unmonitored" type="checkbox" checked /> Unmonitored roads</label>
      <label class="chk-label"><input id="toggle-inferred" type="checkbox" checked /> Inferred arterials (Stage C)</label>
    </div>
    <button id="toggle-theme" class="theme-btn" type="button">Basemap: Dark</button>
  </div>
  <div id="baseline-note" class="baseline-note" style="display:none;"></div>
</div>
<div class="legend">
  <div style="font-weight:700;margin-bottom:4px;color:#38bdf8;">Delay Ratio (vs. Baseline)</div>
  <div><span class="swatch" style="background:#22c55e;"></span>Free Flow (&lt; 1.20x)</div>
  <div><span class="swatch" style="background:#eab308;"></span>Moderate (1.20x – 1.55x)</div>
  <div><span class="swatch" style="background:#f97316;"></span>Heavy (1.55x – 2.10x)</div>
  <div><span class="swatch" style="background:#ef4444;"></span>Severe Jam (&ge; 2.10x)</div>
  <div><span class="swatch" style="background:#94a3b8;"></span>Missing Corridor Poll</div>
  <div id="legend-inferred"><span class="swatch-dashed"></span>Inferred Arterial (Stage C)</div>
  <div><span class="swatch" style="background:#475569;height:2px;"></span>Unmonitored Road (Unknown)</div>
</div>
{js_tag}
<script>
const TIER_COLORS = {{ 0: "#22c55e", 1: "#eab308", 2: "#f97316", 3: "#ef4444" }};
const TIER_LABELS = {{ 0: "Free Flow", 1: "Moderate", 2: "Heavy", 3: "Severe Jam" }};
const map = L.map("map", {{ center: [33.872, 35.528], zoom: 12, preferCanvas: true }});
L.tileLayer("https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
  attribution: "&copy; OpenStreetMap contributors", maxZoom: 19
}}).addTo(map);

let geoLayer = null;
let unmonitoredLayer = null;
let geoBase = null;
let snapData = null;
let unmonData = null;
let currentSnap = null;

function classifyTier(dr) {{
  if (dr < 1.20) return 0;
  if (dr < 1.55) return 1;
  if (dr < 2.10) return 2;
  return 3;
}}

function computeInferredState(f, snap) {{
  if (!snap || !unmonData || !unmonData.infer_leg_ids || !f.properties || !f.properties.infer_refs) return null;
  const legIds = unmonData.infer_leg_ids;
  let num = 0.0, den = 0.0;
  for (const [legIdx, w] of f.properties.infer_refs) {{
    const lid = legIds[legIdx];
    const rec = lid ? snap.legs[lid] : null;
    if (rec && !rec.detour_flag && Number.isFinite(rec.static_delay_ratio) && rec.static_delay_ratio > 0) {{
      num += w * rec.static_delay_ratio;
      den += w;
    }}
  }}
  if (den <= 0.0) return null;
  const dr = Math.round((num / den) * 100) / 100;
  return {{ delay_ratio: dr, tier: classifyTier(dr) }};
}}

function styleUnmonitored(f) {{
  const showInferred = document.getElementById("toggle-inferred").checked;
  if (showInferred && currentSnap && f.properties && f.properties.infer_refs) {{
    const inf = computeInferredState(f, currentSnap);
    if (inf) {{
      return {{
        color: TIER_COLORS[inf.tier] || "#94a3b8",
        weight: 2.6,
        opacity: 0.72,
        dashArray: "5, 5",
      }};
    }}
  }}
  const isDark = document.body.classList.contains("dark-basemap");
  const isArterial = f.properties && f.properties.road_class === "arterial";
  return {{
    color: isDark ? (isArterial ? "#475569" : "#334155") : (isArterial ? "#64748b" : "#94a3b8"),
    weight: isArterial ? 1.8 : 1.0,
    opacity: isArterial ? 0.52 : 0.30,
    dashArray: null,
  }};
}}

function buildUnmonitoredPopup(f) {{
  const p = f.properties || {{}};
  const hw = p.highway || "road";
  const showInferred = document.getElementById("toggle-inferred").checked;
  const inf = showInferred ? computeInferredState(f, currentSnap) : null;
  if (inf) {{
    return `<b>Inferred ${{hw}} (graph-neighbor weighted average)</b><br>` +
      `Est. Delay Ratio: <b>${{inf.delay_ratio}}x</b> (${{TIER_LABELS[inf.tier]}})<br>` +
      `Nearest configured probe: <b>${{p.infer_dist_m}} m</b>`;
  }}
  return `<b>Unmonitored Street (${{hw}})</b><br>State: <b>Unknown</b> (inference hidden or no usable nearby reading).`;
}}

function renderBaselineNote(summary, si) {{
  const el = document.getElementById("baseline-note");
  if (!summary) {{ el.style.display = "none"; return; }}
  el.style.display = "block";
  let text = "";
  if (summary.mode === "osm_fallback") {{
    el.className = "baseline-note";
    text = "Baseline: temporary OSM speed-limit fallback (overnight 03:07 AM Beirut baseline not collected yet; daytime ratios look redder against static speed limits).";
  }} else if (summary.mode === "overnight_03am") {{
    el.className = "baseline-note ok";
    text = `Baseline: anchored to 03:00 AM overnight median across ${{summary.overnight_03am_legs}} legs.`;
  }} else {{
    el.className = "baseline-note";
    text = `Baseline: ${{summary.overnight_03am_legs}} overnight 03:00 AM legs, ${{summary.osm_fallback_legs}} OSM speed-limit fallback legs.`;
  }}
  if (si && si.radius_m > 0 && si.inferred_features > 0) {{
    text += ` Observed colors use retrospective baselines. Dashed estimates use static graph free flow with up to three graph neighbors (${{Math.round(si.radius_m)}} m search radius).`;
  }}
  el.innerHTML = text;
}}

function renderSnapshot(idx) {{
  if (!geoBase || !snapData) return;
  const snap = snapData.snapshots[idx];
  currentSnap = snap;
  const filterCid = document.getElementById("corridor-filter").value;
  document.getElementById("snap-select").value = String(idx);
  document.getElementById("snap-slider").value = String(idx);

  let speeds = [], probes = [], detours = 0;
  if (geoLayer) map.removeLayer(geoLayer);

  geoLayer = L.geoJSON(geoBase, {{
    filter: (f) => filterCid === "ALL" || f.properties.corridor_id === filterCid,
    style: (f) => {{
      const rec = snap.legs[f.properties.leg_id];
      const color = rec && !rec.detour_flag ? (TIER_COLORS[rec.tier] || "#94a3b8") : "#94a3b8";
      return {{ color, weight: 4.4, opacity: 0.92 }};
    }},
    onEachFeature: (f, layer) => {{
      const p = f.properties;
      const rec = snap.legs[p.leg_id];
      if (rec && rec.detour_flag) detours += 1;
      if (rec && !rec.detour_flag) {{
        if (rec.live_speed_kph != null) speeds.push(rec.live_speed_kph);
        if (rec.live_probe_pct != null) probes.push(rec.live_probe_pct);
      }}
      const body = rec && rec.detour_flag
        ? `<b>${{p.corridor_id}}</b><br>State: <b>Unknown</b> (observation failed route checks).`
        : rec
        ? `<b>${{p.corridor_id}}</b> (Leg ${{p.leg_index}})<br>` +
          `Highway: ${{p.dominant_highway}}<br>` +
          `Recorded duration: <b>${{rec.duration_sec}}s</b> (Baseline: ${{rec.baseline_ff_sec}}s, ${{rec.baseline_source}})<br>` +
          `Delay Ratio: <b>${{rec.delay_ratio}}x</b> | Speed: <b>${{rec.live_speed_kph}} km/h</b><br>` +
          `Distance: ${{rec.distance_m}}m (Exp: ${{p.expected_distance_m}}m)<br>` +
          `Known congestion annotations: ${{rec.live_probe_pct != null ? Math.round(rec.live_probe_pct * 100) + "%" : "n/a"}}`
        : `<b>${{p.corridor_id}}</b><br>No observation in this snapshot.`;
      layer.bindPopup(body);
      layer.bindTooltip(`${{p.corridor_id}} | ${{rec && !rec.detour_flag ? rec.live_speed_kph + " km/h (" + rec.delay_ratio + "x)" : "Unknown"}}`);
    }}
  }}).addTo(map);
  if (unmonitoredLayer && map.hasLayer(unmonitoredLayer)) {{
    unmonitoredLayer.setStyle(styleUnmonitored);
    unmonitoredLayer.bringToBack();
  }}
  geoLayer.bringToFront();

  const avg = (arr) => arr.length ? (arr.reduce((a, b) => a + b, 0) / arr.length) : null;
  const ms = avg(speeds);
  const mp = avg(probes);
  document.getElementById("st-speed").textContent = ms != null ? `${{ms.toFixed(1)}} km/h` : "--";
  document.getElementById("st-probe").textContent = mp != null ? `${{(mp * 100).toFixed(0)}}%` : "--";
  document.getElementById("st-detour").textContent = `${{detours}}`;
  const w = snap.weather;
  document.getElementById("st-weather").textContent = w && w.weather_missing === 0 && w.temperature_c != null
    ? `${{w.temperature_c}}°C · ${{w.rain_condition ? "Rain" : "Dry"}}`
    : "Missing";
  document.getElementById("meta-line").textContent = `${{snap.beirut_label}} (${{snap.provider}}) · ${{Object.keys(snap.legs).length}} legs`;
}}

Promise.all([
  fetch("latest_corridors.geojson").then(r => r.json()),
  fetch("snapshots.json").then(r => r.json()),
  fetch("unmonitored_roads.geojson").then(r => r.ok ? r.json() : {{ features: [] }}).catch(() => ({{ features: [] }}))
])
  .then(([geo, snaps, unmon]) => {{
    geoBase = geo;
    snapData = snaps;
    unmonData = unmon;
    const si = snaps.spatial_inference || {{}};
    if (si.radius_m > 0) {{
      document.getElementById("legend-inferred").innerHTML =
        `<span class="swatch-dashed"></span>Inferred Arterial (&le;${{Math.round(si.radius_m)}}m, Stage C)`;
    }}
    if (unmon && unmon.features && unmon.features.length) {{
      unmonitoredLayer = L.geoJSON(unmon, {{
        style: styleUnmonitored,
        onEachFeature: (f, layer) => {{
          layer.bindPopup(() => buildUnmonitoredPopup(f));
        }}
      }}).addTo(map);
    }}
    const sel = document.getElementById("snap-select");
    const slider = document.getElementById("snap-slider");
    slider.max = Math.max(0, snaps.snapshots.length - 1);
    snaps.snapshots.forEach((s, i) => {{
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = `${{s.beirut_label}} (${{s.provider}})`;
      sel.appendChild(opt);
    }});
    const cFilter = document.getElementById("corridor-filter");
    const corridorIds = [...new Set(geo.features.map(f => f.properties.corridor_id))].sort();
    cFilter.options[0].textContent = `All ${{corridorIds.length}} Directed Corridors`;
    corridorIds.forEach(cid => {{
      const opt = document.createElement("option");
      opt.value = cid;
      opt.textContent = cid;
      cFilter.appendChild(opt);
    }});
    document.getElementById("toggle-unmonitored").addEventListener("change", (e) => {{
      if (!unmonitoredLayer) return;
      if (e.target.checked) {{ unmonitoredLayer.addTo(map); unmonitoredLayer.bringToBack(); if (geoLayer) geoLayer.bringToFront(); }}
      else {{ map.removeLayer(unmonitoredLayer); }}
    }});
    document.getElementById("toggle-inferred").addEventListener("change", () => {{
      if (unmonitoredLayer) unmonitoredLayer.setStyle(styleUnmonitored);
    }});
    document.getElementById("toggle-theme").addEventListener("click", (e) => {{
      const isDark = document.body.classList.toggle("dark-basemap");
      e.target.textContent = isDark ? "Basemap: Dark" : "Basemap: Light";
      if (unmonitoredLayer) unmonitoredLayer.setStyle(styleUnmonitored);
    }});
    sel.addEventListener("change", () => renderSnapshot(Number(sel.value)));
    slider.addEventListener("input", () => renderSnapshot(Number(slider.value)));
    cFilter.addEventListener("change", () => renderSnapshot(Number(sel.value)));
    renderBaselineNote(snaps.baseline_summary, si);
    renderSnapshot(Math.max(0, snaps.snapshots.length - 1));
  }})
  .catch(err => {{ document.getElementById("meta-line").textContent = "Serve over HTTP (`python -m http.server`) to load JSON: " + err; }});
</script>
</body>
</html>
"""


def export_corridor_map(
    config_path: Path = DEFAULT_CORRIDORS_CONFIG,
    graph_path: Path = DEFAULT_GRAPH,
    data_dir: Path | None = None,
    git_ref: str | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    spatial_report: Path | None = None,
    spatial_radius_m: float | None = None,
    route_audit: Path | None = None,
) -> dict[str, Any]:
    """Export interactive Beirut corridor GeoJSON, unmonitored road context, snapshots JSON, and HTML viewer."""
    config, obs_df, weather_df = load_corridor_dataset(config_path, data_dir, git_ref, route_audit=route_audit)
    network = load_road_graph(graph_path, expected_version=config.get("graph_version"))
    leg_geoms = _build_leg_geometries(network, config)
    static_baselines = {lid: leg["expected_free_flow_sec"] for lid, leg in midpoint_catalog(config).items()}

    report_radius = 750.0
    if spatial_report is not None and Path(spatial_report).exists():
        rep = json.loads(Path(spatial_report).read_text(encoding="utf-8"))
        if (rep.get("zero_shot_baseline") == "static_graph_free_flow"
                and all(rep.get(key) == config[key] for key in ("corridors_version", "graph_version"))):
            report_radius = float(rep["network_extension"]["effective_radius_m"])

    effective_radius = report_radius if spatial_radius_m is None else float(spatial_radius_m)

    unmonitored_geojson = _build_unmonitored_background_geojson(
        network, config, spatial_radius_m=effective_radius
    )
    inferred_features = sum(
        1 for feat in unmonitored_geojson["features"] if "infer_refs" in feat["properties"]
    )
    spatial_meta = {"estimator": "graph_neighbor_top3", "radius_m": effective_radius,
                    "inferred_features": inferred_features}

    # For map display, anchor baseline_ff_sec to overnight median if available else expected_free_flow_sec
    ff_by_leg: dict[str, float] = {}
    baseline_source_by_leg: dict[str, str] = {}
    for leg_id, grp in obs_df.groupby("leg_id"):
        overnight = grp[(grp["beirut_dt"].dt.hour < 5) & ~grp["detour_flag"]]
        if len(overnight) >= 1:
            ff_by_leg[str(leg_id)] = float(overnight["duration_sec"].median())
            baseline_source_by_leg[str(leg_id)] = "overnight_03am"
        else:
            ff_by_leg[str(leg_id)] = static_baselines[str(leg_id)]
            baseline_source_by_leg[str(leg_id)] = "osm_expected_fallback"

    n_overnight = sum(1 for src in baseline_source_by_leg.values() if src == "overnight_03am")
    n_fallback = sum(1 for src in baseline_source_by_leg.values() if src == "osm_expected_fallback")
    if n_overnight > 0 and n_fallback == 0:
        baseline_mode = "overnight_03am"
    elif n_overnight == 0:
        baseline_mode = "osm_fallback"
    else:
        baseline_mode = "mixed"
    baseline_summary = {
        "mode": baseline_mode,
        "overnight_03am_legs": n_overnight,
        "osm_fallback_legs": n_fallback,
    }

    weather_by_snap: dict[str, dict[str, Any]] = {}
    if not weather_df.empty:
        for row in weather_df.to_dict("records"):
            temp_val = _opt_float(row.get("temperature_c"))
            weather_by_snap[str(row["snapshot_id"])] = {
                "temperature_c": None if temp_val is None else round(temp_val, 1),
                "rain_condition": _opt_int(row.get("rain_condition"), default=0),
                "weather_missing": _opt_int(row.get("weather_missing"), default=1 if temp_val is None else 0),
            }

    snaps_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    snap_order: dict[str, Any] = {}
    for row in obs_df.to_dict("records"):
        sid = str(row["snapshot_id"])
        snaps_grouped[sid].append(row)
        if sid not in snap_order:
            snap_order[sid] = row["req_ts"]

    ordered_sids = sorted(snap_order.keys(), key=lambda s: snap_order[s])
    snapshots_list = []
    for sid in ordered_sids:
        rows = snaps_grouped[sid]
        bdt = rows[0]["beirut_dt"]
        legs_dict: dict[str, Any] = {}
        for r in rows:
            lid = str(r["leg_id"])
            ff = max(1.0, ff_by_leg[lid])
            dr = round(float(r["duration_sec"]) / ff, 2)
            static_ratio = min(6.0, max(0.5, float(r["duration_sec"]) / static_baselines[lid]))
            probe = _opt_float(r.get("live_probe_pct"))
            spd = _opt_float(r.get("live_speed_kph"))
            legs_dict[lid] = {
                "duration_sec": round(float(r["duration_sec"]), 1),
                "baseline_ff_sec": round(ff, 1),
                "baseline_source": baseline_source_by_leg.get(lid, "osm_expected_fallback"),
                "delay_ratio": dr,
                "static_delay_ratio": static_ratio,
                "tier": classify_tier(dr),
                "distance_m": round(float(r["distance_m"]), 1),
                "live_speed_kph": None if spd is None else round(spd, 1),
                "live_probe_pct": None if probe is None else round(probe, 3),
                "detour_flag": str(r.get("detour_flag", False)).lower() == "true",
            }
        snapshots_list.append(
            {
                "snapshot_id": sid,
                "provider": str(rows[0]["provider"]),
                "utc_time": snap_order[sid].isoformat(),
                "beirut_label": bdt.strftime("%Y-%m-%d %H:%M"),
                "weather": weather_by_snap.get(sid, {"weather_missing": 1}),
                "legs": legs_dict,
            }
        )

    latest_snap = snapshots_list[-1]
    features = []
    for corridor in config["corridors"]:
        for leg in corridor["legs"]:
            lid = str(leg["leg_id"])
            latest_rec = latest_snap["legs"].get(lid, {})
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(leg_geoms[lid]),
                    "properties": {
                        "leg_id": lid,
                        "corridor_id": corridor["corridor_id"],
                        "corridor_name": corridor["name"],
                        "leg_index": int(leg["leg_index"]),
                        "sector": corridor["sector"],
                        "direction": corridor["direction"],
                        "dominant_highway": leg["dominant_highway"],
                        "expected_distance_m": leg["expected_distance_m"],
                        **latest_rec,
                    },
                }
            )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "latest_corridors.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8"
    )
    (output_dir / "unmonitored_roads.geojson").write_text(
        json.dumps(unmonitored_geojson, separators=(",", ":")), encoding="utf-8"
    )
    (output_dir / "snapshots.json").write_text(
        json.dumps(
            {
                "corridors_version": config["corridors_version"],
                "graph_version": config["graph_version"],
                "baseline_summary": baseline_summary,
                "spatial_inference": spatial_meta,
                "snapshots": snapshots_list,
            }
        ),
        encoding="utf-8",
    )

    has_vendor = VENDOR_DIR.exists() and (VENDOR_DIR / "leaflet.js").exists()
    if has_vendor:
        dest_vendor = output_dir / "vendor"
        dest_vendor.mkdir(exist_ok=True)
        for fname in ("leaflet.css", "leaflet.js"):
            shutil.copy2(VENDOR_DIR / fname, dest_vendor / fname)

    (output_dir / "index.html").write_text(_build_html_page(has_vendor), encoding="utf-8")
    return {
        "snapshots": len(snapshots_list),
        "features": len(features),
        "unmonitored_features": len(unmonitored_geojson["features"]),
        "inferred_features": inferred_features,
        "spatial_radius_m": effective_radius,
        "baseline_mode": baseline_mode,
        "latest_snapshot": latest_snap["beirut_label"],
        "output_dir": str(output_dir.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir", type=Path)
    src.add_argument("--git-ref")
    parser.add_argument("--config", type=Path, default=DEFAULT_CORRIDORS_CONFIG)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--spatial-report", type=Path, default=None)
    parser.add_argument("--spatial-radius-m", type=float, default=None)
    parser.add_argument("--route-audit", type=Path)
    args = parser.parse_args()

    res = export_corridor_map(
        config_path=args.config,
        graph_path=args.graph,
        data_dir=args.data_dir,
        git_ref=args.git_ref,
        output_dir=args.output,
        spatial_report=args.spatial_report,
        spatial_radius_m=args.spatial_radius_m,
        route_audit=args.route_audit,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
