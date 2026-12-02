# Slide Deck Blueprint — EECE 490 Path A Traffic Monitoring System

**Authors:** Alex Chbib · Sarmad Osman · Raymond Masri · Ricardo Ghossoub
**Course:** EECE 490 Capstone · American University of Beirut · Fall 2026/27
**Framing:** Path A (Application-Oriented ML System) — Budget-constrained Greater Beirut traffic monitoring system for a fleet/logistics operator (`9` Core Slides + `4` Backup Q&A Slides, `~9 min` incl. live demo).
**Final Data Freeze:** December 2, 2026 (`origin/data-collection` SHA `1003d900a5d03f786a4ff360489bf00a7ea14a2e`, `215` sweeps across `9` local days `Nov 24 – Dec 2`, `93,095` rows, `12` rainy sweeps).

---

## Core Deck (9 Slides — ~9 Minutes Including Demo)

### Slide 1 — Intended User, Problem & Engineering SLA (`0:45`)
- **Who needs this:** A Beirut logistics or fleet-management **traffic-monitoring operator** who needs structured citywide visibility under a hard monthly API quota (no municipal road sensors exist in Beirut).
- **The cost trap:** Polling single `120 m` blocks drains Mapbox's `100,000` free monthly quota in hours (`3.57 km` at `30` calls; `0.12 km/call`).
- **Engineering SLA (Success Bar):** Stay at **`$0/month`** (`<= 100k` requests/month) while keeping **`<= 25%`** of monitored road time outdated and **`<= 15 s`** average leg ETA error.
- **Visual:** `presentation_kit/figures_LOCKED/Slide1_beirut_corridors_map.png`.

### Slide 2 — System Architecture & Live `$0` Collector (`0:55`)
- **Core trade-off:** Daily API Budget = Spatial Spread (routes polled) x Temporal Frequency (refreshes/day).
- **Pipeline:** `Stage A (Where to poll) -> Automated Collector -> Stage B (When to refresh) -> Stage C (Safe nearby inference) -> FastAPI + Interactive Map (/map/)`.
- **Live proof (`1003d900`):** `cron-job.org` triggers GitHub Actions `26` times/day (`1,586 calls/day` unthrottled = `47,580/month`, `47.6%` of free tier; **`16.7%`** under Stage B `35%` budget). Through Dec 2: **`215` sweeps**, **`93,095` leg rows**, **`12` rainy sweeps** (`3` Mon Nov 30 + `9` Wed Dec 2).

### Slide 3 — Data Provenance, Geometry Audit & Google Cross-Check (`0:50`)
- **Automated detour audit (`corridor_audit.py`):** Verified `93,095` rows -> kept **`84,787` usable (`91.08%`)** and stripped `5,970` diverted detours (`6.41%`) + `2,338` uncertain paths (`2.51%`) before training.
- **Simultaneous Google Maps check (`2.3 s` median gap, `$0.0020`):** **`r = 0.9860`** on route-matched corridors (`r = 0.9764` across all `10`); Mapbox averages `6.14 km/h` slower, so Stage C models predict the dimensionless slowdown ratio against `03:00 AM` empty baselines.
- **Visual:** `presentation_kit/figures_LOCKED/Slide3_mapbox_vs_google_validation.png`.

### Slide 4 — Stage A: Spatial Placement ("Where to Query?") (`1:00`)
- **Submodular greedy packing:** Packs `5–7` waypoints (`83.3 m` median junction clearance) weighted `4x` motorway/trunk, `3x` primary, `2x` secondary, `1x` tertiary on the `27,695`-edge OSM graph (`5` seeds).

| Strategy at 30 hypothetical calls | Unique directed km | Arterial coverage |
| --- | ---: | ---: |
| Random single directed edges | `3.57 km` | `0.10%` |
| Random uniform waypoint routes | `194.63 km` | `28.04%` |
| Greedy uniform waypoint routes | `314.29 km` | `50.25%` |
| Random subset of curated `61` corridors | `228.56 km` | `36.70%` |
| **Greedy subset of curated `61` corridors** | **`264.47 km`** | **`48.93%`** |

- **Visual:** `presentation_kit/figures_LOCKED/Slide4_stageA_coverage_by_budget.png`.

### Slide 5 — Stage B: Adaptive Refresh Scheduling ("When to Poll?") (`1:10`)
- **Strict chronological split:** Train `Nov 24–28` (`169,065` examples, `5` days), Val `Nov 29–30` (`82,118` incl. Nov 30 rain), Test `Dec 1–2` (`81,891` examples across `2` full `26`-sweep weekdays: `3,172` calls, `4,201` change events).
- **Model selection:** `hist_gbdt__history` (`13` features) cuts Test Brier `0.24136 -> 0.13918` (PR-AUC **`0.8468`**); weather candidate dropped by parsimony (`val_daily_se = 0.00573`).

| Policy @ `35%` Replay (`555/day`, `16.7%` free tier) | Outdated | ETA MAE (s) | Mean Delay | `<= 60m` Det. |
| --- | ---: | ---: | ---: | ---: |
| `historical_change` | `27.08%` | `19.41 s` | `45.1 min` | `48.23%` |
| `optimized_oldest_first` | `26.98%` | `18.21 s` | `45.1 min` | `43.68%` |
| `peak_hour` | `31.80%` | `18.96 s` | `37.3 min` | `54.39%` |
| `random_fixed` (`5` seeds) | `22.86%` | `13.95 s` | `33.2 min` | `55.41%` |
| `optimized_fixed` | `21.45%` | `13.96 s` | `34.0 min` | `54.94%` |
| **`optimized_ml` (`hist_gbdt__history`)** | **`20.98%`** | **`13.09 s`** | **`31.1 min`** | **`55.03%`** |

- **Visual:** `presentation_kit/figures_UPDATE_DEC1_2/Slide5_stageB_budget_tradeoff.png`.

### Slide 6 — Stage C: Safe Zero-Shot Spatial Inference (`0:55`)
- **5-Fold Leave-Spines-Out CV (`84,787` obs, `46` spines):** Residual `spatial_gbdt` cuts speed MAE from `6.95 km/h` (`citywide_mean`, `R^2 = 0.1852`) and `6.22 km/h` (`graph_idw`, `R^2 = 0.2961`) to **`5.27 km/h`** (`R^2 = 0.4679`, `0.4533` ratio MAE, **`96.6%` `+/-1`-tier accuracy**, `0.922` F1).
- **Safe `750 m` network extension:** Adds **`403.58 km`** (`3,249` arterial/tertiary pairs) inside `750 m` (`0–250 m`: `5.11 km/h`; `250–750 m`: `5.50 km/h`) at `$0` extra API cost.
- **Visual (Left/Center panels):** `presentation_kit/figures_UPDATE_DEC1_2/Slide6_7_stageC_spatial_inference.png`.

### Slide 7 — Stage C: Retired Virtual Sensors (`Nov 26 – Dec 2`) (`0:50`)
- **7-day spine retirement test:** Calibrated only on `Nov 24–25` (`33` sweeps), then turned **OFF** (`$0/day`) for `7` full days (`182` sweeps, `71,771` obs, incl. Nov 30 & Dec 2 rain):
  - `zero_shot_citywide`: `6.93 km/h` (`R^2 = 0.1929`) -> `calibrated_time_only`: `3.72 km/h` (`R^2 = 0.6903`) -> **`calibrated_virtual_sensor_ridge`**: **`2.60 km/h` MAE** (`0.2138` ratio MAE, **`R^2 = 0.8584`**, **`99.65%` `+/-1`-tier**, `0.953` F1).
- **Visual (Right panel):** `presentation_kit/figures_UPDATE_DEC1_2/Slide6_7_stageC_spatial_inference.png`.

### Slide 8 — Interactive Operator System & Live Demo (`1:30`)
- **Live Dockerized Stack (`sh scripts/run_demo.sh`):** FastAPI (`/predict/refresh`, `/predict/schedule`, `/predict/spatial`, `/health`) + browser dashboard at `/map/`.
- **Live Demo script:**
  1. Scrub the **Monitoring Control Panel** budget dial (`10%–100%`) and switch between `optimized_ml`, `optimized_fixed`, and `peak_hour` to show SLA pass/fail and active vs. deferred corridors *(explicitly labeled Archived replay simulation — zero live Mapbox calls)*.
  2. Toggle Stage C inferred arterials (`750 m` cap) and click the map to dispatch a real `POST /predict/spatial` query showing `INFERRED` speeds vs. `UNSUPPORTED_LOCAL_STREET` / `OUTSIDE_VALIDATED_RADIUS` refusal.

### Slide 9 — Honest Caveats, Reliability & Takeaways (`0:55`)
- **Honest deployment nuances:** Lightweight runtime `midpoint_top3` (`78.63%` answered at `7.22 vs 6.92 km/h` matched `citywide_mean`) trails offline `spatial_gbdt`; in coupled Dec 1–2 cache replay at `35%`, `optimized_fixed` answers more neighbor queries (`470` vs `391`) while `optimized_ml` yields lower un-matched MAE (`8.72` vs `10.34 km/h`).
- **Reliability verified:** `20`-call sequential API loop + malformed `NaN` `422` recovery + viewer test suite pass with zero failures.

---

## Backup Q&A Slides (4 Slides)
- **Backup A:** Coupled Cache & Sparse `--joint` Stress Test (`presentation_kit/figures_UPDATE_DEC1_2/BackupD_combined_cache_tradeoff.png`, `combined_budget.csv`).
- **Backup B:** Stage A Efficiency & Redundancy (`presentation_kit/figures_LOCKED/BackupB_stageA_efficiency_by_budget.png`).
- **Backup C:** Stage B Probability Calibration Across All 5 Quintiles (`presentation_kit/figures_UPDATE_DEC1_2/BackupC_stageB_model_calibration.png`).
- **Backup D:** Path A 13-Criterion Audit & System Boundaries (`docs/SUBMISSION_REVIEW.md`).
