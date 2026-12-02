# Budget-Constrained Traffic Monitoring System — Greater Beirut (EECE 490)

**Product statement (Path A — Application-Oriented ML System):** A budget-constrained traffic monitoring application that decides **where** to place queries (Stage A), **when** to refresh cached road observations (Stage B), and **where** it can reliably infer traffic on supported unmonitored arteries (Stage C), serving predictions through FastAPI and an interactive map of Greater Beirut.

**Intended user:** A logistics or fleet-management **traffic-monitoring operator** who needs live arterial visibility across Greater Beirut under a strict Mapbox free-tier quota (`100,000` calls/month, `$0/month` target) rather than turn-by-turn consumer routing.

**Authors:** Alex Chbib · Sarmad Osman · Raymond Masri · Ricardo Ghossoub — EECE 490 Capstone, American University of Beirut
**Verified archive freeze:** December 2, 2026 (`origin/data-collection` SHA `1003d900a5d03f786a4ff360489bf00a7ea14a2e`, `215` sweeps across `9` local days `Nov 24 – Dec 2`, `93,095` corridor-leg readings, `12` rainy sweeps)

---

## Quickstart: First 10 Minutes

### Option A — Single-Command Docker Runtime (API + Interactive Map)

Requires Git, Docker Compose, and access to `origin/data-collection`:

```sh
git fetch origin data-collection
sh scripts/run_demo.sh
```

Then open:
- Interactive Operator Map: `http://127.0.0.1:8000/map/`
- OpenAPI / Swagger Docs: `http://127.0.0.1:8000/docs`
- Health & Pinned Artifact Check: `http://127.0.0.1:8000/health`

### Option B — Native Python Reproduction (`0` Live API Requests)

Requires Python `3.13` and [requirements-demo.txt](requirements-demo.txt):

```sh
python -m pip install -r requirements-demo.txt
git fetch origin data-collection
python -m traffic_sensing.spatial_coverage_benchmark --output outputs/spatial_coverage_benchmark
python -m traffic_sensing.prepare_demo --git-ref 1003d900a5d03f786a4ff360489bf00a7ea14a2e --output outputs
python -m traffic_sensing.combined_study --route-audit outputs/demo_audit/routes.csv --output outputs/combined
python -m traffic_sensing.combined_study --route-audit outputs/demo_audit/routes.csv --output outputs/combined/joint --joint
```

If reading from an authorized local folder containing `observations.csv`, `weather.csv`, `runs.jsonl`, and `raw/`, replace `--git-ref ...` with `--data-dir /path/to/archive`. Start the API server directly with:

```sh
uvicorn traffic_sensing.api:app --host 127.0.0.1 --port 8000
```

---

## Inside the Application (`/map/` & FastAPI)

1. **Automated Collection Pipeline:** An external scheduler (`cron-job.org`) triggers [`.github/workflows/collect_beirut_corridors.yml`](.github/workflows/collect_beirut_corridors.yml) `26` times per day (`1,586` Mapbox Directions calls/day unthrottled = `47,580/month`, `47.6%` of Mapbox's `100k` free tier) alongside Open-Meteo weather telemetry, archiving `61` corridors (`433` directed legs) across a `27,695`-edge OpenStreetMap graph from Khalde to Dbayeh.
2. **Monitoring Control Panel (in `/map/`):** Built by [`corridor_map_export.py`](traffic_sensing/corridor_map_export.py) from held-out Dec 1–2 replay policy metrics (`replay_policy_summary` embedded in `snapshots.json`). Operators adjust the **Budget Dial (`10%–100%`)** and switch between scheduling policies (`optimized_ml`, `optimized_fixed`, `peak_hour`, `optimized_oldest_first`, `historical_change`, `random_fixed`) to inspect projected 30-day API call savings, outdated-network rate, ETA MAE, and whether the `<= 25%` outdated & `<= 15 s` ETA SLA passes, with visual highlighting of active vs. deferred corridors. Clearly labeled **Archived replay simulation (zero live Mapbox requests)**.
3. **Live API Spatial Query Inspector (`POST /predict/spatial`):** Clicking anywhere on the map queries [`api.py`](traffic_sensing/api.py) with live snapshot legs and displays whether the location is `INFERRED` (with speed estimate, `<= 750 m` graph distance, and contributing legs) or explicitly rejected (`UNSUPPORTED_LOCAL_STREET`, `OUTSIDE_VALIDATED_RADIUS`, or `INSUFFICIENT_NEARBY_DATA`).
4. **Refresh & Scheduling Endpoints (`POST /predict/refresh`, `POST /predict/schedule`):** Ranks cached corridor legs using Stage B `hist_gbdt__history` change probabilities alongside a three-hour oldest-corridor sentinel guard.

---

## End-to-End Experimental Results (Dec 2 Freeze — `1003d900`)

### Data Audit & External Validation
- **Geometry audit (`outputs/demo_audit/routes.csv`):** Out of `93,095` corridor-leg readings across `215` sweeps (`8` full `26`-sweep days `Nov 25 – Dec 2` + `7` partial-day sweeps `Nov 24`), **`84,787` (`91.08%`)** passed checkpoint and direction checks (`usable`), while `5,970` (`6.41%` `diverted`) and `2,338` (`2.51%` `uncertain`) were excluded before training or inference.
- **Weather diversity:** `12` sweeps recorded `rain_condition > 0` (`3` on Mon `Nov 30` in validation and `9` on Wed `Dec 2` in held-out testing).
- **Google Maps cross-check (`10` corridors, `2.3 s` median offset, `$0.0020` cost):** Pearson correlation `r = 0.9860` on the `8` route-matched corridors (`r = 0.9764` across all `10`); Mapbox speeds average `6.14 km/h` slower on matched routes, motivating dimensionless slow-down normalization.

### Stage A — Spatial Placement ("Where to Query?")
Multi-waypoint greedy submodular packing (`4x` motorway/trunk, `3x` primary, `2x` secondary, `1x` tertiary) evaluated across `5` random seeds (`11–55`) at `30` hypothetical calls on the `27,695`-edge graph ([Stage A report](results/stage_a/report.md)):

| Strategy at 30 hypothetical calls | Unique directed km | Arterial coverage |
| --- | ---: | ---: |
| Random single directed edges | `3.57 km` | `0.10%` |
| Random uniform waypoint routes | `194.63 km` | `28.04%` |
| Greedy uniform waypoint routes | `314.29 km` | `50.25%` |
| Random subset of curated `61` corridors | `228.56 km` | `36.70%` |
| **Greedy subset of curated `61` corridors** | **`264.47 km`** | **`48.93%`** |

### Stage B — Temporal Refresh Scheduling ("When to Poll?")
Strict chronological split (`Nov 24–28` train `169,065` examples; `Nov 29–30` val `82,118` examples incl. `Nov 30` rain; `Dec 1–2` test `81,891` examples / `3,172` calls / `4,201` reference changes) from [Stage B report](results/stage_b/report.json). Selected candidate: **`hist_gbdt__history`** (`13` features; Val Brier `0.13218`, **Test Brier `0.13918`**, **Test PR-AUC `0.8468`** vs. `constant_prior` Test Brier `0.24136` / PR-AUC `0.4010`; `hist_gbdt__weather` rejected at `0.13217` within `val_daily_se = 0.00573`):

| Policy @ `35%` Replay (`555/day`, `16.7%` of `100k` free tier) | Outdated Rate | ETA MAE (s) | Mean Detection Delay | Detected `<= 60 min` |
| --- | ---: | ---: | ---: | ---: |
| `historical_change` | `27.08%` | `19.41 s` | `45.1 min` | `48.23%` |
| `optimized_oldest_first` | `26.98%` | `18.21 s` | `45.1 min` | `43.68%` |
| `peak_hour` | `31.80%` | `18.96 s` | `37.3 min` | `54.39%` |
| `random_fixed` (`5` seeds) | `22.86%` | `13.95 s` | `33.2 min` | `55.41%` |
| `optimized_fixed` | `21.45%` | `13.96 s` | `34.0 min` | `54.94%` |
| **`optimized_ml` (`hist_gbdt__history`)** | **`20.98%`** | **`13.09 s`** | **`31.1 min`** | **`55.03%`** |
| *`hindsight_oracle` (future upper bound)* | *`15.16%`* | *`10.89 s`* | *`20.3 min`* | *`67.29%`* |

At `75%` replay (`2,380` calls), `optimized_ml` widens its lead (`4.11%` outdated, `3.02 s` MAE, `89.57%` `<= 60m`) vs. `optimized_fixed` (`5.89%`, `4.19 s`, `87.24%`). Full `100%` unthrottled schedule hits `76.12%` `<= 60m` freshness.

### Stage C — Spatial Inference & Virtual Sensors ("What Can We Estimate Safely?")
Evaluated in [Stage C report](results/stage_c/report.json) across `84,787` usable observations (`46` spines, `408` active legs, `5`-fold Leave-Spines-Out CV) plus `71,771` future observations (`Nov 26 – Dec 2`) after `Nov 24–25` calibration (`33` sweeps):

| Experiment & Model | Ratio MAE | `R^2` | Speed MAE | Tier `+/-1` | Congested F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero-shot LSO: `citywide_mean` | `0.6089` | `0.1852` | `6.95 km/h` | `88.4%` | `0.881` |
| Zero-shot LSO: `class_mean` | `0.5726` | `0.2346` | `6.67 km/h` | `91.3%` | `0.887` |
| Zero-shot LSO: `graph_idw` | `0.5406` | `0.2961` | `6.22 km/h` | `92.9%` | `0.907` |
| **Zero-shot LSO: `spatial_gbdt`** | **`0.4533`** | **`0.4679`** | **`5.27 km/h`** | **`96.6%`** | **`0.922`** |
| Retired Virtual Sensor (7d OFF): `calibrated_time_only` | `0.3220` | `0.6903` | `3.72 km/h` | `97.9%` | `0.936` |
| **Retired Virtual Sensor (7d OFF): `calibrated_virtual_sensor_ridge`** | **`0.2138`** | **`0.8584`** | **`2.60 km/h`** | **`99.65%`** | **`0.953`** |

- **Network extension within validated `750 m` radius:** `415.47 km` directly monitored + `403.58 km` (`3,249` arterial/tertiary centerline pairs) inside `750 m` with zero extra API calls.
- **API runtime estimator check & coupled cache honesty:** The lightweight runtime `midpoint_top3` (`750 m`) answers `66,127 / 84,104` (`78.63%`) eligible readings at `7.22 km/h` MAE (`0.6051` ratio MAE) vs. matched `citywide_mean` `6.92 km/h` (`0.5828`). In the coupled spatial+temporal cache simulation (`Dec 1–2`: `1,408` dry + `1,405` rainy readings, [combined budget table](results/combined/budget.csv)), at `35%` (`1,640` calls across `3` paired holdouts) `optimized_fixed` answers `470 / 2,813` (`83.29%` unknown, `10.34 km/h`) while `optimized_ml` answers `391 / 2,813` (`86.10%` unknown, `8.72 km/h`; `255` matched cases: `8.90` fixed vs. `8.95` ML vs. `8.69 km/h` full polling). On `622` common coupled cases, offline `spatial_gbdt` leads at `7.60 km/h` vs. `midpoint_top3` `8.75 km/h`. In the extreme `4`-corridor non-overlapping `--joint` stress test ([joint results](results/combined/joint/budget.csv)), unknown rate reaches `96.30%–98.22%`.

---

## Application-Oriented ML System (Path A) — 13-Criterion Matrix

| # | Criterion | Primary Artifact / Code Reference |
|---|---|---|
| 1 | Problem definition & intended user | Operator-focused monitoring brief ([report PDF](docs/project_report.pdf), Section 1) |
| 2 | System architecture & operator workflow | `Stage A -> Collector -> Stage B -> Stage C -> /map/ & FastAPI` ([SUBMISSION_REVIEW.md](docs/SUBMISSION_REVIEW.md)) |
| 3 | Automated data acquisition & provenance | [Collection workflow](.github/workflows/collect_beirut_corridors.yml) (`215` sweeps, Open-Meteo, Google `r=0.9860`) |
| 4 | Cleaning & route-geometry QC | [`corridor_audit.py`](traffic_sensing/corridor_audit.py) (`91.08%` usable, `8,308` diverted/uncertain stripped) |
| 5 | Quantitative SLA & cost target | `<= 25%` outdated, `<= 15 s` ETA MAE, `16.7%` of Mapbox `100k` free tier @ `35%` |
| 6 | Spatial placement (Stage A) | [`spatial_coverage_benchmark.py`](traffic_sensing/spatial_coverage_benchmark.py), [Stage A results](results/stage_a/report.md) |
| 7 | ML scheduling & baseline audit (Stage B) | [`corridor_study.py`](traffic_sensing/corridor_study.py), [`results/stage_b/report.json`](results/stage_b/report.json) |
| 8 | Spatial inference & calibration (Stage C) | [`spatial_inference.py`](traffic_sensing/spatial_inference.py), [`results/stage_c/report.json`](results/stage_c/report.json) |
| 9 | Interactive frontend & control panel | [`corridor_map_export.py`](traffic_sensing/corridor_map_export.py) (`/map/` budget slider, policy compare, click query) |
| 10 | FastAPI & Docker Compose delivery | [`api.py`](traffic_sensing/api.py), [run_demo.sh](scripts/run_demo.sh), [combined results](results/combined/design.json) |
| 11 | Automated tests & failure recovery | [`tests/test_api_server.py`](tests/test_api_server.py), [`map_viewer/tests/`](map_viewer/tests/model.test.mjs) |
| 12 | Responsible ML, abstention & caveats | Unknown rendering, `750 m` cap, local-street refusal, replay disclaimer |
| 13 | Reproducibility & presentation readiness | [`results/README.md`](results/README.md), [`docs/SLIDE_DECK_BLUEPRINT.md`](docs/SLIDE_DECK_BLUEPRINT.md) |

---

## Responsible ML, Limitations & Team

- **Responsible boundaries:** Residential alleys are blacklisted (`UNSUPPORTED_LOCAL_STREET`), points beyond `750 m` abstain (`OUTSIDE_VALIDATED_RADIUS`), and failed-audit legs render as `unknown`. Offline replay in the `/map/` panel evaluates saved Dec 1–2 archives and does **not** claim closed-loop live API polling or consumer turn-by-turn routing. Beirut has zero municipal loop detectors, so validation rests on Mapbox telemetry cross-checked against `10` Google Maps corridors.
- **Team contributions:** **Alex Chbib** implemented road-graph extraction, serverless collection infrastructure, Stage C research, Google validation, FastAPI serving, and reliability/UI updates. **Sarmad Osman** contributed corridor QA, automated route-geometry auditing, temporal replay infrastructure, evaluation bug fixes, and experiment coordination. **Raymond Masri** built the Stage A spatial coverage benchmark, controlled waypoint ablations, interactive map viewer tests, and comparative analysis. **Ricardo Ghossoub** led presentation structure, comparative review, demo integration, and Path A operator walkthrough validation.

[Final Technical Report (PDF)](docs/project_report.pdf) · [Reproducible Benchmark Index](results/README.md) · [Slide Deck Blueprint](docs/SLIDE_DECK_BLUEPRINT.md) · [Daily Coupled Breakdown](results/combined/days.csv) · [Literature Context](docs/LITERATURE_AND_PRODUCT_REVIEW.md)
