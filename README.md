# Beirut City-Scale Traffic Sensing Under Hard API Budgets

**EECE 490 Capstone Project — American University of Beirut (Fall 2026/27)**  
**Team:** Alex Chbib, Sarmad Osman, Raymond Masri, Ricardo Ghossoub

Cities like Beirut have zero public inductive loop detectors or municipal traffic feeds. Polling individual road segments exhausts free API quotas in hours, while commercial historical dumps cost thousands of dollars. This repository runs a **live, automated `$0/month` sensing pipeline** across Greater Beirut and converts sparse route probes into citywide traffic estimates.

> **Live Automation Status (`Nov 24 – Nov 28, 2026 13:07` Freeze):** Triggered automatically **26 times/day** via `cron-job.org` &rarr; [`.github/workflows/collect_beirut_corridors.yml`](.github/workflows/collect_beirut_corridors.yml) pushing to `data-collection` (`1.44 s` median round, `0` error runs, `$0.00`). Current slice holds `124` total / `98` unified `61`-corridor snapshots (`42,434` leg rows), `6,748 / 100,000` free Mapbox calls used (`6.75%`), plus simultaneous Google Maps cross-validation (`r = 0.9860` route-matched, `$0.0020`). **Final 7-day freeze completes Dec 1–2, 2026.**

---

## Four Core Contributions

| # | Contribution | Main Baseline(s) | Measured Result | Where in Repo |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Live Automated `$0` Pipeline & Audited Dataset** | Static one-off dumps & Google Maps Directions | Automated `26` runs/day consumes **`47.6%`** of Mapbox's `100k` free monthly quota full-fleet (or **`16.7%`** under Stage B `35%` of the real `1,586/d` schedule &rarr; runs indefinitely at `$0/mo`); `91.06%` geometry-usable, `>95%` `03:00 AM` calibrated, `r = 0.9860` Google Maps match (`2.3 s` gap) | [corridor_collector.py](traffic_sensing/corridor_collector.py), [external_validation.py](traffic_sensing/external_validation.py), [collect_beirut_corridors.yml](.github/workflows/collect_beirut_corridors.yml) |
| **2** | **Stage A: Spatial Corridor Selection** | Naive edge polling, uniform random O-D, greedy uniform+waypoints | Greedy submodular chaining covers **`407.29 km`** audited weighted road (`65.63%` recall, **`19.83%`** overlap, `6.68 km/call`) vs. `7.45 km` naive and `313.90 km` random (`44.59%` overlap) | [spatial_coverage_benchmark.py](traffic_sensing/spatial_coverage_benchmark.py), [optimize_routes.py](traffic_sensing/optimize_routes.py) |
| **3** | **Stage B: Adaptive ML Polling Policy** | Constant prior, logistic, Random Forest, `peak_hour`, `oldest_first`, `historical_change`, `random_fixed`, `optimized_fixed` | `HistGBDT` (`13` features) cuts Val Brier `0.2422 -> 0.1433` (Test `0.1679`). Crosses `25%` outdated SLA at `~376/d` (`~19%` fewer calls than staleness heuristics, `~38%` fewer than `peak_hour`; virtually tied with `optimized_fixed` `~373/d`), with **`18.7%` faster mean detection delay** (`35.2` vs `43.3 min`) | [corridor_study.py](traffic_sensing/corridor_study.py) |
| **4** | **Stage C: Graph Inference & Virtual Sensors** | Citywide mean, road-class mean, unboosted IDW, time-only profile | Zero-shot residual GBDT cuts ratio MAE `0.2972 -> 0.2461` (`R^2 = 0.292 -> 0.495`, `4.01 km/h` MAE across `3,249` segments inside `750 m`). Virtual sensor Ridge reaches **`R^2 = 0.8047`** (`2.60 km/h` MAE, `99.2%` `+/-1` class) when target spines are OFF for `3` days | [spatial_inference.py](traffic_sensing/spatial_inference.py), [corridor_map_export.py](traffic_sensing/corridor_map_export.py) |

### Mapbox Telemetry Credibility & Honest Scope vs. `METR-LA`
- **Verified Official Mapbox Telemetry Engine:** Per official Mapbox Traffic Data specifications, Mapbox aggregates anonymous probe speeds from **over `45,000` mobile applications** across **`700M+` monthly active users (MAUs)**, **`400B+` monthly location updates**, and **`300M+` daily driving miles**, refreshing every 5 minutes across 30 billion road segments (verified customers include **Snapchat, Strava, Instacart, BMW, and Toyota**). Independently, on all `10` checked corridors Mapbox is more conservative than Google Maps (slower by `6.14 km/h` on matched routes), which cancels cleanly when normalized against local `03:00 AM` baselines.
- **Exact `$0/month` Indefinite Runway:** Mapbox Directions (`mapbox/driving-traffic`) allows `100,000` free requests/month (each up-to-25-waypoint corridor = `1` request). On the real `26`-run/day schedule (`1,586 calls/day`), unthrottled collection uses `47,580/mo` (`47.6%`, lifting `--max-monthly-requests 30000 -> 50000` keeps full collection free all year); Stage B `35%` uses `555.1/day = 16,653/mo` (`16.7%`, leaving headroom for **`~366` corridors** at `$0/month`).
- **Dataset Claim:** We do **not** claim sample-volume parity with 4-month loop datasets like `METR-LA` (`207 × 34,272`). Our contribution is **city scarcity, SHA-256 graph pinning, empirical `03:00 AM` calibration, geometry detour labeling (`91.06%` usable / `6.43%` diverted), and live Google cross-checks**.

---

## Documentation, Defense Handbook & Interactive Map

- **Full Project Report + Section 8 Team Technical & Q&A Guide:** [`docs/project_report.pdf`](docs/project_report.pdf) ([LaTeX source](docs/project_report.tex), [HTML print source](docs/project_report.html)) — *Section 8 explains every formula, feature, hyperparameter, metric, and 12 defense Q&As.*
- **Presentation Blueprint (`9` Core + `5` Backup Slides):** [`docs/SLIDE_DECK_BLUEPRINT.md`](docs/SLIDE_DECK_BLUEPRINT.md)
- **Interactive Beirut Traffic & Stage C Map:** [`outputs/beirut_corridor_map/index.html`](outputs/beirut_corridor_map/index.html)
- **Detailed Sub-Guides & Reports:** [Docs Overview](docs/README.md) | [Real ML Study Workflow](docs/RUN_REAL_ML_STUDY.md) | [Monitoring Sections](docs/MONITORING_SECTIONS.md) | [Reference Collection](docs/REFERENCE_COLLECTION.md) | [Simplification Review](docs/SIMPLIFICATION_REVIEW.md)
- **Stage Outputs:** [Stage A](outputs/spatial_coverage_benchmark/report.md) | [Stage B](outputs/corridor_study_nov28/STUDY_SUMMARY.md) | [Stage C](outputs/spatial_inference/SPATIAL_INFERENCE_SUMMARY.md) | [Google Validation](outputs/external_validation/VALIDATION_SUMMARY.md)

---

## Running Tests, FastAPI Inference & Offline Benchmarks

### 1. Unit & Viewer Tests
```powershell
python -m unittest tests.test_api_server tests.test_spatial_inference tests.test_corridor_pipeline
python -m unittest tests.test_corridor_study
node --test map_viewer/tests/*.test.mjs
```

### 2. Containerized FastAPI Server (`traffic_sensing/api.py`)
Exact endpoints: `GET /`, `GET /health`, `GET /model/info`, `GET /corridors` (`?sector=&stratum=`), `POST /predict/refresh`, `POST /predict/schedule`, `POST /predict/spatial` (enforces non-arterial & `750 m` guardrails), plus static `/map/`.
```powershell
python -m uvicorn traffic_sensing.api:app --host 0.0.0.0 --port 8000
# Or via Docker Compose:
docker compose up --build
```

### 3. Re-Run Offline Benchmarks ($0 API Calls)
```powershell
python -m traffic_sensing.spatial_coverage_benchmark --out-dir outputs/spatial_coverage_benchmark
python -m traffic_sensing.corridor_study --out-dir outputs/corridor_study_nov28
python -m traffic_sensing.spatial_inference --out-dir outputs/spatial_inference --train-days 2
python -m traffic_sensing.corridor_map_export
```

---

## Team Contributions

- **Alex Chbib:** Stage A graph construction & submodular spatial benchmark (`spatial_coverage_benchmark.py`), Mapbox/weather/Google collector (`corridor_collector.py`, `external_validation.py`), Stage C graph inference (`spatial_inference.py`), FastAPI/Docker serving (`api.py`, `Dockerfile`), and technical documentation.
- **Sarmad Osman:** Corridor definition & evening rush-hour pruning audit (`config/beirut_corridors.json`), collector QA & geometry audit verification (`corridor_audit.py`), Stage A/B experiment design, and project coordination.
- **Raymond Masri:** Interactive corridor & Stage C map viewer (`map_viewer/`, `corridor_map_export.py`), frontend JavaScript tests (`map_viewer/tests/`), external validation analysis, and Responsible ML evaluation.
- **Ricardo Ghossoub:** Slide deck engineering, presentation synthesis, comparative baseline evaluation review, and live demo integration.
