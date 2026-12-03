# CLAUDE.md

## Project goal
EECE 490 capstone (AUB): a budget-constrained traffic-monitoring system for Greater
Beirut. Decides **where** to query (Stage A), **when** to refresh cached observations
(Stage B), and **where** it can safely infer traffic on unmonitored roads (Stage C),
serving results via FastAPI + a Leaflet map, under a Mapbox free-tier quota (100k
calls/month). Authors: Chbib, Osman, Masri, Ghossoub.

## Pipeline overview
1. **Road graph** — `build_beirut_network.py` (needs `requirements-geo.txt`: osmnx/
   geopandas/folium) downloads/cleans the Greater Beirut OSM drivable network, writes
   `output/beirut_graph.graphml` + CSV/GeoJSON/Parquet exports. `output/` is gitignored
   and must be rebuilt locally (or restored) before running the API/Docker image —
   **Dockerfile `COPY output/beirut_graph.graphml` will fail on a fresh clone** until
   this is generated once and present on disk.
2. **Corridors config** — `traffic_sensing/beirut_corridors.py` generates
   `config/beirut_corridors.json` (61 corridors / 433 directed legs: 30 backbone +
   greedy-covered arterial/tertiary additions).
3. **Collection** — `traffic_sensing/corridor_collector.py` (Mapbox Directions or Apify)
   + Open-Meteo weather, run 26x/day by `.github/workflows/collect_beirut_corridors.yml`
   (triggered externally via cron-job.org) and pushed to the orphan branch
   `origin/data-collection` (not in `main`). `scripts/run_demo.sh` fetches a pinned
   commit (`1003d900a5d03f786a4ff360489bf00a7ea14a2e`) of that branch.
4. **Audit** — `traffic_sensing/corridor_audit.py` validates saved route geometry
   offline (checkpoint order, overlap, direction) against the road graph; splits
   observations into usable/diverted/uncertain (~91% usable on the Dec 2 freeze).
5. **Stage A (placement)** — `spatial_coverage_benchmark.py` / `optimize_routes.py` /
   `route_candidates.py`: greedy submodular corridor coverage vs. random baselines.
6. **Stage B (refresh scheduling)** — `corridor_study.py`: builds a leakage-free,
   chronologically split dataset, trains/compares classifiers (constant prior,
   logistic, random forest, HistGBDT ± weather/history features), selects
   `hist_gbdt__history`, and runs budgeted replay against baseline policies
   (`peak_hour`, `historical_change`, `optimized_fixed`, `optimized_ml`, etc.).
7. **Stage C (spatial inference)** — `spatial_inference.py`: Leave-Spines-Out CV
   (`citywide_mean` → `class_mean` → `graph_idw` → `spatial_gbdt`) plus a calibrated
   virtual-sensor (Ridge) transfer model for permanently "retired" corridors.
8. **Combined/demo glue** — `combined_study.py` (coupled spatial+temporal cache replay,
   incl. a `--joint` non-overlapping stress test), `prepare_demo.py` (runs
   audit → Stage B → Stage C → map export end-to-end from a pinned archive or
   `--data-dir`), `corridor_map_export.py` (builds the Leaflet control panel JSON/HTML
   under `outputs/beirut_corridor_map/`).
9. **Serving** — `traffic_sensing/api.py` (FastAPI): `/predict/refresh`,
   `/predict/schedule`, `/predict/spatial`, `/health`, serves `/map/` (static files from
   `MAP_DIR`), loads the Stage B model (`MODEL_PATH`, a joblib pipeline) and Stage C
   report. Dockerized via `Dockerfile` + `docker-compose.yml`.

## Key files
- `traffic_sensing/road_graph.py` — loads/hashes the versioned graphml snapshot.
- `traffic_sensing/corridor_study.py` — shared by Stage B, the API, and demo prep
  (feature engineering, model selection, replay policies, `rank_refresh_corridors`).
- `traffic_sensing/scheduling_decision.py` — exports one archived Stage B decision (selected,
  deferred, pre-decision cache) via the replay's `decision_observer` hook; kept only when the
  replayed aggregate equals the published policy CSV. The map shows it as Observed/Cached/Unknown.
- `traffic_sensing/google_maps.py` — independent cross-check against Google routes.
- `traffic_sensing/cost_accounting.py`, `reconcile_costs.py`, `project_monthly_cost.py`
  — Mapbox/Apify quota and spend tracking.
- `config/beirut_corridors.json`, `config/spatial_benchmark_folds.json` — pinned
  corridor + CV-fold definitions (versioned by hash, checked at runtime).
- `map_viewer/` — vendored Leaflet viewer (`dist/` = built/served, `review/` = a
  variant, with its own `tests/*.test.mjs`).
- `results/` — committed aggregate CSV/JSON/PNG evidence (small); `outputs/` — large
  generated artifacts, gitignored, produced locally.
- Many other `traffic_sensing/*.py` modules (`core.py`, `data.py`, `experiment.py`,
  `graph_replay.py`, `train_graph.py`, etc.) are earlier/legacy experiment paths kept
  for history — see `docs/LEGACY_WORKFLOWS.md` and `docs/SIMPLIFICATION_REVIEW.md`
  for what's superseded vs. still load-bearing.

## How to run
- **Docker (full API + map):** `sh scripts/run_demo.sh` → `http://127.0.0.1:8000/map/`,
  `/docs`, `/health`. Requires the pinned `data-collection` archive and a pre-built
  `output/beirut_graph.graphml`.
- **Native, zero live API calls:** install `requirements-demo.txt`, then
  `python -m traffic_sensing.spatial_coverage_benchmark`,
  `python -m traffic_sensing.prepare_demo --git-ref <sha>` (or `--data-dir`),
  `python -m traffic_sensing.combined_study ...` (see `results/README.md` for the
  exact pinned commands/counts).
- **API only:** `uvicorn traffic_sensing.api:app --host 127.0.0.1 --port 8000`.
- **Tests:** `python -m unittest discover -s tests` (pytest is not installed; test modules import
  fixtures from each other, e.g. `from test_road_graph import ...`); `map_viewer/tests/*.test.mjs`.
- `git` is not on PATH in this environment; GitHub Desktop's copy is at
  `%LOCALAPPDATA%\GitHubDesktop\app-*\resources\app\git\cmd\git.exe` (needed for `--git-ref` loads).
- Live collection requires `MAPBOX_ACCESS_TOKEN` / `APIFY_TOKEN` (`.env.example`); the
  course demo path makes zero live provider calls.

## Known gaps / things to watch
- `output/` and `outputs/` are both gitignored; several entry points assume generated
  artifacts (`output/beirut_graph.graphml`, `outputs/corridor_study/selected_model.joblib`)
  already exist on disk — run the corresponding generator first.
- As of 2026-12-03 the local `outputs/{corridor_study,demo_audit,spatial_inference}` are a local
  rebuild of the Dec 2 archive (`outputs/dec2_rebuild`); its `hist_gbdt__history` differs from the
  published one in the 3rd-4th decimal, so `optimized_ml` decisions fail the `results/stage_b` check
  except at 100%. The Nov 30 originals are in `outputs/_nov30_backup/`. To install the published
  model: copy it to `outputs/corridor_study/selected_model.joblib`, re-run `scheduling_decision`
  and `corridor_map_export` (with `--policy-comparison results/stage_b/policy_comparison.csv`).
- `/predict/schedule` derives hour/day/weekend from `decision_at` (or the server clock) in Beirut
  time and returns 422 on contradicting caller fields.
- Raw collection data lives only on `origin/data-collection` (an orphan branch), not on
  `main`; reproduction scripts pin a specific commit SHA.
- Replay/offline evaluation is explicitly *not* live closed-loop polling — see the
  "Responsible ML, Limitations" section of `README.md`.
- `docs/` contains many historical planning docs (`BACKLOG.md`, `LEGACY_WORKFLOWS.md`,
  `PILOT_REVIEW_STEPS.md`, etc.); `docs/README.md` is the index — prefer it over
  guessing which guide is current.
