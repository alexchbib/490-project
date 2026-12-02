# Presentation Handoff Kit — EECE 490 Beirut Traffic Sensing Capstone (Dec 2 Final)

**Framing:** **Path A — Application-Oriented ML System** ("A budget-constrained traffic monitoring system that optimizes where and when to query, safely infers conditions on supported unmonitored arteries, and visualizes results in an interactive Beirut map").
**Team:** Alex Chbib · Sarmad Osman · Raymond Masri · Ricardo Ghossoub (EECE 490, AUB Fall 2026/27)
**Verified Freeze:** **December 2, 2026** (`origin/data-collection` SHA `1003d900a5d03f786a4ff360489bf00a7ea14a2e`, `215` sweeps, `93,095` leg rows across `9` local days, `12` rainy sweeps).

---

## Folder Contents

- `START_HERE.md` — this quick guide.
- `01_SLIDE_DECK_BLUEPRINT.md` — exact slide-by-slide outline, talking points, live demo script, and copy-ready Dec 2 comparison tables (Slides 1–9 + Backup A–D).
- `02_FULL_REPORT_AND_QA_GUIDE.pdf` — final 4-page technical report compiled from `docs/project_report.html`.

### `figures_LOCKED/` (Static Graph & External Validation)
- `Slide1_beirut_corridors_map.png` — Slide 1 hero (`61` Beirut corridors on `27,695`-edge OSM road graph).
- `Slide3_mapbox_vs_google_validation.png` — Slide 3 Google Maps cross-check (`r = 0.9860` matched, `2.3 s` gap, `$0.0020`).
- `Slide4_stageA_coverage_by_budget.png` — Slide 4 Stage A weighted coverage & arterial recall (`5` seeds).
- `BackupB_stageA_efficiency_by_budget.png` — Backup B Stage A km/call & redundancy curves.

### `figures_UPDATE_DEC1_2/` (Refreshed Dec 2 Figures)
- `Slide5_stageB_budget_tradeoff.png` — Slide 5 Stage B outdated state & ETA MAE across `10%–100%` replay budgets.
- `Slide6_7_stageC_spatial_inference.png` — Slides 6 & 7 Stage C zero-shot LSO, distance decay (`750 m`), and 7-day retired virtual sensors.
- `BackupC_stageB_model_calibration.png` — Backup C Stage B reliability calibration plot across 5 quintiles.
- `BackupD_combined_cache_tradeoff.png` — Backup A coupled Stage B + Stage C cache tradeoff.

### `tables_csv/` (Final Dec 2 CSV Tables)
- `google_vs_mapbox_corridors.csv` (locked external check)
- `stageB_model_comparison.csv`
- `stageB_policy_comparison.csv`
- `stageC_distance_decay.csv`
- `stageC_density_ablation.csv`
- `stageC_virtual_sensor_comparison.csv`
- `combined_budget.csv`

---

## Live System Demo Screenshots (`Slide 8`)
Open `outputs/beirut_corridor_map/index.html` (or `http://127.0.0.1:8000/map/` via `sh scripts/run_demo.sh`):
1. Show the **Monitoring Control Panel** set to `35%` budget comparing `optimized_ml` (`20.98%` outdated, `13.09 s` MAE, `16,650/30d` = `16.7%` of free tier) vs. `optimized_fixed` / `peak_hour`.
2. Toggle Stage C inferred arterials (`+403.58 km` within `750 m`) and click the map to demonstrate a live `POST /predict/spatial` call returning `INFERRED` vs. `UNSUPPORTED_LOCAL_STREET`.

## Quick Cheat-Sheet of Verified Dec 2 Headline Numbers
- **Archive (`1003d900`):** `215` sweeps, `93,095` rows (`84,787` usable `91.08%`, `5,970` diverted `6.41%`, `2,338` uncertain `2.51%`; `12` rainy sweeps).
- **Stage A (`30` calls):** `264.47 km` curated greedy (`314.29 km` generated) vs. `228.56 km` random / `3.57 km` single-edge.
- **Stage B (`hist_gbdt__history`):** Test Brier `0.13918`, Test PR-AUC `0.8468`. `@ 35%` replay (`555/day`, `16.7%` free tier): `20.98%` outdated, `13.09 s` MAE, `31.1 min` mean delay.
- **Stage C:** Zero-shot LSO `spatial_gbdt` `R^2 = 0.4679` (`5.27 km/h` MAE, `96.6%` `+/-1`-tier); 7-day retired virtual sensor Ridge **`R^2 = 0.8584`** (`2.60 km/h` MAE, `99.65%` `+/-1`-tier).
