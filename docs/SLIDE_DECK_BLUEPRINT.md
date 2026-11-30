# Slide Deck Blueprint — EECE 490 Beirut Traffic Sensing Capstone

> **November 28 draft.** The [November 30 report](project_report.pdf) and [verified evidence](../results/README.md) supersede the preliminary Stage B and C figures below. Use the corrected figures for the defense.

**Authors:** Alex Chbib, Sarmad Osman, Raymond Masri, Ricardo Ghossoub  
**Course:** EECE 490 — Fall 2026/27 (American University of Beirut)  
**Target Length:** 9 Core Slides (~5 minutes total, ~30–35 s per slide) + 5 Q&A Backup Slides  
**Data Freeze Status:** Numbers below reflect the live collection snapshot through **Nov 28, 2026 (13:07 Beirut)** (`98` snapshots, `42,434` rows, `61` corridors / `433` directed legs).

Each slide is marked `[LOCKED — FINAL]` (architecture, methodology, Stage A, live automation, external validation, deployed stack) or `[UPDATE DEC 1–2]` (7-day counts, Stage B learning curve, Stage C metrics).

---

## What to Send Your Friend Today

1. `docs/SLIDE_DECK_BLUEPRINT.md` (this file — exact slide-by-slide structure & comparison tables)
2. `docs/project_report.pdf` (includes **Section 8**, our full technical & Q&A handbook explaining every equation, model, and defense answer)
3. All 8 PNG figures (keep `[LOCKED]` vs `[UPDATE DEC 1–2]` tags on filenames in the slide template):
   - `outputs/beirut_corridors/corridors_map.png` `[LOCKED]`
   - `outputs/spatial_coverage_benchmark/coverage_by_budget.png` `[LOCKED]`
   - `outputs/spatial_coverage_benchmark/efficiency_by_budget.png` `[LOCKED]`
   - `outputs/external_validation/mapbox_vs_google_validation.png` `[LOCKED]`
   - `outputs/corridor_study_nov28/model_calibration.png` `[UPDATE DEC 1–2]`
   - `outputs/corridor_study_nov28/budget_tradeoff.png` `[UPDATE DEC 1–2]`
   - `outputs/corridor_study_nov28/learning_curve.png` `[UPDATE DEC 1–2]`
   - `outputs/spatial_inference/spatial_inference_comparison.png` `[UPDATE DEC 1–2]`
4. Live UI screenshots from `outputs/beirut_corridor_map/index.html` (corridors + Stage C inferred arterials toggled on).

---

## Core Deck (9 Slides — ~5 Minutes)

### Slide 1 — Title & Team `[LOCKED — FINAL]` (~15 s)
- **Title:** City-Scale Traffic Sensing Under Hard API Budgets: Live Automation, Spatial Selection, Adaptive Polling, and Graph Inference in Beirut
- **Authors:** Alex Chbib, Sarmad Osman, Raymond Masri, Ricardo Ghossoub | EECE 490 Capstone, AUB | Fall 2026/27
- **Visual:** Clean hero crop of `outputs/beirut_corridors/corridors_map.png`.

### Slide 2 — The Problem: Zero Public Sensors & Hard API Quotas `[LOCKED — FINAL]` (~30 s)
- **Why Beirut is hard:** Unlike Los Angeles (`METR-LA`) or California (`PeMS`), Beirut has zero public inductive loops or municipal live traffic feeds.
- **The naive API trap:** Polling individual road edges one by one (`7.45 km` across `61` calls, `0.12 km/call`) or scanning all `27,695` directed edges burns through free quotas in hours.
- **Core question:** Can an automated pipeline run continuously at **`$0/month` indefinitely** while turning scarce API calls into citywide speed observability?

### Slide 3 — Contribution 1: Live Automated `$0` Pipeline, Mapbox Verification & Google Cross-Check `[AUTOMATION & GOOGLE LOCKED / COUNTS UPDATE DEC 1–2]` (~40 s)
- **Live automated system running right now:**
  - `cron-job.org` triggers `.github/workflows/collect_beirut_corridors.yml` **26 times/day** (every 30 min in peaks, hourly daytime, 3 overnight anchors), pushing snapshots automatically to `data-collection` in `1.44 s` median capture with `0` failed rows and zero paid servers.
  - **Exact `$0/month` indefinite runway (consistent `26`-run/day base = `1,586 calls/day`):** Mapbox gives `100,000` free requests/month (`1` corridor up to `25` waypoints = `1` request). Full unthrottled fleet (`26 × 61 = 1,586/day`) = **`47,580/month` (`47.6%` of free tier — runs 365 days/yr at `$0` once `--max-monthly-requests` guardrail is raised `30k -> 50k`)**. Running Stage B at `35%` of that full daily schedule (`555.1/day`) = **`16,653/month` (`16.7%` of free tier — scales to ~`366` corridors indefinitely at `$0/month`)**. *(Offline Fri+half-Sat replay averaged `1,189.5/day` only because Saturday ended at `13:07`.)*
- **Verified Mapbox telemetry specs:** Official Mapbox Traffic Data comes from **over `45,000` iOS/Android apps**, **`700M+` MAUs**, **`400B+` updates/mo**, and **`300M+` driving miles/day** (verified customers: **Snapchat, Strava, Instacart, BMW, Toyota**). Not larger than `METR-LA`; our value is audited provenance (`91.06%` usable, `6.43%` detours excluded, `>95%` `03:00 AM` calibrated).
- **Live Google Maps Check (`2.3 s` gap, `$0.0020`, `[LOCKED]`):** `r = 0.9764` (`10` corridors), **`r = 0.9860`** (`8` route-matched corridors). Mapbox is consistently **slower / more conservative** than Google across all `10` corridors (by `6.14 km/h` matched, plus turn shifts on `Mazraa +45%`).
- **Visual:** `outputs/external_validation/mapbox_vs_google_validation.png`.

### Slide 4 — Contribution 2: Stage A — Selecting What to Measure `[LOCKED — FINAL]` (~35 s)
- **Submodular greedy packing:** Chains up to `25` waypoints (`5–7` typical, `83.3 m` median junction clearance) into weighted arterials.

| Strategy (`61` API Calls) | Unique Weighted km | Arterial Recall | Redundancy | Why |
| :--- | :---: | :---: | :---: | :--- |
| Naive edge-by-edge | `7.45 km` | `0.21%` | `~0%` | Spends `1` call on a `120 m` block |
| Random uniform O-D | `313.90 km` | `44.43%` | `44.59%` | Repeatedly overlaps central streets |
| Greedy uniform + waypoints | `461.52 km` | `66.57%` | `34.80%` | Max raw km including quiet low-probe alleys |
| **Production (`61` audited corridors)** | **`407.29 km`** | **`65.63%`** | **`19.83%`** | **Pruned `9` low-probe routes; lowest overlap (`6.68 km/call`)** |

- **Visual:** `outputs/spatial_coverage_benchmark/coverage_by_budget.png` (`5/5` seeds beaten).

### Slide 5 — Contribution 3: Stage B — Adaptive Polling & Baseline Comparisons `[UPDATE DEC 1–2]` (~40 s)
- **Strict chronological split (`148,509` examples):** Train Tue–Wed, Val Thu, Test Fri–Sat (`61,508` rows, `39.11%` positive state shift).
- **Models (`Val Brier`):** `constant_prior` (`0.2422`) -> `logistic__history` (`0.2079`) -> `random_forest__history` (`0.1648`) -> **`hist_gbdt__history` (`0.1433` Val Brier / `0.8419` PR-AUC, Test Brier `0.1679`)**. Weather dropped (`0.14328`, `0` rain snapshots).

| Policy @ `35%` Replay (`416.5/d` avg) | Outdated Rate | ETA MAE (s) | Mean Detection Delay | Interpolated `25%` Crossing |
| :--- | :---: | :---: | :---: | :--- |
| `peak_hour` / `oldest_first` / `hist_change` | `33.6%` / `27.9%` / `27.7%` | `18.6` / `17.1` / `16.7 s` | `59.2–61.7 min` | `~603` / `~466` / `~461` calls/d |
| `random_fixed` / `optimized_fixed` | `23.3%` / **`21.3%`** | `12.7` / `12.6 s` | `44.4` / `43.3 min` | `---` / `~373` calls/d |
| **`optimized_ml` (`HistGBDT`)** | **`21.5%`** | **`12.5 s`** | **`35.2 min`** | **`~376` calls/d (`18.7%` faster detection; `~19%` / `~38%` fewer calls)** |
| `hindsight_oracle` (upper bound) | `16.2%` | `10.5 s` | `30.8 min` | Future-knowledge ceiling |

- **Visual:** `outputs/corridor_study_nov28/budget_tradeoff.png`.

### Slide 6 — Contribution 4A: Stage C Zero-Shot Graph Inference `[UPDATE DEC 1–2]` (~35 s)
- **5-Fold Leave-Spines-Out CV (`38,642` usable rows, `46` spines):**

| Zero-Shot Method | Ratio MAE | `R^2` | Speed MAE | `+/-1` Class | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `citywide_mean` (non-graph) | `0.2972` | `0.2922` | `4.77 km/h` | `93.1%` | `0.744` |
| `graph_idw` (directed graph) | `0.2649` | `0.4056` | `4.27 km/h` | `93.9%` | `0.774` |
| **`spatial_gbdt` (Residual Graph ML)** | **`0.2461`** | **`0.4948`** | **`4.01 km/h`** | **`95.7%`** | **`0.787`** |

- **Key fix:** Fitting residual over `graph_idw` fixed far-field (`>1500 m`) collapse (`0.3194 -> 0.2376`) and verified our **`750 m` live radius** (`3,249` arterial segments = `403.58 km`).
- **Visual:** `outputs/spatial_inference/spatial_inference_comparison.png`.

### Slide 7 — Contribution 4B: Stage C Virtual Sensors (Retiring Spines Offline) `[UPDATE DEC 1–2]` (~30 s)
- **3-Day Retirement Test (calibrated Tue–Wed, target spines OFF Thu–Sat, `25,626` obs):**
  - `zero_shot_citywide`: `R^2 = 0.3181`, `4.66 km/h` MAE
  - `calibrated_time_only`: `R^2 = 0.6055`, `3.63 km/h` MAE (weekday profile degrades when Saturday hits)
  - `calibrated_sensors_only_ridge`: `R^2 = 0.7873`, `2.73 km/h` MAE, `99.2%` `+/-1` class
  - **`calibrated_virtual_sensor_ridge`**: **`R^2 = 0.8047`**, **`2.60 km/h` MAE**, **`99.2%` `+/-1` class**, `0.893` F1.

### Slide 8 — Deployed Dockerized API, Live Map UI & Responsible ML `[LOCKED — FINAL]` (~25 s)
- **FastAPI Container (`traffic_sensing/api.py`, `Dockerfile`, `docker-compose.yml`):**
  - `GET /health`, `GET /model/info`, `GET /corridors`
  - `POST /predict/refresh`, `POST /predict/schedule`
  - `POST /predict/spatial` (safety guards: rejects non-arterials as `UNSUPPORTED_LOCAL_STREET` and queries beyond `750 m` as `OUTSIDE_VALIDATED_RADIUS`, returning top-3 `contributing_legs` when `INFERRED`)
  - Static `/map/` serving interactive `outputs/beirut_corridor_map/index.html` (`14/14` unit tests pass).
- **Responsible ML:** Zero PII; East/West/North/South/Suburban Beirut geographic equity; explicit disclosure of excluded detours (`6.43%`), conservative Mapbox speed gap (`-6.14 km/h` matched vs. Google), and `0` rainy snapshots.

### Slide 9 — Conclusion & Dec 1–2 Freeze Plan `[LOCKED + DEC 1–2 TAG]` (~20 s)
- **4 Contributions in one sentence:** Automated indefinite `$0/month` capture (`47.6%` full / `16.7%` Stage B on real daily base) + `407.29 km` low-overlap submodular corridors + `18.7%` faster change detection & `~19%–38%` fewer calls than heuristics + `R^2 = 0.805` virtual sensors.

---

## Q&A Backup Slides (Study Section 8 of `docs/project_report.pdf` for Full Answers)

- **Backup A:** Live Automation & Exact `$0/month` Indefinite Runway Math + Verified Mapbox Telemetry (`45,000+` apps, `700M+` MAUs, `300M+` mi/day; Snapchat, Strava, Instacart, BMW, Toyota) + Honest `METR-LA` vs. Beirut scoping.
- **Backup B:** Stage A Efficiency & Stage C Spine Density Curves (`efficiency_by_budget.png` + `density_ablation.csv`).
- **Backup C:** Stage B Calibration & Learning Curve (`model_calibration.png` + `learning_curve.png`).
- **Backup D:** Full 10-Corridor Google Maps Audit (`c03` `15.3` vs `19.8`, `c08` Mazraa `+45%` route switch, Mapbox slower/conservative across `10/10` corridors).
- **Backup E:** Complete FastAPI Schema & Team Contribution Split (`Alex Chbib`, `Sarmad Osman`, `Raymond Masri`, `Ricardo Ghossoub`).
