# Presentation Handoff Kit — EECE 490 Beirut Traffic Sensing Capstone

> **November 28 archive.** Use the [November 30 report](../docs/project_report.pdf) and [corrected Stage B and C figures](../results/README.md) in the defense. This kit preserves the earlier slide structure and handoff.

**Team:** Alex Chbib, Sarmad Osman, Raymond Masri, Ricardo Ghossoub  
**Course:** EECE 490 — Fall 2026/27 (American University of Beirut)  
**Target Deck:** 9 Core Slides (~5 minutes) + 5 Backup Q&A Slides

Everything you need to design the final slide deck today is inside this folder. Slides and figures are split into **`LOCKED`** (ready for final polish now) and **`UPDATE_DEC1_2`** (same layout/charts, we will just hand you updated numbers and 4 refreshed PNGs once the full 7-day freeze finishes Dec 1–2).

---

## Folder Contents

- `START_HERE.md` — this quick guide.
- `01_SLIDE_DECK_BLUEPRINT.md` — exact slide-by-slide outline, talking points, and copy-ready comparison tables for Slides 1–9 + Backup A–E.
- `02_FULL_REPORT_AND_QA_GUIDE.pdf` — full 12-page technical report (check **Section 8** if you want plain-English explanations of every model, metric, formula, and Q&A point).

### `figures_LOCKED/` (Safe to finalize formatting now)
- `Slide1_beirut_corridors_map.png` &rarr; **Slide 1** hero graphic (`61` Beirut corridors on `27,695`-edge OSM road graph).
- `Slide3_mapbox_vs_google_validation.png` &rarr; **Slide 3** external check (Mapbox vs. simultaneous Google Maps, `r = 0.9860` matched, `2.3 s` gap; Mapbox slower/more conservative by `6.14 km/h` matched).
- `Slide4_stageA_coverage_by_budget.png` &rarr; **Slide 4** Stage A weighted coverage & arterial recall vs. baselines (`5–61` calls).
- `BackupB_stageA_efficiency_by_budget.png` &rarr; **Backup Slide B** Stage A km/call & redundancy curves.

### `figures_UPDATE_DEC1_2/` (Place in template now; swap image files Dec 1–2)
- `Slide5_stageB_budget_tradeoff.png` &rarr; **Slide 5** Stage B outdated-state vs. quota curve (`10%–100%` budgets).
- `Slide6_7_stageC_spatial_inference.png` &rarr; **Slide 6 & Slide 7** Stage C zero-shot LSO, distance decay (`750 m` cutoff), and Ridge virtual sensors (`R^2 = 0.805`).
- `BackupC_stageB_learning_curve.png` &rarr; **Backup Slide C** Stage B `1`-day vs. `2`-day training curve.
- `BackupC_stageB_model_calibration.png` &rarr; **Backup Slide C** Stage B reliability/calibration diagram.

### `tables_csv/` (Raw numbers if you prefer native PowerPoint/Figma charts)
- `google_vs_mapbox_corridors.csv`
- `stageB_model_comparison.csv`
- `stageB_policy_comparison.csv`
- `stageB_learning_curve.csv`
- `stageC_distance_decay.csv`
- `stageC_density_ablation.csv`

---

## One Screenshot Needed for Slide 8
Open `outputs/beirut_corridor_map/index.html` locally in Chrome/Edge, zoom onto central Beirut, toggle on the dashed Stage C inferred arterials, and drop 1–2 clean screenshots onto **Slide 8 (Live System, FastAPI & Responsible ML)**.

## Quick Cheat-Sheet of Headline Numbers (`Nov 28` Freeze)
- **Live Automation (`cron-job.org` &rarr; GitHub Actions):** Runs **26 times/day** (`1,586 calls/day`) indefinitely at **`$0/month`** (`47.6%` of Mapbox's `100k` free monthly quota full-fleet; **`16.7%`** under Stage B `35%` of the real `1,586/d` schedule = `~366` corridors capacity).
- **Mapbox Data Credibility + Google Check:** Official Mapbox Traffic covers `45,000+` apps (`700M+` MAUs, `300M+` miles/day; Snapchat, Strava, Instacart, BMW, Toyota); verified locally in Beirut against Google Maps (`r = 0.9860` matched, `2.3 s` gap, `$0.0020`; Mapbox slower/conservative across all `10` corridors).
- **Stage A:** **`407.29 km`** weighted coverage, `65.63%` arterial recall, **`19.83%`** overlap (`6.68 km/call` vs. `0.12` naive / `5.15` random).
- **Stage B:** `HistGBDT` cuts Val Brier `0.2422 -> 0.1433` (Test `0.1679`). Crosses `25%` outdated SLA at `~376/d` (`~19%` fewer calls than `oldest_first`/`historical_change`, `~38%` fewer than `peak_hour`, virtually tied with `optimized_fixed` `~373/d`), with **`18.7%` faster mean detection delay** (`35.2` vs. `43.3 min` at `35%` replay).
- **Stage C:** Zero-shot residual GBDT **`R^2 = 0.495`** (`4.01 km/h` MAE inside `750 m`); Ridge virtual sensors **`R^2 = 0.805`** (`2.60 km/h` MAE, `99.2%` `+/-1` class accuracy) after turning spines off for 3 full days.
