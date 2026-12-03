# Reproducible benchmark evidence

The [technical audit and reproduction record](../docs/SUBMISSION_REVIEW.md) documents the implemented verification checks, native and Docker rerun agreement, physical-road overlap handling, API reliability tests, and system boundaries under the Application-Oriented ML System (Path A) rubric.

The December 2, 2026 freeze is Git commit `1003d900a5d03f786a4ff360489bf00a7ea14a2e` on `origin/data-collection`. The matching corridor configuration is `beirut-corridors-v1-dbc5b29f58d6` (`61` directed corridors, `433` legs, `508.05` planned km). The OpenStreetMap road graph fingerprint is `road-graph-d1cc397e0fd2d66355636eef9ff1abcc9506de92425c70382da7b04f3af53cdf` (`27,695` directed edges across `3,485.11` directed km, including `511.95` km of arterial classes and links). Evaluation ran on Python `3.13` using the pinned dependency versions in [requirements-demo.txt](../requirements-demo.txt).

The CSV, JSON, Markdown, and PNG files under `results/` hold aggregate experimental evidence only. Raw provider exports, per-leg audit rows and intermediate files are generated locally under `outputs/` (outside Git) from an authorized copy of the pinned archive. The one exception is the final Stage B model, committed on purpose in `models/selected_model.joblib` (sha256 in `models/selected_model.json`), with the served map and sweep picker built from it in `serving/`. Reproducing the benchmarks locally makes zero live Mapbox requests.

| Stage | Experiment settings and verified evidence |
|---|---|
| A (Where to query) | [Report](stage_a/report.md), [per-seed table](stage_a/coverage_by_budget.csv), [coverage plot](stage_a/coverage_by_budget.png), and [efficiency plot](stage_a/efficiency_by_budget.png). Static OSM graph experiment (`400` candidate O-D pairs per pool, seeds `11, 22, 33, 44, 55`, budgets `1, 5, 10, 20, 30, 40, 80` calls, `3.5-16` km path filter). At `30` calls, greedy covers `264.47 km` on the curated pool vs. `228.56 km` random (`314.29 km` vs. `194.63 km` on generated uniform waypoint routes; `3.57 km` single-edge). |
| B (When to refresh) | [Summary](stage_b/STUDY_SUMMARY.md), [report JSON](stage_b/report.json), [model comparison](stage_b/model_comparison.csv), [calibration bins](stage_b/calibration_bins.csv), [policy comparison](stage_b/policy_comparison.csv), [budget plot](stage_b/budget_tradeoff.png), and [calibration plot](stage_b/model_calibration.png). Model seed `42`, random-rotation seeds `42-46`. Chronological local-date split across all `9` days: Train `Nov 24-28` (`5` days, `169,065` examples), Val `Nov 29-30` (`2` days incl. Mon Nov 30 rain, `82,118` examples), Test `Dec 1-2` (`2` complete `26`-sweep weekdays, `81,891` examples / `3,172` full polling opportunities / `4,201` reference changes). |
| C (What to infer) | [Summary](stage_c/SPATIAL_INFERENCE_SUMMARY.md), [report JSON](stage_c/report.json), [zero-shot LSO models](stage_c/model_comparison.csv), [virtual sensor comparison](stage_c/virtual_sensor_comparison.csv), [distance decay](stage_c/distance_decay.csv), [density ablation](stage_c/density_ablation.csv), and [comparison plot](stage_c/spatial_inference_comparison.png). Five held-out spine folds (`267-297` source legs per fold after excluding shared directed edges). Virtual-sensor calibration `Nov 24-25` (`33` sweeps) and future retirement test `Nov 26-Dec 2` (`182` sweeps, `71,771` obs). Operational API `midpoint_top3` (`750 m`) evaluated on `84,104` eligible readings against a matched `citywide_mean` baseline. |
| Coupled cache | [Design JSON](combined/design.json), [budget table](combined/budget.csv), [matched budget table](combined/matched_budget.csv), [daily breakdown](combined/days.csv), [estimators table](combined/estimators.csv), [sector quality](combined/sector_quality.csv), [35% spine table](combined/spines_35.csv), [unlimited age table](combined/unlimited_age.csv), and [tradeoff plot](combined/cache_tradeoff.png), plus the strict non-overlapping [joint stress test](combined/joint/budget.csv). |

## Pinned archive counts (`1003d900`)

The Dec 2 freeze spans `215` compatible Mapbox sweeps across `Nov 24` (`7` partial-day sweeps) and `Nov 25 - Dec 2` (`8` complete `26`-sweep days):

- **Total leg readings:** `93,095` positive-duration records (`2,813` eligible held-out readings in the paired combined test: `1,408` on dry `Dec 1` and `1,405` on rainy `Dec 2`).
- **Automated geometry audit (`outputs/demo_audit/routes.csv`):** `84,787` `usable` (`91.08%`), `5,970` `diverted` (`6.41%`), and `2,338` `uncertain` (`2.51%`; `8,308` total excluded before training and inference).
- **Weather (`weather.csv`):** `12` sweeps with `rain_condition > 0` (`3` on Monday `Nov 30` in validation and `9` on Wednesday `Dec 2` in held-out testing).
- **Stage B dataset:** `333,074` state-transition examples from `84,379` clean target states (`169,065` train / `82,118` val / `81,891` test).

## Reproduce locally (zero live API calls)

```sh
python -m pip install -r requirements-demo.txt
git fetch origin data-collection
python -m traffic_sensing.spatial_coverage_benchmark --output outputs/spatial_coverage_benchmark
python -m traffic_sensing.prepare_demo --git-ref 1003d900a5d03f786a4ff360489bf00a7ea14a2e --output outputs
python -m traffic_sensing.combined_study --route-audit outputs/demo_audit/routes.csv --output outputs/combined
python -m traffic_sensing.combined_study --route-audit outputs/demo_audit/routes.csv --output outputs/combined/joint --joint
```

If using an authorized offline archive directory containing `observations.csv`, `weather.csv`, `runs.jsonl`, and `raw/`, pass `--data-dir /path/to/archive`. For the containerized end-to-end runtime serving FastAPI (`/docs`, `/predict/*`) and the interactive map UI (`/map/`), run:

```sh
sh scripts/run_demo.sh
```

## Independent checks on the Dec 2 freeze

| Independent check | Verified result on `1003d900` |
|---|---|
| Stage B model selection | `hist_gbdt__history` (`13` features) achieves Val Brier `0.13218` (PR-AUC `0.7942`) and Test Brier `0.13918` (PR-AUC `0.8468`, Test log loss `0.43497`) vs. `constant_prior` Test Brier `0.24136` (PR-AUC `0.4010`). `hist_gbdt__weather` (`0.13217`, 17 features) is not selected: the parsimony rule keeps the simplest candidate within `max(0.002, 0.00623)` of the best validation Brier, where `0.00623` is the daily standard error of the best candidate (`hist_gbdt__weather` itself); `0.00573` is the selected model's own daily standard error. |
| Stage B `35%` replay (`1,110` of `3,172` calls; `555/day`, `16.7%` of `100k` free tier) | `optimized_ml` achieves `20.98%` outdated, `13.09 s` ETA MAE, `31.1 min` mean detection delay, and `55.03%` detection within `60 min` vs. `optimized_fixed` (`21.45%` / `13.96 s` / `34.0 min` / `54.94%`), `peak_hour` (`31.80%` / `18.96 s`), and `historical_change` (`27.08%` / `19.41 s`). |
| Stage C zero-shot LSO (`84,787` obs) | `spatial_gbdt` achieves `0.4533` delay-ratio MAE (`R^2 = 0.4679`, `5.27 km/h` MAE, `96.6%` tier `+-1`, `0.922` congested F1) vs. `graph_idw` (`0.5406`, `6.22 km/h`) and `citywide_mean` (`0.6089`, `6.95 km/h`). |
| Stage C virtual sensors (`71,771` future obs) | `calibrated_virtual_sensor_ridge` reaches `R^2 = 0.8584` (`0.2138` ratio MAE, `2.60 km/h` speed MAE, `99.65%` `+-1`, `0.953` F1) vs. `calibrated_time_only` (`R^2 = 0.6903`, `3.72 km/h`) after `7`-day spine retirement. |
| API `midpoint_top3` (`750 m` live check) | Answers `66,127 / 84,104` eligible readings (`78.63%`) at `7.22 km/h` MAE (`0.6051` ratio MAE) vs. matched `citywide_mean` `6.92 km/h` (`0.5828`). |
| Coupled cache `35%` (`1,640` calls across 3 folds) | `optimized_fixed` answers `470 / 2,813` (`83.29%` unknown, `10.34 km/h`); `optimized_ml` answers `391 / 2,813` (`86.10%` unknown, `8.72 km/h`); on `255` matched cases, `optimized_fixed` `8.90`, `optimized_ml` `8.95`, full polling `8.69 km/h`. |
| Joint stress test (`4` non-overlapping corridors, `52` sweeps) | Sparse 4-corridor pool gives `208` calls at `100%` (`104/2,813` answered, `96.30%` unknown). On all `2,813` target cases, global `spatial_gbdt` answers `100%` (`8.51 km/h`) while abstaining `midpoint_top3` answers `104` (`8.10 km/h`; `6.94 km/h` on `52` graph-neighbor common samples). |

Compare generated outputs with [Stage B report](stage_b/report.json), [Stage C report](stage_c/report.json), [coupled design](combined/design.json), [coupled budget](combined/budget.csv), and [joint stress test](combined/joint/budget.csv). The [final report](../docs/project_report.pdf) and [slide blueprint](../docs/SLIDE_DECK_BLUEPRINT.md) consume these verified Dec 2 numbers.
