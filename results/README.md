# Reproducible benchmark evidence

The November 30, 2026 freeze is Git commit `47e2aff6063b3d39de8fa21381a0cc8449d371c4` on the team's collection history. The matching configuration is `beirut-corridors-v1-dbc5b29f58d6`. The OpenStreetMap graph version is `road-graph-d1cc397e0fd2d66355636eef9ff1abcc9506de92425c70382da7b04f3af53cdf`. The evaluation used Python 3.13.7 and the scientific dependency versions in [requirements-demo.txt](../requirements-demo.txt).

The tables and plots contain aggregate experimental evidence. Provider exports, per-leg audit rows, rendered snapshot feeds, and model binaries are generated locally from the archive. Access to that archive requires permission to use the underlying provider data. Reproducing the benchmarks from it makes zero provider requests.

| Stage | Experiment settings and evidence |
|---|---|
| A | [Report](stage_a/report.md), [per-seed table](stage_a/coverage_by_budget.csv) and [coverage plot](stage_a/coverage_by_budget.png). Static graph experiment, 400 candidate pairs per generated pool, seeds 11, 22, 33, 44 and 55, and budgets of 1, 5, 10, 20, 30, 40 and 80 calls. Generated paths use a 3.5–16 km length constraint. |
| B | [Report and split boundaries](stage_b/report.json), [model comparison](stage_b/model_comparison.csv), [policy comparison](stage_b/policy_comparison.csv), [budget plot](stage_b/budget_tradeoff.png), [probability diagnostics](stage_b/model_calibration.png). Model seed 42, random-rotation seeds 42–46. Training Nov 24–27, validation Nov 28, and test Nov 29–30 (partial final day). The 37 held-out sweeps offer 2,257 full polling opportunities. |
| C | [Report and estimator-specific accuracy](stage_c/report.json), [spatial comparison](stage_c/model_comparison.csv), [virtual sensor comparison](stage_c/virtual_sensor_comparison.csv), [distance bins](stage_c/distance_decay.csv), and [comparison plot](stage_c/spatial_inference_comparison.png). Five held-out spine folds share evaluation dates for the spatial experiment. Their source pools exclude all legs sharing a directed edge with any held-out leg, leaving 267–297 source legs per fold. Virtual sensor calibration uses Nov 24–25 and the future test uses Nov 26–30. Model seed 42 and sensor-density seeds 11, 22 and 33. Both evaluate clipped delay ratios in static graph units. The API benchmark reports abstention coverage and a citywide mean scored on the same answered samples. |

The pinned configuration contributes 148 Mapbox sweeps and 64,084 positive-duration leg readings. Geometry auditing accepted 58,400, flagged 4,076 as diverted and marked 1,608 uncertain. Stage B builds 227,527 examples at several cache ages from 57,992 unique targets after filtering. Stage C usable observations are the 58,400 geometry-checked readings. The virtual-sensor future test scores 45,384 observations.

## Reproduce

```sh
python -m pip install -r requirements-demo.txt
git fetch origin data-collection
python -m traffic_sensing.spatial_coverage_benchmark --output outputs/spatial_coverage_benchmark
python -m traffic_sensing.prepare_demo
```

The bundled command writes its audit, both studies and the map under `outputs/`. For an authorized local archive containing `observations.csv`, `weather.csv`, `runs.jsonl` and `raw/`, pass `--data-dir /path/to/archive`. Choose `--output` for a separate run directory.

For the container workflow, run from the repository root with Git, Docker Compose and access to the pinned archive:

```sh
sh scripts/run_demo.sh
```

The script generates the artifacts under `outputs/` and serves the API and map on `127.0.0.1:8000`.
