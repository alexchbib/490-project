# Documentation

Run all command examples from the repository root. Start with the [main README](../README.md).

The [November 30 report](project_report.pdf) and [benchmark evidence](../results/README.md) describe the current 61-corridor Mapbox experiments and offline demo. The guides below also cover earlier collectors and training workflows.

## Current workflow

Start with the [pinned reproduction commands](../results/README.md) for the submitted corridor experiments, combined replay and demo. The [section-aware ML study](RUN_REAL_ML_STUDY.md) documents the earlier collection and replay workflow.

| Need | Guide |
| --- | --- |
| Original monitoring graph, road-section matching and reviews | [MONITORING_SECTIONS.md](MONITORING_SECTIONS.md) |
| Geographic boundary and regional collection | [REGION_PLAN.md](REGION_PLAN.md) |
| Traffic/weather provider inputs and saved captures | [APIFY_INTEGRATION.md](APIFY_INTEGRATION.md) |
| Repeated reference collection | [REFERENCE_COLLECTION.md](REFERENCE_COLLECTION.md) |
| Historical Khalde–Dbayeh traffic and weather | [HISTORICAL_DATA.md](HISTORICAL_DATA.md) |
| Local traffic and review maps | [Viewer instructions](../map_viewer/README.md) |
| Source, collection and availability timestamps | [OBSERVATION_TIMES.md](OBSERVATION_TIMES.md) |
| Cost reconciliation and monitoring quality | [COST_AND_QUALITY.md](COST_AND_QUALITY.md) |

## Corridor benchmark from saved Mapbox sweeps

From the checkout that contains `traffic_sensing/corridor_study.py`, pin the collection
revision so the audit and study use the same input:

```bash
data_ref=47e2aff6063b3d39de8fa21381a0cc8449d371c4
python3 -m traffic_sensing.corridor_audit --git-ref "$data_ref" \
  --output outputs/corridor_audit/routes.csv
python3 -m traffic_sensing.corridor_study --git-ref "$data_ref" \
  --route-audit outputs/corridor_audit/routes.csv --output outputs/corridor_study
```

Both commands run offline. You can use `--data-dir` with a local copy containing
`observations.csv`, `weather.csv`, `runs.jsonl` and `raw/`. Use the same `--config` for
both commands. The audit uses ordered provider checkpoints, overlap within 25 m in both
directions and forward progress along the configured path. Review borderline cases and
nearby parallel roads before interpreting the match as confirmed. The CSV reports
geometry status per leg. The study also applies its distance checks and uses only one
configuration and provider. Omit `--route-audit` for a distance-only exploratory run.

The replay charges a simulated request at selection and delivers the saved reading at
its availability time. Each policy gets the same allowance per observed Beirut day.
The peak-hour baseline assigns higher weight to 07:00–10:00 and 16:00–19:30 local time.
The historical-change baseline uses training-only ETA change rates in 4-hour Beirut
bands to weight the oldest-first priorities. A band needs at least four eligible
pairs spanning at least two dates. Other bands use ordinary oldest-first.
The outputs include calls per observed day, stale or unknown coverage, ETA error and
reference support. Coverage is relative to the configured corridor legs with usable
reference samples, with a separate support fraction for the full configured leg set.
It uses sampled provider ETAs held between sweeps and treats last-sweep and long-gap
durations as estimates. Pin fresh chronological test dates for the final benchmark.
To mark quality targets on the plots and report the lowest *tested* request count
meeting both targets, set both `--max-outdated-rate` (fraction from 0 to 1) and
`--max-eta-mae-sec` (seconds). Set those targets before looking at the test results.

## Graph selection and experiments

- [Graph loading and audit](GRAPH_FOUNDATION.md)
- [A→B candidate generation](ROUTE_CANDIDATES.md)
- [Shared acquisition optimization](ROUTE_OPTIMIZATION.md)
- [Route-backed tile acquisition](ROUTE_ACQUISITION.md)
- [Optional candidate expansion](ROUTE_EXPANSION.md)
- [Directed matching and review](GRAPH_MATCHING.md): use section mode for the current scraper.
- [Directed replay](GRAPH_REPLAY.md) and [course experiment plan](COURSE_EXPERIMENT_PLAN.md):
  existing demos use explicitly synthetic traffic; section exports still need event conversion.
- [Compact features](FEATURE_DESIGN.md)
- [Literature and product review](LITERATURE_AND_PRODUCT_REVIEW.md): dated research notes, not live product guarantees.

## Simplification and historical material

- [Simplification review](SIMPLIFICATION_REVIEW.md): concrete removal/defer candidates and dependencies.
- [Previous README/workflows](LEGACY_WORKFLOWS.md): preserves the earlier toy and geometry-hash commands.
- [Original real-data/official Routes integration guide](REAL_DATA_GUIDE.md): optional transport path.
- [Earlier pilot review](PILOT_REVIEW_STEPS.md): preserved Khalde diagnostic, superseded by section matching.
- [Backlog](BACKLOG.md) and [optimization roadmap](OPTIMIZATION_ROADMAP.md): historical planning records.

Older reports can refer to previous boundaries, graphs and synthetic experiments. They do not
replace the current configuration or demonstrate present road coverage. Old graph IDs, model
artifacts and reviews should not be reused across incompatible versions.
