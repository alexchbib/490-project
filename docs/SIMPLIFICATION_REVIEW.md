# Simplification review

For the intro ML project, use one main path:

**saved traffic captures → original road sections → a small refresh classifier → shared-patch
selection → comparison with fixed and oldest-first schedules → one traffic map.**

The section-aware dataset conversion is now implemented in `section_dataset.py`; see
[the runnable study guide](RUN_REAL_ML_STUDY.md). Simplifying around that path is more
valuable than adding model types or more experiment variants. No working feature, capture,
model artifact or experiment result was deleted during this cleanup.

## Cleanup applied

- Moved the 20 technical documents from the repository root into `docs/`, with an index.
- Replaced the accumulated README with a current quick start and explicit implementation limits.
  Its original contents remain in `LEGACY_WORKFLOWS.md`.
- Corrected the active regional guide to the Dbayeh boundary and current sweep counts.
- Moved OSMnx, GeoPandas, Folium and PyArrow into optional `requirements-geo.txt`. Saved-graph
  processing and collection use the lighter `requirements.txt`. No installed packages were removed.
- Declared the directly imported Joblib dependency and removed six unused imports.
- Removed generated Python caches and OS metadata from the source directories.

## Candidates to remove or defer later

These are recommendations, not deletions performed by this change.

| Priority | Candidate | Simpler course-project choice | Dependency or reason to retain it for now |
| --- | --- | --- | --- |
| High | Separate toy simulator: `core.py`, `data.py`, `experiment.py` | Use the graph study as the one demonstration and comparison path. Archive the toy CLI when that path is accepted. | The toy modules have their own tests and explain earlier results; the graph study still uses a different observation contract from the new sections. |
| High | Parallel geometry-hash and graph ML workflows: `prepare_collected.py`, `train_collected.py`, `recommend_collected.py` versus `prepare_graph.py`/`train_graph.py` | Finish one section-based preparation/training path, then retire the geometry-hash recommendation CLI. | Graph training, model inference and the course study currently import shared utilities from `train_collected.py`; `audit_coverage.py` imports recommendation helpers. Extract those utilities before deleting modules. |
| High | Separate route-additive and shared-patch acquisition objectives | Make shared-patch cost the operational selector. Retain the additive method only as a documented comparison if needed. | `optimize_routes.py` also provides pool loading and helpers used by several current modules. Deleting that file would break shared-patch selection and acquisition. |
| Medium | Automatic route-pool expansion and many endpoint searches in `expand_routes.py` | Start with a small geographically distributed A→B pool. Expand only where measured coverage is inadequate. | Endpoint optimization is part of the project. Keep candidate generation and its coverage diagnostics; defer the expansion experiment. |
| Medium | Paid weather and separate history feature candidates before a useful core model exists | Train a small core model first. Add shared weather/history only as measured held-out ablations. | Neither extra features nor 13 inputs are inherently overfitting. Keep past-only joins and availability rules; collect supporting variation before adding expense and analysis. |
| Medium | Broad experiment matrices across every endpoint pool, policy, budget and feature set | Use fixed, oldest-first and learned timing at a few allowances; add one endpoint-selection baseline. | Cost-quality curves and held-out comparisons are central. Avoid repeating nearly identical studies just to generate more plots. |
| Medium | Several roadmap/backlog narratives as live sources of truth | After the next milestone, maintain one short current backlog. Keep other notes as historical records. | Existing design explanations and literature evidence are useful; documentation has been organized rather than erased. |
| Low | The original 1,100+ line graph builder's CSV, Parquet, GeoJSON and Folium export suite | Use the cached original-geometry builder and GraphML + sections GeoJSON + report for routine work. | The original builder can download fresh OSM coverage. Its richer exports are optional now; keep it available for that purpose. |
| Low | Folium graph preview plus traffic, review and study viewers | Use the Leaflet traffic map and a separate geometry-review tool; treat Folium/study import as optional diagnostics. | Spatial review is useful and current; do not remove the review viewer merely to reduce file count. |
| Low | Extra billing dimensions such as credits, component completeness and counterfactual policy allocations | For the course report, start with one row per provider run and reported/final cost, with uncertain totals clearly identified. | Keep total caps, reservations, run-ID deduplication and final-bill reconciliation. The cost code is modest and protects the actual research objective; detailed fields can remain unused. |

## Keep these even if they look complicated

- The road graph and optimized A→B endpoints: requested by the project and needed for corridor selection.
- Shared-patch deduplication: overlapping routes must not be charged independently in the objective.
- Original geometry, OSM provenance and separate routing/monitoring units.
- Unknown road support, partial coverage and unresolved parallel-road cases.
- Explicit source/request/collection/availability times. A recent download does not prove recent traffic.
- Spending caps, saved run IDs, safe resume and stopping on uncertain paid requests.
- Chronological splits, training-only preprocessing and simple baselines.
- Model/schema/graph identity checks until legacy artifacts are retired.
- The basic classifier and source-specific red/yellow/white category interpretation.

## Data and generated files

`outputs/` occupies about 1.2 GB in this workspace. It contains real captures, model artifacts,
synthetic studies and repeated diagnostics. It was preserved. Some material in `output/` and
`cache/` is already tracked by Git; adding ignore rules does not untrack it. Those files also
provide the existing offline road snapshot and avoid repeat downloads.

If disk or Git size becomes the problem, inventory and archive duplicated **derived** reports
first. Keep original captures, metadata, expense evidence and the graph/cache version required
to reproduce them. Do not delete outputs by age or directory name alone.
