> Historical workflow notes, preserved during repository cleanup. Start with the [current README](../README.md). Commands below run from the repository root; old counts and scope describe earlier versions.

# Budget-constrained traffic sensing

[MONITORING_SECTIONS.md](MONITORING_SECTIONS.md) documents the repaired monitoring
graph and unspecified-direction road-section matching. The rebuilt pilot supports
spatial candidates for 98.8% of source length (not an accuracy score), while keeping
directed A→B routing separate. Start with that workflow for new real-data matching.

The combined offline course workflow now includes graph endpoint selection,
availability-safe labels, compact classifier selection, learned/age/fixed replay,
budget comparisons, a saved graph map and a generated course report:

```bash
python3 -m traffic_sensing.course_study --demo --output outputs/my_course_study
```

This uses explicitly **synthetic traffic on real Beirut road geometry**. It does not
scrape or establish real-world savings. Candidate prerequisites, full reproduction,
source/data limitations and map instructions are in
[COURSE_EXPERIMENT_PLAN.md](COURSE_EXPERIMENT_PLAN.md#run-the-combined-offline-workflow).

For tile-backed A→B selection, the shared-patch selector accounts for overlap
**during** optimization:

```bash
python3 -m traffic_sensing.optimize_patches --budgets 0 100 250 500 \
  --output outputs/my_shared_patch_selection
```

No provider calls are made. See [ROUTE_OPTIMIZATION.md](ROUTE_OPTIMIZATION.md) for
the compatible acquisition preview and optional calibrated patch costs.
[OBSERVATION_TIMES.md](OBSERVATION_TIMES.md) documents the source/request/receipt/
availability clocks, source-aware map/cache age, and required retraining of old
age-feature model artifacts. Unknown source times stay explicitly unknown.

[COST_AND_QUALITY.md](COST_AND_QUALITY.md) adds offline expense reconciliation and
reference-visible detection evaluation. `python3 -m traffic_sensing.reconcile_costs
--captures outputs/captures --output outputs/my_cost_inventory` exports distinct-run
expenses and blank final-charge/purpose templates. Replay and course studies now
write quality-versus-cost and detection-event reports, keeping missing USD totals,
reference gaps, partial detections and censored events explicit.

[REFERENCE_COLLECTION.md](REFERENCE_COLLECTION.md) implements a fixed repeated
traffic/weather reference campaign with one campaign-wide cap, due-slot execution,
audited resume and explicit missing slots. Plan it with `python3 -m
traffic_sensing.reference_campaign plan --start-date YYYY-MM-DD --output
outputs/my_reference_preview`. Without an explicit total cap, paid execution is
disabled. No background scheduler or collection starts when preparing a plan.

[BACKLOG.md](BACKLOG.md) tracks the combined road-graph and optimized
source–destination approach, with dependencies, acceptance criteria and suggested
parallel workstreams. The first [real graph foundation](GRAPH_FOUNDATION.md) is now
implemented: `python3 -m traffic_sensing.audit_graph` loads the teammate's local
graph, validates/version-tags it, and produces a report, GeoJSON and static map
without network requests. [Automatic A→B candidates](ROUTE_CANDIDATES.md) are also
implemented: `python3 -m traffic_sensing.route_candidates` generates distributed
endpoints, expected directed paths, and uncovered-road reports. Budgeted pair
selection is implemented offline in [ROUTE_OPTIMIZATION.md](ROUTE_OPTIMIZATION.md):
`python3 -m traffic_sensing.optimize_routes` compares weighted coverage selection
against random pairs at explicit assumed query budgets. Actual backend costs,
source/direction acceptance and independent repeated real observations remain pending.

[Coverage-driven expansion](ROUTE_EXPANSION.md) adds local A→B candidates around
uncovered roads while preserving the original pool. Run
`python3 -m traffic_sensing.expand_routes --benchmark` to export a separate expanded
pool and compare both selectors at equal hypothetical request allowances.

[COURSE_EXPERIMENT_PLAN.md](COURSE_EXPERIMENT_PLAN.md) defines the Intro ML scope:
compare simple and learned refresh schedules across several budgets, then find the
cheapest tested setting meeting a documented monitoring-quality target.

[OPTIMIZATION_ROADMAP.md](OPTIMIZATION_ROADMAP.md) gives the next research and
implementation steps. Run `python3 -m traffic_sensing.audit_coverage` for an offline
comparison of saved areas at different tile budgets, including a plot and selected
patch payloads. It makes no provider requests and does not measure traffic accuracy.

[REGION_PLAN.md](REGION_PLAN.md) defines the Greater Beirut target (seaside to Khalde,
the end of Dbayeh, and the eastern suburbs). Run `python3 -m traffic_sensing.plan_region`
to prepare the boundary/candidate grid locally; `apify_fetch --area khalde` previews
a named single-tile request. To fetch across the extent, preview
`python3 -m traffic_sensing.collect_region --max-total-charge-usd 2` and add
`--execute` to start a billable sweep. Defaults plan 33 disjoint patches at zoom 16,
with a shared batch cap and incremental local map updates. The outline alone does
not fetch traffic; missing roads require actual collection.

[FEATURE_DESIGN.md](FEATURE_DESIGN.md) explains the compact 6/9/13-feature candidates,
historical profiles, conservative validation selection, and hard tile allowances.
Real-data recommendations use the automatically selected `selected.joblib` model.

[APIFY_INTEGRATION.md](APIFY_INTEGRATION.md) covers the road/weather capture adapters,
availability-safe feature preparation, real-data model comparison, and tile-budget
recommendations. Preview either input with `python3 -m traffic_sensing.apify_fetch
--source traffic` or `--source weather`; no run starts without `--execute`.

[ROUTE_ACQUISITION.md](ROUTE_ACQUISITION.md) connects saved A→B selections to the
existing tile scraper through shared corridor patches. `python3 -m
traffic_sensing.route_acquisition --selection
outputs/expanded_route_candidates/comparison/expanded/selected_routes.json
--allowance 20 --max-total-charge-usd 2` previews a capped plan without collection.
Actual returned intervals are normalized separately; their graph matching and
traffic direction remain unverified. Abstract route allowances, fetched tiles and
dollar reservations are reported as distinct quantities.

[GRAPH_MATCHING.md](GRAPH_MATCHING.md) adds offline spatial matching of saved
intervals to the frozen graph, with partial coverage, competing roads and an explicit
review workflow. Run `python3 -m traffic_sensing.match_traffic --captures
outputs/captures --max-intervals 500 --output outputs/my_matching_pilot` for a bounded
diagnostic. Source traffic direction remains unverified; spatial candidates alone
do not create directed-edge training observations.

[GRAPH_REPLAY.md](GRAPH_REPLAY.md) implements fixed-rotation versus oldest-first
replay on the frozen graph, including partial observations, delayed/missing responses,
budget pacing and reference gaps. `python3 -m traffic_sensing.replay_graph --demo`
creates a reproducible **synthetic traffic fixture on real Beirut routes** and
budget-comparison plots. It does not train a model or establish real-data accuracy
or dollar savings; independently verified repeated observations are still required.

The [local map viewer](../map_viewer/README.md) automatically loads the latest published
local traffic captures and displays red/yellow/white intervals around Beirut. Run
`python3 -m traffic_sensing.map_feed` once for existing captures; future successful
traffic fetches update the feed automatically. Map polling does not trigger scraping.
Without a feed, it uses clearly labeled illustrative data. Manual import also works.
The optional `python3 -m traffic_sensing.apify_fetch` helper previews a community
traffic Actor request; it makes no request unless invoked with `--execute`.

Runnable **offline prototype**, using a toy directed graph and synthetic traffic.
It does not collect Google Maps data and does not represent measured Beirut results.

The ML model predicts whether the **last collected traffic category has changed**.
It does not predict congestion or fill missing map values. The monitor retains its
last observation and separately tracks its age; never-observed roads remain unknown.

## Run

```bash
python3 -m pip install -r requirements.txt
python3 -m traffic_sensing.experiment --output outputs/demo
python3 -m unittest discover -s tests -v
```

Use `--budgets 48 96 192` for successful unit-cost queries per day, `--pool-size 16`
for the number of endpoint pairs in each pool, and `--seed 42` for reproducibility.
The simulation uses 15-minute steps, seven training days, two validation days, and
three held-out test days. Each run creates its own data from its seed.

## What is implemented

1. Directed road graph: opposing directions are separate roads.
2. Candidate source/destination paths and static greedy coverage selection.
3. Four comparisons: arbitrary/optimized endpoints × fixed/adaptive timing.
4. Random-history supervised training with age, last observations, time, rain,
   and previously observed neighboring conditions. The target is a changed category.
5. Chronological train/validation/test periods. No hyperparameter tuning on test data.
6. Budget pacing, overlap-aware greedy selection, and hourly randomized sentinel
   probes when the current allowance is nonzero. Sentinels consume the same budget.
7. Hidden-reference replay. Only selected query results enter policy state.
8. CSV metrics, query logs, a saved classifier, and figures.

All roads currently have equal importance and every query costs one unit. Greedy
selection is a heuristic, not a proof of global optimality. Query preparation costs,
failures, retries, request latency, changing paths, and billing tiers are not modeled.
Adaptive selection may leave allowance unused when no candidate adds positive value;
the summary reports actual usage. Verify actual usage as well as budget when comparing.
There is no hard maximum-age guarantee. Uncovered roads remain unknown.

## Open the results

`outputs/demo/` contains:

- `budget_tradeoff.png`: held-out monitoring quality versus allowed daily usage.
- `arbitrary_endpoints.png`, `optimized_endpoints.png`: directed path coverage/overlap.
- `freshness_and_errors.png`: observation age and outdated/unknown observations.
- `route_timeline.png`: one directed edge's reference and last collected category.
- `summary.csv`, `daily_metrics.csv`, `step_metrics.csv`: outcome metrics.
- `query_log.csv`: the actual source/destination decisions.
- `candidate_queries.csv`, `roads.csv`: endpoint pools and directed road IDs.
- `refresh_classifier.joblib`, `feature_importance.csv`, `metadata.json`: model and context.

The principal outcome is `outdated_rate`: the fraction of roads whose retained
category differs from the reference, **including never-observed roads as outdated**.
`known_category_mae` excludes unknown roads and is only a secondary metric. Categories
are ordinal codes (0 normal, 1 slow, 2 jam), not minutes or independently measured speeds.
`fresh_90min` uses a 90-minute observation-age window. Results include cold start equally
for all strategies. Daily metrics permit inspecting variability, but this small
synthetic example does not establish statistical significance or real-world savings.

## What to change for Google Maps and Beirut

See [REAL_DATA_GUIDE.md](REAL_DATA_GUIDE.md). The optional
`traffic_sensing/google_maps.py` transport requests official traffic-aware route data
only when explicitly called. It is not yet a graph-matching collector or a live service.
