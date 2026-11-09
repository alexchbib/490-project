# Budget-constrained traffic sensing

[BACKLOG.md](BACKLOG.md) prioritizes the proposed combined road-graph and optimized
source–destination approach, with dependencies, acceptance criteria and suggested
parallel workstreams. It is a plan; the graph/route integration is not implemented yet.

[COURSE_EXPERIMENT_PLAN.md](COURSE_EXPERIMENT_PLAN.md) defines the Intro ML scope:
compare simple and learned refresh schedules across several budgets, then find the
cheapest tested setting meeting a documented monitoring-quality target.

[OPTIMIZATION_ROADMAP.md](OPTIMIZATION_ROADMAP.md) gives the next research and
implementation steps. Run `python3 -m traffic_sensing.audit_coverage` for an offline
comparison of saved areas at different tile budgets, including a plot and selected
patch payloads. It makes no provider requests and does not measure traffic accuracy.

[REGION_PLAN.md](REGION_PLAN.md) defines the Greater Beirut target (seaside to Khalde,
Nahr el Kalb, and the eastern suburbs). Run `python3 -m traffic_sensing.plan_region`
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

The [local map viewer](map_viewer/README.md) automatically loads the latest published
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
