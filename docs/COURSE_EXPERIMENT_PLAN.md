# Intro ML experiment: how much traffic collection is enough?

There is no assigned operating budget. Treat it as an experimental variable and
find the lowest tested cost that achieves a stated monitoring-quality requirement.
Keep acquisition spending for the experiment bounded separately: an unconstrained
research question does not authorize unlimited paid reference collection.

**Research question:** Can a model predicting when cached traffic needs refreshing
maintain comparable monitoring quality with fewer queries than fixed polling?

The model never predicts congestion from weather. Returned traffic categories supply
the observations; weather and past observations help predict the need to reacquire them.

## The smallest useful experiment

1. Fix the Greater Beirut evaluation extent and the road intervals being evaluated.
2. Collect a repeated reference series independently of the evaluated policies.
3. Build labels indicating whether a cached category differs from a later collected category.
4. Train a small classifier on earlier dates; validate on subsequent dates.
5. Replay simple and learned collection policies on later held-out reference dates.
6. Repeat at several tile allowances and plot monitoring quality versus actual cost.

A practical allowance grid is 10%, 25%, 50%, 75%, and 100% of the tile allowance of
the full fixed-polling reference schedule. These are experimental settings, not
claims that any particular one will suffice. Compare policies at the same allowance
and decision opportunities, and report actual use when a policy leaves allowance unused.

## Keep geographic scope honest

All policies must share the same target, including the seaside, north, south and east.
An unobserved or omitted target interval is unknown; excluding it from the denominator
would make smaller subsets appear artificially successful. Spatial selection can
reduce overlap, but cannot count abandoned neighborhoods as an optimization success.

The existing audit's four patches retain 71.6% of previously observed in-region
geometry. That is evidence about spatial redundancy, not sufficient evidence of
whole-region monitoring. A graph or neural network is not a prerequisite for the
course experiment. Existing geometry IDs can support a prototype if their limitations
are stated; verified stable road matching improves the strength of all-road claims.

If repeated full-region reference capture exceeds the acquisition resources, train
and test timing on a geographically balanced subset. Report that as subset evidence,
alongside the full-region spatial audit. Do not extrapolate its error rates to all
Beirut without full-region validation. Even a full sweep observes only what the
source supplies; geographic grid coverage is not every-road coverage.

## One model, three feature groups

Use the existing small, regularized random forest as the first learned classifier,
with the constant prior as a baseline. Avoid a large model search.

- Core: observation age, last category, recent observed change, hour and day of week.
- History: prior-day category/change statistics computed only from available past data.
- Weather: cached rain condition/onset, weather age and a missing-weather flag.

Compare core, core plus history, and core plus history plus weather on validation
dates. Keep weather acquisition equal in the timing comparison, or report its cost
separately. History requires actual repeated days; weather effectiveness requires
variation, not merely adding a column. Do not fabricate missing input data. The
current one-evening dataset supports neither a history-effect nor a weather-effect claim.

The current trainer's learned-candidate floors are 7 training days and 3 validation
days plus target-count requirements. Later reference dates are needed for final
testing. These are conservative implementation choices, not universal ML laws or
guarantees. Its present constant-prior selection must be reported as such.

## Three policies are sufficient to start

| Policy | Area selection | Refresh timing |
| --- | --- | --- |
| Fixed baseline | All candidates on a rotation | Fixed schedule |
| Age baseline | Same candidate pool | Oldest observation first |
| Learned policy | Same candidate pool | Predicted refresh benefit per tile |

For a query q at time t, a simple priority is the sum of predicted change
probabilities over its newly covered target intervals, divided by its tile cost.
Recompute marginal value after choosing an area so overlaps are not counted twice.
Budget limits remain explicit. Add a budgeted oldest-area/sentinel allowance if
needed to avoid permanent neglect; use the same stated safeguards across comparisons.
Report when the budget cannot support the requested geographic coverage or age target.

Spatial pool selection can be a separate small ablation using the existing audit.
Keep the final evaluation target unchanged when comparing pools. An exact optimizer
is optional course work; greedy selection alone supports a clearly labeled heuristic.

## Decide what counts as enough

There is no unique optimal budget without a monitoring-quality requirement.
Choose and document it before consulting final test results. For example, explore
whether at least 95% of target intervals can have a collection age below 30 minutes,
while the fraction unknown or disagreeing with the reference is below 5% at reference
checkpoints. Those thresholds are illustrative assumptions, not established Beirut
requirements. Plot sensitivity to stricter and looser requirements or show the
cost/quality knee when no application-specific threshold is available.

Select an operating point on validation dates and report its cost and quality once
on final test dates. Report the cheapest tested setting meeting the requirement;
do not claim a globally optimal budget over all possible schedules.

Use these measures:

- Primary: unknown/disagreeing target fraction at reference checkpoints; observed
  coverage and collection-age distribution.
- Cost: actual tile units and reconciled dollars, including failures and shared weather.
- Model diagnostic: Brier score/calibration for refresh probabilities.
- Optional: delay for changes visible in the reference series.

The provider's physical observation time remains unverified; collection age is
only a proxy. A sampled reference cannot reveal every event between its samples.
Reference acquisition is a common experimental expense and must be disclosed,
separate from virtual policy budgets during offline replay. This offline approach
lets one reference series test many budgets without another paid collection per policy.

## Next implementation, in order

This is the original sequence. Its offline implementation is now available below;
real source acceptance and acquisition remain pending rather than replaced by simulation.

1. Verify a small sample of returned road geometries/categories and define the target.
2. Pick a feasible reference sampling plan and estimate its separate acquisition cost.
3. Add replay for the real tile-area captures: policies see only selected observations;
   hidden reference observations are used only for evaluation. First verify fixed
   and oldest-first policies and their budget accounting.
4. Acquire repeated reference traffic and shared weather, prepare labels and train.
5. Add learned priorities to the same replay, run the allowance grid, and export plots.

Persistent production scheduling, elaborate daily ledgers, GNNs, reinforcement
learning, and an exact global solver are optional extensions. A bounded reference
collector, correct offline budget accounting, simple classifier, honest temporal
validation, and clear comparison plots are sufficient for a focused Intro ML project.

**Final deliverable:** a map demonstration, a documented dataset, chronological
model results, and quality-versus-budget curves showing whether and where adaptive
refreshing provides a useful tradeoff.

## Run the combined offline workflow

On a fresh checkout, prepare the graph candidates and run the existing B10–B15 path:

```bash
python3 -m pip install -r requirements.txt
python3 -m traffic_sensing.audit_graph
python3 -m traffic_sensing.route_candidates
python3 -m traffic_sensing.expand_routes --benchmark
python3 -m traffic_sensing.course_study --demo --output outputs/my_course_study
```

No scraping or jobs start. The command generates 14 explicitly **synthetic** days
on real road geometry: 7 training, 3 validation and 4 final test days. Four optimized
routes and three equal-sized seeded arbitrary pools are chosen without consulting
final traffic. All comparisons share a full exported target and hidden reference.
No optional GNN, production service or new backlog ticket is included.

Graph-cell labels require complete uniform observed support on fixed edge fractions.
Default support is a whole edge; the `prepare_graph --cells-per-edge` option permits
a declared finer division. Gaps, mixtures and conflicts are excluded, not assigned
a majority label. The target is a cached category differing from a later observation,
not forecast congestion. Six core inputs are age, last category, a binary recent
change, hour sine/cosine and weekday. Three prior-day summaries and four cached-weather
inputs form the compact 9/13-feature variants. IDs never enter the classifier.
Cache variants share one target weight; distinct cell/time targets are not asserted
to be statistically independent. Preparation and inference share a feature function.
History freezes at cached availability and excludes current/future days. Weather
requires valid/available records within 90 minutes. Missing weather remains explicit.

The prior and small forest retain the existing controls: 100 trees, depth at most
4, at most 16 leaves, minimum 10 rows/2.5% weight per leaf. Learned candidates require
both training classes, 100 train targets over 7 days and 30 validation targets over
3 days. Validation prefers simpler competitive models; final test scoring waits
until model/operating-point choices freeze. Graph artifacts are separate from the
older geometry-based `outputs/real_model` files.

Refresh priority is marginal road importance × predicted change probability/cost.
Unknown/mixed support and cells older than 120 minutes have explicit priority.
An oldest-first sentinel at the first affordable decision each UTC hour consumes
the same allowance. Other benefit uses a declared 0.15 probability threshold. These
are engineering settings, not empirically optimal Beirut thresholds. Only actual
returned support updates cache after availability.

Allowances 0/2/4/8/16 are average synthetic units per sampled day, multiplied by phase
days, with horizon pacing and carryover. They are not hard daily dollar caps. Actual
reservations, failures and unused allowance are reported. Real traffic/weather and
reference acquisition expenses must be disclosed separately.

Illustrative quality requirements are at most 10% full-target unknown and 20%
unknown/disagreeing reference-supported length. Set `--maximum-unknown` and
`--maximum-reference-error` before evaluation for different declared requirements.
The cheapest tested optimized/model allowance meeting them is chosen on validation
only. Current pools do not qualify; no budget is invented from final test results.

### Outputs and map

| Artifact | Purpose |
| --- | --- |
| `input_dataset.json` | Reproducible events and predeclared pools |
| `features/examples.csv`, `features/report.json` | Labels, support, provenance and missingness |
| `model/*.joblib`, `model/metrics.json` | Candidates/selected model, chronology, Brier and calibration |
| `validation_operating_point.json` | Budget decision frozen before test |
| `comparison.csv`, `comparison.png` | Endpoint × timing × allowance results |
| `query_log.csv`, `checkpoint_metrics.csv` | Reservations, failures, sentinels, ages and reference gaps |
| `reference_collection_plan.json` | Fixed subset proposal; not executed |
| `map/study.json` | Graph, retained source observations, expected paths and A/B endpoints |
| `report.json`, `COURSE_REPORT.md` | Results, real-capture inventory and limits |

```bash
python3 -m http.server 8000 --directory map_viewer/dist
```

Visit `http://localhost:8000`, choose **Open saved graph study**, and select its
`map/study.json`. Layers separate source observations, unknown roads, expected paths
and endpoints. White means observed low congestion; grey means unknown/stale. The
saved replay clock and synthetic label remain visible. Latest local captures are
still available separately.

### Current evidence and real inputs

The demo prepares 192,450 variants / 49,856 distinct targets. Validation selects
the core forest. Held-out Brier is approximately 0.210 versus 0.245 for the prior
(lower is better). These describe synthetic labels, not measured Beirut accuracy.
Learned monitoring is not better at every allowance; fixed/oldest and whole-target
unknown results remain visible.

Real traffic still spans only 25 October. A successful weather run is not a varied
usable weather series. Source permission/direction review, independently repeated
observations and northern graph coverage remain open. The proposed reference study
uses four fixed spread 25-tile patches, six rounds/day over 14 days: 8,400 fetched
tile units plus 28 shared weather location requests. This is subset evidence, not
citywide or optimized sampling. Dollar cap and estimated bill remain null because
acquisition resources and source prices are not established.

For reviewed real events, supply common cutoffs and normalized shared weather:

```bash
python3 -m traffic_sensing.course_study \
  --dataset PATH_TO_REVIEWED_EVENTS.json \
  --train-before ISO_TRAIN_CUTOFF --test-from ISO_TEST_CUTOFF \
  --weather PATH_TO_NORMALIZED_BEIRUT_WEATHER.csv \
  --output outputs/my_real_study
```

The schema is in [GRAPH_REPLAY.md](GRAPH_REPLAY.md). Use actual deduplicated tile-patch
actions for the tile backend, disclose expenses and retain reviewed direction/source
provenance. Synthetic artifacts cannot be applied to recorded mode. Unmatched
spatial candidates never become verified training observations automatically.

```bash
python3 -m unittest discover -s tests -q
node --test map_viewer/tests/*.test.mjs
```
