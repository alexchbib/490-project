# Next steps for budget-constrained Beirut traffic monitoring

For the Intro ML course scope, start with [COURSE_EXPERIMENT_PLAN.md](COURSE_EXPERIMENT_PLAN.md).
There is no assigned operating budget: sweep several allowances and identify the
cheapest tested setting meeting a stated quality requirement. The operational
controller and exact solver discussed below are extensions, not prerequisites
for the course's offline ML experiment. Paid reference acquisition still needs
a separately bounded plan.

Status checked on 1 November 2026: one completed 33-request regional sweep, prepared
labels from 25 October only, and a constant prior fitted to those real observations.
No multi-day collection or learned timing experiment has run automatically.

The research question is: **which areas should be queried, and when, to keep a fixed
target road network sufficiently observed under a collection budget?** The ML target
remains whether cached traffic categories need refreshing, not congestion prediction.

## 1. Measure spatial coverage now, without further scraping

```bash
python3 -m traffic_sensing.audit_coverage
```

This reads prepared intervals, uses the latest captured geometry per area, compares
one zoom level, and restricts the observed target to geometry intersecting the draft
Greater Beirut polygon. It compares greedy additional coverage per tile, capture
order, and 100 seeded random area orders at the same tile allowances. Outputs:

- `outputs/coverage_audit/coverage_by_budget.png`: descriptive tradeoff plot.
- `outputs/coverage_audit/coverage_by_budget.csv`: allowance, actual tile use and coverage.
- `outputs/coverage_audit/summary.json`: target, inputs, selected area payloads and limits.

Current default-zoom audit: 33 areas and 4,132 distinct observed geometries.

| Tile allowance | Greedy areas | Known geometry retained | Random mean |
| --- | ---: | ---: | ---: |
| 100 | 4 | 71.6% | 25.2% |
| 200 | 8 | 85.4% | 45.7% |
| 400 | 16 | 97.3% | 71.2% |

These are observed-geometry counts, not traffic accuracy, all-road coverage,
demonstrated monetary savings, or a held-out evaluation. Greedy is a heuristic;
random variation reflects subset choices, not uncertainty about future monitoring.
At allowance 825 it spends 700 tiles to recover all known target geometry; actual
spending and allowance differ. The reference union itself was collected at different
times on one evening and can change in a later survey.

**Deliverable:** a measured candidate subset and coverage/cost curve. Check its
geographic balance: pure counts can favor dense central streets and omit important
low-density north/south/east corridors. The selected payloads are available for
review in the JSON; the audit does not dispatch them. Simply taking the first four
landmark patches is a different baseline from these optimized four candidates.

Before turning counts into a citywide road objective, obtain a fixed target road
network and map returned fragments to stable road intervals. Verify matching quality
and direction. Prefer weighted road length or stated road importance over arbitrary
decoder fragment counts. Missing roads must remain in the denominator. A directed
graph can support road identity, adjacency and corridor importance; this source's
acquisition actions remain tile patches, rather than A→B routes.

## 2. Validate source observations and improve acquisition candidates

Manually compare a small sample of returned road locations and categories against
visible contemporaneous conditions at several times. Preserve capture times and
check whether observations genuinely update. Provider observation timestamps are
currently unverified; request time is not proof of source freshness. Spot-check
decoded geometry location as well as color. Source buffering and conflicting
duplicates are known issues, so don't assume metadata alone proves correct roads.

Measure each area's usable target road coverage, overlap, failure rate, latency,
reported tile events and reconciled cost. Compare zoom 16/17 and radius settings
on a small pilot, rather than assuming the current 33 patches are optimal. Keep
source coverage and resolution comparable. Use a road/coast mask to avoid future
empty offshore candidates. Current fixed grid counts boundary cells as paid work.

For a small candidate set, compare greedy selection against an exact maximum-
coverage/knapsack solver before claiming how close it is to optimal. An exact answer
is only optimal for the stated candidate pool, target, weights and cost model.

## 3. Make budget enforcement persistent before recurring collection

Existing `collect_region` caps one batch and can resume it. The real-data recommender
only writes suggestions; it does not execute a learned schedule. Neither is a shared
daily controller across separate batches, weather jobs and failures.

Implement a ledger using Beirut calendar dates. Reserve run caps before dispatch,
include weather in the same total, retain reservations for uncertain runs, and
reconcile terminal runs against provider billing. Prevent concurrent overspending.
Pace the allowance through the day rather than consuming it all in an early sweep.
Report when the budget cannot support the desired freshness; do not imply a maximum
age guarantee without checking feasibility. Keep unknown and old data visible.

**Deliverable:** a dry-run daily schedule whose total reservations fit the chosen
daily budget. Number of rounds and areas must follow that budget; no schedule is
currently authorized or started by this roadmap.

## 4. Collect a reference time series on a manageable fixed subset

Choose areas that cover different corridors and traffic behavior, using the spatial
audit plus geographic balance. Revisit the same payloads across morning, midday,
evening and multiple days. A smaller repeatedly observed subset is more useful
for learning timing than an expanding list of one-off areas. Vary gaps or construct
cache ages from a sufficiently frequent reference series. Share one cached Beirut
weather feed; do not fetch weather per patch.

Use a reference schedule independent of the model while collecting training and
evaluation data. Evaluate only where/when reference observations exist. Sparse
adaptive captures cannot tell you every change missed while no query ran. Even a
regularly sampled reference cannot reveal events entirely between its samples.

Preserve availability times, failed attempts and source mode. Rebuild examples:

```bash
python3 -m traffic_sensing.prepare_collected --captures outputs/captures --output outputs/collected
```

The trainer requires both label classes and at least 7 training days / 3 validation
days with its target-count floors before learned candidates become eligible.
Reserve later days for final testing. These are evidence floors, not guarantees.
Calendar time passing does not create data: the current files still contain only
one local date. Current weather is missing for every example and no prior-day
history is supported. Evaluate those feature sets only after genuine data exists.

**Deliverable:** repeated observations, a documented sampling budget, and chronological
train/validation/test partitions. Data acquisition for reference evaluation also
costs money and must be included in the experiment's overall budget.

## 5. Compare monitoring policies, then decide whether ML helps

Use the same fixed evaluation target and decision opportunities. First compare:

1. Full candidate pool with fixed/round-robin refreshes.
2. Spatially selected pool with fixed refreshes: measures the benefit of where.
3. Same selected pool, oldest-observation-first: a strong simple timing baseline.
4. Same pool, learned refresh priority: measures the added benefit of ML timing.

Compare actual cost as well as allowances. Either hold weather acquisition equal
to isolate timing or report it explicitly as a separate end-to-end ablation. In
offline replay, only policy-selected observations enter the policy cache; reference
labels remain hidden from its decisions. Cost-account virtual policy queries
separately from the common reference acquisition expense. For live monitoring,
reserve a budgeted exploration/sentinel share rather than letting predictions
permanently suppress measurements of apparently quiet areas.

Report unknown-road fraction, stale/incorrect retained observations at reference
times, observation-age distributions, observed change detection delay, road coverage,
failed requests and reconciled collection cost. Brier score/calibration evaluates
refresh probabilities; it does not alone establish monitoring savings. Avoid raw
accuracy: 98.5% of the existing example rows are unchanged. Never use final test
labels to select features, thresholds or models.

**Deliverable:** quality-versus-budget curves on later reference dates. A defensible
claim is lower measured cost at comparable monitoring quality, with explicit scope
and uncertainty, rather than an unqualified claim of global optimality.

## Immediate order of work

1. Review the generated spatial plot and the four/eight selected patch payloads.
2. Verify a few returned roads, define the fixed evaluation target and desired quality.
3. Plan bounded reference acquisition and implement real-data replay with fixed/age baselines.
4. Collect repeated traffic plus shared weather, prepare labels and train when ready.
5. Sweep several policy budgets and select a cost/quality operating point using validation data.
6. Add a persistent daily controller later if a continuously running deployment is required.
