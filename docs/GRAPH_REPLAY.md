# Availability-safe replay on the real road graph

The evaluator now exports freshness-window coverage, reference-visible change
detection and optional reconciled expense allocations. See
[COST_AND_QUALITY.md](COST_AND_QUALITY.md) for the data contract, CLI flags and
`quality_vs_cost.csv/png`, `detection_events.csv` and `policy_expenses.csv` outputs.
Missed-before-next-change and right-censored undetected portions are distinct;
unknown final charges never become zero-cost successful collection.

Observation clocks are now carried through replay. See
[OBSERVATION_TIMES.md](OBSERVATION_TIMES.md): verified source measurement time
controls cache ordering/refresh age; collection time remains a labeled proxy when
source time is unknown. Collection-age metrics stay separate from verified-source
freshness metrics. Repeated equal-source fetches do not reset source age, and
equal-source conflicting categories are withheld. Old graph model artifacts need
feature-schema-2 preparation/retraining; event schema 1 remains supported.

This implements B09's fixed-rotation and oldest-first baselines on the frozen graph.
It supports partial observed ranges, delayed responses, failures, independent budget
ledgers and incomplete reference observations. It does not train an ML model or
resolve the current source's direction limitation.

## Run the demonstration

After creating the expanded candidate pool:

```bash
python3 -m traffic_sensing.replay_graph --demo
```

The graph and candidate A→B paths are real local OSM exports. **Traffic categories,
response coverage, latency, failures and costs are synthetic fixtures.** No current
captures or inferred direction assignments are used to manufacture training data.
This demonstration validates replay mechanics, not measured Beirut performance.

Defaults select eight spatially useful candidate routes without consulting traffic,
then generate 24 decision rounds, 15 minutes apart. The synthetic study contains 692
target edges on the current snapshot. The full target remains all 20,237 directed
edges; roads absent from the study stay unknown. All routes' responses are generated
independently of the tested policies. Some returns cover only half an edge, omit roads,
fail, arrive late, or provide an extra road outside the expected path.

The defaults compare allowances 0/8/16/32/64. These are **total synthetic attempt units
over this 24-round replay**, not USD, daily quotas, or Apify tile counts. Some fixture
actions reserve two units; others reserve one. Both policies receive their own full
allowance and cache. No model is favored by sharing another policy's observations.

Other settings use a new output directory:

```bash
python3 -m traffic_sensing.replay_graph --demo \
  --budgets 0 12 24 48 96 --demo-actions 12 --seed 42 \
  --output outputs/my_replay
```

`--graph`, `--region`, `--candidates` and `--no-plot` are available. Existing output
directories are refused. The graph, original candidates, captures and map feed are
not modified, and no provider calls or recurring collection are started.

## How the baselines work

**Fixed rotation** cycles through the saved action order, skipping in-flight or
unaffordable actions. **Oldest first** greedily prioritizes marginal road length ×
collection age per reserved cost. Unknown fractions receive an explicit finite
priority larger than ages reachable in this cold-start horizon. Coverage already
selected in a round, or expected from pending actions, cannot earn benefit again.
These are understandable heuristics, not proofs of optimal selection or freshness.

Allowance is earned evenly through the decision rounds. At round i of N, cumulative
earned units are `floor((i+1) * budget / N)`. Unspent earned units carry forward, but
total reservations cannot exceed the horizon budget. An action is charged before its
response is inspected. Failures, missing recorded responses and responses still
pending at the horizon retain their reservations. Preliminary reported cost is logged
separately and never creates an automatic refund. The ledger is virtual policy
spending, not a live global dollar ledger.

Policies see only static expected coverage and their own previously selected,
available observations. Reference values are passed only to the evaluator. A
recorded response is released after its `available_at`; an unselected response never
enters cache. Failed responses create no usable observations. An absent response
record is logged as `MISSING_RECORDED_RESPONSE`, distinct from provider failure.
No automatic retry is performed within a round; a later policy decision can attempt
the action again and pay its reservation again.

Actual returned coverage may differ from expected paths. Cache changes only on the
actual returned graph-edge fractions. Opposing edges remain separate. A late old
response cannot roll back newer overlapping observations, while it can fill a still
unknown area. Contradictory categories at equal collection times remain unknown on
their overlap. A half-edge observation never becomes a whole-edge category.

## Reference gaps and quality metrics

Reference checkpoints contain only actually supported ranges at that exact collection
time. Missing portions remain missing; the evaluator does not carry previous reference
categories forward. Reference availability can be later than the checkpoint for
offline evaluation, but those values remain inaccessible to the policy.

The report provides both perspectives:

- **Reference-conditioned unknown-or-disagree fraction:** on supported reference
  ranges, count unknown cache or a different cached source category. It is null when
  reference support is zero. Aggregation weights by supported directed length across
  checkpoints; it is not automatically a citywide error estimate.
- **Whole-target bounds:** unknown cache counts as unavailable everywhere. The lower
  bound adds confirmed disagreements on supported reference portions. The upper
  bound additionally counts known cache with missing reference as possibly disagreeing.
  Reference gaps therefore cannot be treated as correct traffic. These bounds concern
  cached availability/category agreement, not physical traffic ground-truth accuracy.

It also reports full-target cache unknown fraction, reference support/gaps, weighted
mean and 95th-percentile collection age at each checkpoint, the fraction collected
within 60 minutes, reservations, attempt outcomes and known/unknown reported costs.
Cold start remains included for both policies. Ages are collection-time proxies;
the provider's physical observation time is not independently established.

Weights are exported full directed edge lengths, including full boundary-crossing
edges. Partial support uses normalized positions along the directed geometry. The
fixed denominator does not shrink to the candidate pool or reference subset.

## Demonstration results

On the default seed and current eight-route fixture:

| Allowed synthetic units | Fixed rotation: unknown/disagree on reference support | Oldest first: same metric |
| ---: | ---: | ---: |
| 0 | 100.0% | 100.0% |
| 8 | 83.3% | 83.6% |
| 16 | 67.8% | 65.9% |
| 32 | 56.7% | 55.0% |
| 64 | 40.0% | 36.3% |

Both policies reserved the same total units at those allowances; attempt counts
differ because action costs differ. Oldest first is slightly worse at allowance 8.
Mean reference support is only **5.6% of full target length**. Full-target mean cache
unknown remains approximately 94.6% even at allowance 64. Those limitations are
displayed alongside the conditional improvement; these are not real traffic results
or a recommended operating budget.

## Outputs and reproduction

Default output: `outputs/graph_replay_demo/`.

| File | Content |
| --- | --- |
| `input_dataset.json` | Versioned graph/actions, decision times, synthetic or recorded responses and reference checkpoints |
| `report.json` | Data mode, cost unit, fixed target, separate reference acquisition expense, policy summaries and limitations |
| `summary.csv` | Policy × allowance results, including actual virtual reservations |
| `checkpoint_metrics.csv` | Reference support, unknown/disagree bounds and collection-age metrics over time |
| `query_log.csv` | Each selected attempt, reservation, cumulative pacing, response status, availability and reported cost |
| `final_caches.json` | Each policy's final actual partial-range cache; no inferred whole-edge values |
| `budget_tradeoff.png` | Conditional quality, whole-target bounds, and reservation usage |

Run the same saved inputs again with:

```bash
python3 -m traffic_sensing.replay_graph \
  --dataset outputs/graph_replay_demo/input_dataset.json \
  --output outputs/reproduced_replay
```

Dataset versions hash canonical input content. Graph/region mismatches, unknown edge
IDs, invalid fractions, invalid times, duplicate response identities, failed responses
containing observations and reported costs exceeding upfront reservations are refused.
Source categories remain native 1/2/3/4/6; they are compared for equality, not treated
as a calibrated numerical speed scale.

## Input contract for a real study

The saved demonstration is a complete executable schema example. A replay dataset
contains `schema_version: 1`, graph/region versions, an explicit `data_mode`, cost-unit
label, ordered decision times, actions, response records and reference checkpoints.

An action has `query_id`, `kind` (`route` or `tile_patch`), `expected_edge_ids`, and
positive integer `cost_units` reserved upfront. Route actions also have directed
origin/destination node IDs agreeing with their expected path. The cost contract
must be fixed before evaluation, rather than optimized from held-out charges.

A response is identified by `query_id` and exact `requested_at`, with `available_at`,
status `SUCCEEDED`/`FAILED`, optional `reported_cost_units`, and actual `observations`.
An observation has `edge_id`, `start_fraction`, `end_fraction`, `raw_speed_level`,
`collected_at` and `available_at`. Collection must follow its request; response
observations share download availability. A reference checkpoint has `at` and its
actual observations collected at that checkpoint. No nearest-time lookup is used.

`recorded_reviewed` mode additionally requires each observation's `direction_evidence`
and `source_payload_sha256`. These fields preserve the reviewed-source contract;
their presence alone does not establish valid evidence. Unmatched spatial candidates
from B07 are not acceptable directed observations.

For reviewed partial observations from B07, normalized fractions are
`edge_start_m / edge_geometry_length_m` and `edge_end_m / edge_geometry_length_m`,
using its topology-oriented geometry. Group actual records by their acquisition
attempt and run identity; retain the original collection/availability metadata.
For the tile backend, use deduplicated **actual tile-patch actions** and their costs.
Do not copy one patch's response into multiple separately priced route responses.
This replay does not automatically invent an action-response history from the current
unmatched captures or from expected path coverage.

A defensible real comparison still needs an independently collected response/reference
schedule. Sparse action-response availability can bias comparisons; missing recorded
responses are disclosed, not counterfactually supplied. Record reference collection
expense separately from virtual policy spending. Weather is absent from these two
baseline policies; weather acquisition and later ML features require their own
availability-safe contract and end-to-end cost accounting.

B08 real data collection, source/direction validation and B10/B11 labels/training
remain open. This engine is ready for those inputs; it does not claim they exist.
