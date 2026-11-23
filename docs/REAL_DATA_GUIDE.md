# Connecting Google Maps and training on real observations

> Historical guide for the original toy/official Routes path. The current Apify
> workflow uses [road-section monitoring](MONITORING_SECTIONS.md) and the
> [regional collector](REGION_PLAN.md). Keep this guide for that optional transport;
> its instructions are not prerequisites for using the current collector.

## 1. Establish the observation you can collect

This prototype assumes a query reveals categories on its directed path. The official
Routes API can return a polyline plus traffic intervals (`NORMAL`, `SLOW`, `TRAFFIC_JAM`).
Test a few selected Beirut A→B and B→A requests to check what they actually return.
Traffic-aware polylines have different billing from basic route results. Confirm
current quotas, applicable charges, and permitted retention/use before building the
reference collection. Free allowances do not imply unlimited collection.

Documentation:
- https://developers.google.com/maps/documentation/routes/traffic_on_polylines
- https://developers.google.com/maps/documentation/routes/usage-and-billing
- https://developers.google.com/maps/documentation/routes/policies

`traffic_sensing/google_maps.py:fetch_traffic_route(origin, destination)` is an optional
HTTP transport, using `GOOGLE_MAPS_API_KEY` from the environment. Coordinates are
`(latitude, longitude)`. Enable the API and restrict your key appropriately. No API
request is made by the demo. Do not put a key in source control.

If you choose browser extraction instead, implement the same observation contract
from what you can reliably extract. This repository does not implement browser
automation or claim that screenshots expose the API's structured interval data.

If your source returns **one total A→B duration only**, change the monitored unit to
the OD route. Train labels from changes in that duration, choose a meaningful change
threshold, and evaluate route freshness/error. Do not assign that duration or an
inferred congestion category to every underlying road. Edge-coverage optimization
requires genuinely observed path-interval information.

## 2. Replace the toy geography

Replace `make_network()` in `traffic_sensing/core.py` with a real directed Beirut road
graph, stable edge IDs, coordinates, and a manageable set of endpoint candidates.
Maintain direction, one-way restrictions, and parallel roads; a real network may
need a MultiDiGraph rather than the toy DiGraph.

Replace shortest-grid candidate paths with **actual returned route geometry**.
Decode the polyline, interpret interval indexes, and map-match intervals to directed
road edges. Do not equate polyline vertices with junctions. Handle partial edge
coverage and unmatched/ambiguous intervals; leave those roads unknown.

Store coverage per response. A returned path can change, so the scheduling coverage
table is an expectation until confirmed by the actual observation. Establish a
policy for alternate paths and optional waypoints if monitoring specific corridors.

## 3. Implement a live collector and logging

Implement the `Collector` protocol in `traffic_sensing/data.py`:

```python
def collect(query, step) -> dict[int, int]:
    # Resolve endpoints to coordinates.
    # Call fetch_traffic_route(...), or your chosen permitted collector.
    # Match the ACTUAL returned geometry and traffic intervals to road IDs.
    # Return only reliably observed edges: {edge_id: category_code}.
    ...
```

Keep acquisition code outside the scheduler. Log request ID, intended endpoints,
request/response timestamps, status, resource cost, actual observed edge IDs,
category, and weather's observation/availability timestamp. Store geometry/raw
responses only as permitted. Distinguish intended from actual coverage.

Before live operation replace the simulation's cost model and loop: reserve budget
before calls, account for attempts and retries, enforce deadlines/concurrency limits,
process delayed responses, and use real timestamps for observation ages. The current
`allowance()` is a simulation pacing example, not a billing enforcement mechanism.

## 4. Collect a reference period independently of the learned policy

Use a small pilot network and a regular, feasible schedule before learning one.
Example normalized table after reliable map matching:

```text
timestamp,edge_id,category,rain,query_id,observed_at,available_at,status
2026-11-02T08:00:00+02:00,17,1,0,q12,...,...,success
```

Only mark an edge observed if the source actually supplied its condition. Missing
rows remain missing; don't turn collection failures into `NORMAL`. Reference labels
measure agreement with Google observations, not independent physical ground truth.

Replay needs reference observations for skipped actions at evaluation timestamps.
If your pilot is sparse, restrict evaluation to a well-observed subnetwork/period,
report reference availability, and disclose unresolved periods. Do not interpolate
hidden labels and then report them as measured truth. Budget the reference collection
separately from the simulated policies' usage.

## 5. Train the scrape-decision model

The demo already trains and saves a Random Forest **on synthetic data**. Do not deploy
that artifact as a trained Beirut model. The synthetic rain/traffic relationship is
invented for the experiment; real data must establish whether weather helps.

For real training:

1. Replace `synthetic_reference()` in `experiment.py` with a real-data loader, and
   replace `make_network()` with the real graph/candidate loader. Align timestamps
   and edge IDs, and validate all values. Current code expects a complete reference
   matrix; add a missing-reference mask throughout training/evaluation for sparse data.
2. Split by common date boundaries for all roads: early training, later validation,
   final untouched test. Use enough days to assess weekday/weekend variation;
   the demo's 7/2/3 split is illustrative, not a data sufficiency claim.
3. Use `training_examples()` as the replay pattern: vary collection schedules and
   compute features using only observations available before each decision. Modify
   age calculations if data is not exactly on a 15-minute grid. Neighbor observations
   currently retain their last values even when old; consider their ages/missingness.
4. Label known cached observations 1 if the current reference category differs,
   otherwise 0. Train only where a genuine current reference label exists. For
   duration-based monitoring use a predefined absolute/relative change threshold.
5. Fit on training data. On validation, compare probability quality with the constant
   prevalence baseline, and tune model/sentinel/age settings using monitoring outcomes
   at your intended budget. Validation replay states should include those generated
   by candidate deployment policies, not only random sampling.
6. Freeze settings and compare all four combinations of endpoint selection and timing
   on the final reference period. Report actual queries, outdated information,
   freshness, and day-to-day variation. Add incident delay/recall only after defining
   incident onset, duration, and matching rules. Those metrics are not yet implemented.
7. Save the real model together with feature order, time units, category definitions,
   road graph version, training dates, data provenance, and validation results.

Candidate endpoint selection itself must not use test traffic. It's currently based
only on static graph coverage; real route discovery has acquisition costs too.

## 6. Move from replay to a monitor

Replace the finite replay iterator with a persistent timer/worker and a database.
At each decision use the latest successfully received observations, score refresh
needs, select affordable queries, collect, and update only actual returned roads.
Persist budgets and state across restarts. Display condition, observation timestamp,
age, and unknown/stale status. Do not show predicted congestion: this project predicts
the need for collection. Retain sentinel checks to detect unexpected changes.

Keep the offline evaluator separate. A live scheduler alone cannot tell you what it
missed on roads it never queried; retain an independent evaluation strategy.
