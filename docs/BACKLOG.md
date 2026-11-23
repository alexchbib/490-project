# Combined project backlog

Planning baseline: 9 November 2026. Both original projects and the remaining offline
course implementation are now present locally. Ticket statuses distinguish working
code/synthetic demonstrations from real-data evidence that is still missing.
No additional backlog tickets, paid collection or recurring jobs were added.

**Goal:** monitor a fixed Greater Beirut road network by selecting useful ordered
source–destination pairs and predicting when their observations need refreshing.
Keep the ML task focused on refresh need, using past observations, history and
weather. Compare quality across several budgets to identify useful operating points.

**Course scope:** one directed road graph, one simple classifier, understandable
selection heuristics, chronological validation and reproducible comparisons. A GNN,
traffic reconstruction and a production deployment are optional extensions.

## Existing work to retain

| Existing component | Reuse | Remaining gap |
| --- | --- | --- |
| Teammate's OSM graph builder and exports | Road topology, geometry, static attributes, routing | Common boundary, preservation audit, versioned import |
| Four sample routes | Routing sanity checks | Automatically generated and selected endpoints |
| Current Apify traffic/weather collectors | Capture logging, local samples, batch caps and resume | Literal A→B collection requires a suitable source; tiles remain a distinct backend |
| Current normalizer and feature builder | Availability-aware labels, core/history/weather features | Match observations to versioned road edges |
| Current trainer | Constant baseline, small Random Forest, chronological selection | Repeated real data and validated inputs |
| Synthetic experiment | Policy-state isolation, endpoint/timing comparisons | Real graph, route contracts, sparse reference support and realistic costs |
| Current map and coverage audit | Visualization and spatial diagnostics | Graph-edge observations, selected routes and evaluation outputs |

Priorities: **P0** = foundations; **P1** = core course experiment; **P2** = final
presentation. P2 work is still part of the course deliverable. All tickets are
planned unless their existing components or implementation status are identified below.

## Prioritized tickets

### B01 — Agree the common experiment contract

- **Status:** implemented interfaces are documented in [GRAPH_FOUNDATION.md](GRAPH_FOUNDATION.md),
  [GRAPH_REPLAY.md](GRAPH_REPLAY.md), and [COURSE_EXPERIMENT_PLAN.md](COURSE_EXPERIMENT_PLAN.md).
  Graph versions, ordered queries, actual partial observations, availability, fixed
  target, native categories and separate acquisition/replay spending are enforced.
  Default quality thresholds are illustrative, not professor-assigned requirements.
- **Priority:** P0. **Dependencies:** none.
- **Work:** fix the target extent, monitored unit, observation schema, traffic
  categories, graph/query versions, cost units and quality metrics. Include seaside,
  Khalde, Nahr el Kalb and the eastern suburbs. Distinguish measured observations,
  collection age and unavailable provider observation times.
- **Done when:** the team shares a short schema and experiment specification;
  omitted target roads count as unknown. Operating budgets are swept rather than
  assumed fixed. Reference acquisition has a separately bounded spending plan.
- **Suggested stream:** joint integration decision.

### B02 — Validate the observation source and its permitted use

- **Status:** technical/source assessment documented in [APIFY_INTEGRATION.md](APIFY_INTEGRATION.md).
  The Actor is tile-based; weekly patterns are not dated history. Traffic direction,
  physical observation time and permission for this retention/ML/display use remain
  unverified. The complete course workflow therefore uses the already scoped
  synthetic fallback. Real-data source acceptance cannot be supplied by code alone.
- **Priority:** P0. **Dependencies:** B01.
- **Work:** establish whether the source accepts A→B, returns route geometry and
  interval traffic, supports the needed geography, and permits the intended history,
  ML and display use. Document request cost and failures. The current Apify actor
  accepts tiles; it does not become a route API by assigning endpoints to it.
- **Done when:** saved representative responses or approved research fixtures define
  the acquisition contract and limitations. If only total route duration is available,
  record observations at route level; never assign that duration to every graph edge.
  If no suitable source is available, explicitly scope the course experiment to
  approved data or simulation rather than claim a validated live citywide system.
- **Suggested stream:** collection/data.
- **Source notes:** [Google traffic intervals](https://developers.google.com/maps/documentation/routes/traffic_on_polylines),
  [Maps Platform terms](https://cloud.google.com/maps-platform/terms), and
  [Routes policies](https://developers.google.com/maps/documentation/routes/policies).
  Technical API capability alone does not establish permission for ML use.

### B03 — Import and validate a frozen real road graph

- **Status:** loader and offline audit implemented in `road_graph.py` and
  `audit_graph.py`, with preservation/versioning tests and generated map/report.
  Northern-boundary expansion and an upstream pre-cleaning preservation audit remain
  open; the current export cannot supply roads already removed by its builder.
- **Priority:** P0. **Dependencies:** B01.
- **Work:** reuse the teammate's exports/builder through a loader; reconcile the
  boundary, especially the north. Audit removed strongly connected components,
  self-loops and parallel roads. Keep a full monitoring target even if routing uses
  a smaller routable component. Preserve one-way direction and parallel-edge identity.
- **Done when:** a graph report and map show the target, retained/excluded roads,
  coordinate system, lengths and usable routing components. Every observation can
  reference `(graph_version, edge_id)`. Graph rebuilds cannot silently reuse old IDs.
- **Suggested stream:** graph/spatial.

### B04 — Generate candidate source–destination pairs automatically

- **Status:** offline baseline implemented in `route_candidates.py`, with versioned
  files, static map, reachability and uncovered-road reports. Defaults produce 30
  anchors / 870 directed paths, covering only 17.4% of exported target full-edge
  length. A bounded [coverage-driven expansion](ROUTE_EXPANSION.md) now retains all
  870 parent queries and adds 1,000 local/corridor queries, increasing the expected
  pool ceiling to 41.7%. More coverage and the northern graph gap remain open;
  see [ROUTE_CANDIDATES.md](ROUTE_CANDIDATES.md). B05's static selector is implemented.
- **Priority:** P0. **Dependencies:** B03.
- **Work:** choose geographically distributed candidate junctions automatically,
  including important corridors. An initial example is 30 anchors and 870 ordered
  pairs. Compute expected paths offline; do not pay to query every candidate merely
  to generate the pool. Record unreachable pairs and roads absent from all paths.
- **Done when:** a reproducible candidate file and map show endpoints, expected edge
  coverage and uncovered roads. A→B differs from B→A. The pool is generated without
  consulting final test traffic and its size/geographic constraints are documented.
- **Suggested stream:** graph/spatial.

### B05 — Implement and benchmark spatial endpoint selection

- **Status:** offline weighted selection and seeded random comparison implemented
  in `optimize_routes.py`, with graph/region/query-version checks, explicit unit-cost
  assumptions or supplied additive integer costs, maps, geographic diagnostics and
  separate full-target/pool-relative coverage curves. See
  [ROUTE_OPTIMIZATION.md](ROUTE_OPTIMIZATION.md). Global optimality, actual source
  costs, broader candidate coverage and dynamic refresh optimization remain unproven.
  The expansion benchmark also compares the original and expanded pools at the same
  hypothetical query allowances and unchanged whole-target denominator.
- **Priority:** P0. **Dependencies:** B04.
- **Work:** select pairs using marginal weighted road coverage per acquisition cost;
  remove already covered road benefit after every choice. Start with road length as
  weight and report geographic balance. Compare against seeded arbitrary pairs at
  equal allowances and candidate-pool size where applicable.
- **Done when:** selected A/B pairs and coverage-versus-allowance plots exist. Tests
  cover overlap, direction, budget exhaustion and infeasible coverage. The output
  states optimality only within demonstrated bounds; greedy remains a heuristic.
- **Suggested stream:** graph/spatial with evaluation.

### B06 — Add the chosen acquisition adapter

- **Status:** the [tile-backed corridor adapter](ROUTE_ACQUISITION.md) is implemented
  in `route_acquisition.py`: saved selected paths become deduplicated tile patches,
  with whole-selection tile-limit checks, shared monetary reservations and existing
  explicit execution/resume handling. Fixture-tested normalization stores actual
  returned intervals, failures, availability and usage separately from expected
  graph coverage. A real 20-route preview needs 25 radius-2 runs / 625 tile units;
  no new live collection was executed. Literal A→B source feasibility, B02 permission/
  accuracy validation, provider-price calibration and B07 matching remain open.
- **Priority:** P0. **Dependencies:** B01, B02; B04 for chosen pair IDs.
- **Work:** retain the existing run metadata/cap/resume patterns and normalize the
  chosen source's responses. Record intended endpoints, actual returned path, source
  timestamps if available, collection/availability times, failure and cost.
- **Done when:** fixture-based execution exercises the same schema as a successful
  source response. Missing/failed data never becomes free flow. Discovery and retry
  costs are included. Existing tile capture behavior remains usable separately.
- **Suggested stream:** collection/data.
- **Tile-backed option:** an A→B path can define a corridor whose tiles are fetched.
  Name this mode explicitly; deduplicate same-round tile requests, count all reliably
  returned road observations and charge actual requests/overhead. Do not equate one
  corridor with one paid query. A literal route-query backend is preferred if feasible.

### B07 — Match actual observations to the road graph

- **Status:** [offline matching and explicit review](GRAPH_MATCHING.md) implemented
  in `map_matching.py` / `match_traffic.py`. Actual intervals are split into partial
  fragments; distance/alignment checks preserve opposing/parallel candidates and
  ambiguity. Version-bound reviews with traffic-direction evidence can export
  nonconflicting directed fragments. A 500-observation real-capture pilot generated
  6,959 fragments with spatial candidates for 87.6% of source length; this is not
  matching accuracy. No real direction reviews were supplied, so confirmed directed
  observations remain zero. Manual/source validation, tolerance calibration and a
  reviewed accuracy sample remain open; expected paths never become observations.
- **Priority:** P0. **Dependencies:** B03, B06.
- **Work:** map actual returned geometry/traffic intervals to graph edges, considering
  direction, parallel roads, partial coverage and ambiguity. Provider routes can differ
  from the expected OSM path; update only actual reliably observed edges.
- **Done when:** a small manually reviewed sample and matching-quality report exist;
  unmatched/ambiguous data remains explicit. Expected candidate coverage and confirmed
  response coverage are stored separately. Static speed limits remain separate from
  observed traffic. Wrong-city/invalid geometries are rejected before publication.
- **Suggested stream:** graph/spatial and collection/data integration.

### B08 — Collect a repeated reference dataset

- **Status:** the study exports a fixed 14-day subset reference proposal and a
  real-capture inventory. Existing real traffic captures still cover one local date;
  a successful weather run does not supply usable weather variation. No new runs
  were started. Actual repeated independent reviewed observations and an explicit
  acquisition cap remain required; synthetic dates do not complete this evidence ticket.
- **Priority:** P1. **Dependencies:** B02, B06, B07; preliminary schedule from B04/B05.
- **Work:** choose a feasible reference schedule independent of the learned policy.
  Revisit consistent roads/routes across times and days and collect shared, cached
  Beirut weather. Preserve availability times, missingness, failures and costs.
- **Done when:** a dated dataset report quantifies roads, repeated observations,
  temporal/geographic coverage, class balance, weather variation and total acquisition
  expense. The current trainer requires 7 training days / 3 validation days and
  target-count floors before learned candidates are eligible; reserve later dates
  for final tests. These minimums do not guarantee sufficient evidence.
- **Suggested stream:** collection/data; all streams review dataset quality.
- **Scope fallback:** if repeated full-region reference data is unaffordable, run a
  geographically balanced subset study and label it as such. Do not claim its
  freshness/error rates apply to every Beirut road.

### B09 — Build real-graph replay with fixed and age-based baselines

- **Status:** [real-graph replay and baseline benchmark](GRAPH_REPLAY.md) implemented
  in `graph_replay.py` / `replay_graph.py`, with partial-range caches, independent
  ledgers, delayed/failed/missing responses, hidden-reference evaluation and explicit
  reference-gap bounds. A reproducible synthetic traffic fixture uses selected
  real-graph A→B paths; its report preserves all 20,237 target edges. This validates
  scheduling mechanics only. Real evaluation still needs B02/B07 direction/source
  validation and B08 independently collected repeated observations; no learned model
  or real-data savings result is claimed.
- **Priority:** P1. **Dependencies:** B01, B04, B06 observation schema; B08 for real runs.
- **Work:** adapt the synthetic replay structure to versioned real edges, actual
  acquisition coverage, response availability and missing reference observations.
  Implement fixed rotation and oldest-first. Development can start with small fixtures
  while data collection proceeds. Track each policy's budget independently.
- **Done when:** skipped reference observations never enter policy features/cache;
  tests cover zero budget, costs, delayed/missing responses, cold start and overlap.
  Reference availability is reported, and unknown policy roads are not dropped from
  the evaluation target. No interpolation is passed off as measured reference truth.
- **Suggested stream:** evaluation.

### B10 — Prepare availability-safe labels and compact graph-edge features

- **Status:** implemented in `graph_features.py` / `prepare_graph.py`. Fixed graph
  cells require complete uniform observed support; gaps, mixtures and conflicts
  are excluded. Cache variants share one target weight. Preparation/inference use
  the same 6/9/13 core/history/weather features with past-only joins; IDs are metadata.
  The demo prepared 192,450 variants / 49,856 distinct targets over 14 synthetic days.
  Real inputs remain dependent on B02/B07/B08.
- **Priority:** P1. **Dependencies:** B01, B07; B08 for real data.
- **Work:** adapt existing labels to stable edge IDs. Predict whether a cached category
  differs from a later observed category. Use core age/category/time features, then
  supported prior-day history and weather. Keep stale/missing weather explicit.
- **Done when:** dataset checks show no target traffic, future weather or post-decision
  data in features. Train/validation/test use common chronological boundaries across
  roads. Cache variants and duplicate source fragments do not masquerade as independent
  observations. Constant features and unsupported weather/history effects are reported.
- **Suggested stream:** ML.

### B11 — Train and validate the first learned refresh classifier

- **Status:** implemented in `train_graph.py`, reusing the constant prior, regularized
  small forest, evidence floors and validation-only simplicity rule. The synthetic
  demo selects the core candidate, then scores final test after model/operating-point
  selection freeze: Brier 0.210 versus 0.245 for the prior. This is synthetic evidence,
  not a trained/validated real Beirut model; demo weather inputs are all missing.
- **Priority:** P1. **Dependencies:** B08, B10.
- **Work:** reuse the constant prior and small regularized Random Forest. Compare
  core, history, and weather additions using validation dates, with a modest search.
  Keep test dates untouched during feature/model/threshold selection.
- **Done when:** versioned artifacts record features, graph version, data dates and
  probability metrics. Report Brier/calibration and class prevalence. A baseline-only
  result remains an honest outcome; raw accuracy is not evidence of success on the
  current heavily unchanged dataset. A weather benefit is claimed only if supported.
- **Suggested stream:** ML.

### B12 — Connect learned refresh priorities to A→B selection

- **Status:** implemented by `graph_model.py` and learned graph replay. Marginal
  importance × refresh probability/cost uses selected available cache state only.
  Unknown/mixed and very old cells have explicit safeguards; the oldest sentinel
  consumes the same allowance. In-flight/same-round overlap cannot earn benefit
  twice. Artifact graph/schema/data-mode and training-cutoff checks prevent synthetic
  to real or backwards-in-time application.
- **Priority:** P1. **Dependencies:** B05, B09, B11.
- **Work:** score each pair by marginal road importance × predicted change probability
  divided by cost. Handle unknown and very old observations explicitly, with a
  budgeted sentinel/age safeguard. Charge all safeguards to the same allowance.
- **Done when:** selected pairs respond to observation state, ML probabilities and
  remaining budget; overlap is counted once for benefit. The loop uses only selected
  observations and actual response coverage. It reports infeasible freshness targets
  rather than promising complete coverage at an insufficient budget.
- **Suggested stream:** ML and evaluation.

### B13 — Run the controlled budget sweep

- **Status:** `course_study.py` compares optimized and three predeclared seeded
  arbitrary pools × fixed/oldest/model timing at common allowances/reference. Model
  choice and validation operating-point selection freeze before test scoring. Reports
  include actual reservations, failures, partial support, reference gaps and full-target
  unknowns. Declared demo quality requirements are infeasible; no best budget is
  invented from test results. Real monitoring savings remain unestablished.
- **Priority:** P1. **Dependencies:** B05, B09, B12; held-out reference data from B08.
- **Work:** compare arbitrary/optimized endpoints × fixed/ML timing on a common
  target, candidate construction, source and reference period. Include oldest-first
  as a simple timing baseline. Sweep several allowances, such as 10/25/50/75/100%
  of full fixed polling. Use seeded arbitrary pools and record actual consumption.
- **Done when:** plots/tables report unknown/disagreeing target fraction at reference
  checkpoints, collection-age distributions, measured coverage, and actual cost.
  Match comparison budgets, include failures/weather, disclose reference acquisition
  expense separately from virtual replay spending, and report reference gaps.
  Choose a quality threshold or operating point using validation, then report it on
  test dates; do not select the best budget using final test results.
- **Suggested stream:** evaluation with ML review.

### B14 — Present the graph, selected queries and observation state

- **Status:** implemented in `study_map.py` and the existing Leaflet viewer. Saved
  study imports show unknown roads, retained source fragments, expected paths, A/B
  markers, collection age and reservations in separate layers. Synthetic replay is
  prominently labeled. Grey unknown/stale differs from observed white low congestion.
  The standard local capture view remains available.
- **Priority:** P2. **Dependencies:** B03, B05, B07; B13 for result views.
- **Work:** extend the existing local map to show the reference road network, selected
  A/B markers and paths, collected congestion, collection age, unknown/unmatched roads
  and acquisition usage. Provide a saved replay/demo mode where useful.
- **Done when:** users can distinguish road class from traffic condition, expected
  paths from actual observed roads, and stale/unknown data from free flow. No predicted
  congestion is painted as observed traffic. The basemap/display matches source terms.
- **Suggested stream:** presentation/UI after core contracts stabilize.

### B15 — Package a reproducible course report and demo

- **Status:** the combined command produces saved inputs, feature/model metadata,
  comparisons, query logs, map import and `COURSE_REPORT.md`; reproduction and real-data
  limits are documented in [COURSE_EXPERIMENT_PLAN.md](COURSE_EXPERIMENT_PLAN.md).
  The full default run and 134 Python / 12 viewer tests pass. Generated artifacts
  remain local/ignored; no publication, paid collection or deployment occurred.
- **Priority:** P2. **Dependencies:** B13, B14.
- **Work:** document the problem, graph/source contracts, endpoint-selection heuristic,
  ML labels/features, split dates, baselines, costs, results and limitations. Provide
  commands and accessible approved fixtures/data so the experiment can be reproduced.
- **Done when:** one documented workflow reproduces the comparisons without accidental
  paid calls, secrets or overwritten raw data. Conclusions distinguish spatial gains
  from timing gains, subset results from citywide evidence, and observed results from
  synthetic demonstrations. Report model underperformance as well as improvements.
- **Suggested stream:** whole team; one integration owner.

## Milestones

The offline implementation is complete through the course demo/report. Remaining
acceptance evidence is confined to existing tickets: B02 real source acceptance,
B03 northern/upstream graph completeness, B07 independent direction/matching review,
and B08 actual repeated collection. Real-data conclusions in B11/B13 depend on those
items. Synthetic demonstrations do not close them. No further implementation scope
is proposed here.

| Milestone | Tickets | Demonstrable result |
| --- | --- | --- |
| M1: endpoint optimization on the real graph | B01, B03–B05 | Automatically selected A/B pairs and a spatial coverage curve; can progress without new paid data |
| M2: reliable graph observations | B02, B06–B08 | Validated acquisition contract, matched observations and a repeated reference dataset |
| M3: the course experiment | B09–B13 | Simple baselines versus learned priorities across budgets on held-out data |
| M4: presentation | B14–B15 | Map demo, reproducible results and report |

M1 does not establish traffic accuracy. M2 source feasibility can proceed in parallel
with M1. Do not wait for collection to finish before implementing replay and feature
code against agreed fixtures. Do not claim M3 real-data validation until reference
availability and temporal splits support it.

## Suggested parallel work for four teammates

| Stream | Initial work | Integration handoff |
| --- | --- | --- |
| Graph/spatial | B03–B05 | Frozen graph and query/coverage schema |
| Collection/data | B02, B06; plan B08 | Timestamped raw responses and actual observation contract |
| ML | B10 code/fixtures; B11 once data exists | Versioned refresh probabilities for graph edges |
| Evaluation | B09 with fixtures; design B13 | Shared policy interface, cost accounting and metrics |

Agree B01 together first. Review the B07 observation-to-edge handoff jointly. Assign
B14 after the interfaces settle and B15 across the group. These are role suggestions,
not assignments made on anyone's behalf.

## First three implementation tasks

1. Agree B01 and start B02 source feasibility in parallel with graph work.
2. Implement B03's graph loader and boundary/preservation report.
3. Implement B04/B05 and review the generated endpoint/coverage map.

## Optional extensions after the course experiment works

- Exact maximum-coverage solver on a small candidate pool to assess greedy quality.
- Freshness-aware neighboring-road features, tested as an ablation.
- Multiple candidate paths/waypoints and periodically refreshed route expectations.
- Persistent live daily ledger, scheduling service, database, deployment and alerts.
- GNN reconstruction of missing traffic, only as a separately scoped prediction task.

**Completion criterion:** a demonstrated, reproducible tradeoff between collection
cost and monitoring quality, with genuine endpoint selection and a defensible
assessment of whether ML improves refresh timing. Global optimality is not assumed.
