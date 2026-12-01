# Beirut City-Scale Traffic Sensing Under Hard API Budgets

**EECE 490 research project · American University of Beirut · November 30, 2026 freeze**

Alex Chbib, Sarmad Osman, Raymond Masri and Ricardo Ghossoub

**Start with the [experimental evidence index](results/README.md).** A Beirut fleet dispatcher deciding which corridors need another travel-time check has two different problems. An old estimate on a monitored route can be refreshed with a call. An unmonitored street may have no informative neighbor at any price within the selected fleet. We measure those decisions separately and then replay them together. The intended research community is urban sensing, transportation systems and budgeted information acquisition.

At 35% of full calls on the monitored fleet, optimized fixed rotation and learned polling both met our *study* limits of 25% outdated-or-unknown road time and 15 seconds conditional leg ETA MAE. Fixed rotation caught more changes within an hour. Withholding roads changes the decision substantially. Even a full source cache leaves gaps in spatial support. A dispatcher can use this evidence to choose a monitoring budget or request direct confirmation. The study has no dispatcher field trial or validated safety-critical ETA threshold.

## Questions and controls

| Question | Explanations the experiment distinguishes |
|---|---|
| What buys additional road coverage per call? | Longer routes, less repeated travel and changing the route through intermediate waypoints can all help. Hold endpoints and selection order fixed to isolate rerouting. |
| Does learning when to refresh improve on rotation? | A lower probability error could identify more material changes, or route rotation could already buy comparable freshness. Give both the same number of calls and inspect missed events as well as ETA error. |
| Can nearby roads substitute for polling? | A citywide slowdown can make even unrelated roads correlate. Compare citywide, class and graph predictors on the same targets. Test calibration separately because it uses past target readings. |
| Does a sparse polling cache still support inference? | The available neighbors can get older or disappear. Keep the spatial estimator fixed, exclude overlapping roads and compare both answer coverage and matched-case error. |

Forecasting from permanent sensors and scheduling the reacquisition of changing data are established problems. Here one paid action observes several adjacent legs, provider routing can divert, and the same observation can support several estimates. The controlled waypoint ablation and coupled cache replay test what follows from those properties. [Research context and primary references](docs/LITERATURE_AND_PRODUCT_REVIEW.md)

## From route design to a dispatcher query

```mermaid
flowchart LR
    G[Versioned directed OSM graph] --> A[Stage A route selection]
    A --> C[Configured corridor fleet]
    C --> R[Scheduled reference collector]
    R --> P[Pinned responses, timestamps and weather]
    P --> Q[Geometry and identity checks]
    Q --> B[Stage B chronological polling replay]
    B --> K[Budgeted source cache]
    K --> I[Stage C withheld-road estimate or unknown]
    Q --> S[Same-sweep and calibrated research benchmarks]
    Q --> D[Offline API and archived map]
```

The graph builder consolidates intersections within 15 m while protecting grade-separated structures, keeps the largest strongly connected drivable component, and chooses the shortest parallel directed edge. This makes routing reproducible but can discard alternative carriageways and disconnected local streets. The saved graph contains 11,476 nodes, 27,695 directed edges and 3,485.11 directed km. OSM speed tags and road-class defaults provide static free-flow times. Opposing directions count separately in directed coverage. [Graph construction](build_beirut_network.py) · [Graph audit](docs/GRAPH_FOUNDATION.md)

The externally scheduled GitHub Actions collector requests a configured multi-waypoint route per call and records provider, corridor version, request and availability times, response geometry and shared weather. Stage B scheduling runs offline. The pinned archive contains **148 compatible sweeps, 64,084 leg readings and 58,400 geometry-usable readings** from November 24–30. Of the rest, 4,076 diverted and 1,608 were uncertain. The audit checks path direction, checkpoint alignment and overlap in both directions. A missing raw leg is uncertain. The first and last days are partial. Of the compatible weather records, 126 were dry and 22 missing. [Collector](.github/workflows/collect_beirut_corridors.yml) · [Geometry audit](traffic_sensing/corridor_audit.py) · [Freeze and version identifiers](results/README.md)

In a separate November 28 cross-check, provider travel-time correlation was 0.976 across ten routes and 0.986 across the eight passing the distance-agreement rule. Mapbox was slower by 6.14 km/h on average on the matched routes. Similar distances can conceal different paths. Both providers can blend current and typical conditions. Neither measures physical ground truth here. [Paired corridor evidence](presentation_kit/tables_csv/google_vs_mapbox_corridors.csv)

## Stage A · Where to query

At **30 hypothetical calls**, greedy selection from the uniform waypoint pool covered **314.29 unique directed km**, versus **194.63** for random selection. The 119.66 km difference consists of 95.40 more traversed km and 24.26 fewer repeated km. Across five paired seeds the gain ranged from 102.65 to 135.36 km. Holding the *direct greedy endpoint pairs and order* fixed, waypoint rerouting gained only 2.03 km on average (−0.63 to +4.87) and lost 0.65 percentage points of arterial coverage. Greedy reselection after rerouting gained 7.63 km over direct uniform greedy. Route selection explains much more of the difference than adding pins alone.

At 30 calls, biasing direct greedy endpoints toward arterials gained 2.91 percentage points of arterial reach and lost 29.57 unique km. Within the curated production pool greedy covered 264.47 km versus 228.56 for random. The complete 61-route pool has a 407.29 unique-directed-km ceiling. This is planned graph coverage. The controlled benchmark budgets are **1, 5, 10, 20, 30, 40, 80**. Historical 61-call presentation comparisons used a different run. [Paired ablations and five-seed ranges](results/stage_a/report.md) · [Per-seed CSV](results/stage_a/coverage_by_budget.csv)

![Planned directed and arterial coverage across query budgets and seeds](results/stage_a/coverage_by_budget.png)

## Stage B · When to refresh

A change requires at least 15 seconds difference and either a 20% duration shift or a tier change with at least 0.18 ratio shift. Training-only overnight medians, low percentiles or static fallback define per-leg free-flow baselines. Prior observations at lags 1, 2, 4 and 8 generate 227,527 examples from 57,992 targets. Lag variants share unit weight per target. Models fit November 24–27, validation uses November 28 and the test covers 37 sweeps on November 29–30. Cache features exclude unreturned observations. Closed-loop replay scores the available cache, charges on dispatch and queues arrivals at their recorded times.

The model ladder compares a constant prior, logistic regression, random forest and histogram gradient boosting with core, history and weather inputs. Selection uses validation Brier score, preferring the simplest candidate within the larger of 0.002 or the best candidate’s daily standard error. There is only one validation day. **hist_gbdt__core** uses nine features and scored 0.16306 validation Brier versus 0.21630 for the prior, and 0.16010 versus 0.23516 on test. Better probability predictions alone do not establish a better polling policy. [Model table](results/stage_b/model_comparison.csv) · [Calibration evidence](results/stage_b/calibration_bins.csv)

| Policy at 790 / 2,257 calls | Outdated or unknown | Conditional ETA MAE, s | Changes caught within 60 min |
|---|---:|---:|---:|
| Random fixed rotation, five seeds | 21.78% | 10.86 | 55.51% |
| Optimized fixed rotation | 19.59% | 10.76 | 55.28% |
| Peak-hour rotation | 30.94% | 14.51 | 54.43% |
| Length-weighted oldest first | 24.44% | 13.29 | 44.36% |
| Historical change | 25.66% | 14.40 | 47.28% |
| Optimized ML with three-hour sentinel | 19.53% | 9.95 | 50.70% |
| Greedy hindsight reference | 14.22% | 8.74 | 68.49% |

Reference readings support **91.69%** of length-weighted evaluation time. Unknown cache time counts as outdated on that support. ETA error requires both a usable reference and a cached answer. The reference holds sampled traffic constant between sweeps, capped at six hours. Full polling returns the reference itself after response latency, giving **rounded** 0.00 s error, yet just 70.25% of supported road time has a reading at most an hour old. The denominator for within-hour detection is all 2,225 sampled changes. Mean delay is conditional on detection before the next material change. At 35% it was **36.3 min ML versus 36.8 fixed**. The earlier 18.7% improvement is superseded. The greedy oracle sees the current reference and is a diagnostic comparator.

35% is the lowest tested allowance meeting both study limits for fixed rotation and ML. For a freshness-sensitive monitored fleet, 50% fixed (1,129 calls) gives 10.82% outdated and 51.25% fresh within an hour. At 75% ML (1,693 calls), 3.86% was outdated. Daily quotas assume the replay’s observed slots, including the partial last day. [Complete policy comparison](results/stage_b/policy_comparison.csv) · [Split, labels and denominators](results/stage_b/report.json)

![Stage B budget, outdated rate and conditional ETA error](results/stage_b/budget_tradeoff.png)

## Stage C · What can an unpolled road tell us?

| Zero-shot research method | Ratio MAE | Speed MAE, km/h | Exact tier | Within one tier |
|---|---:|---:|---:|---:|
| Citywide mean | 0.5773 | 6.90 | 51.3% | 88.7% |
| Road-class mean | 0.5398 | 6.57 | 53.5% | 91.6% |
| Graph weighted interpolation | 0.5083 | 6.13 | 58.0% | 93.2% |
| Residual HistGBDT over graph interpolation | 0.4229 | 5.14 | 65.0% | 96.7% |

These are 58,400 held-spine observations scored in clipped static graph ratio units (0.5–6). Five spatial folds share dates. Excluding source legs sharing directed edges prevents direct reuse, although other spines can still traverse the reverse carriageway. The combined experiment tightens that exclusion. Five folds on shared dates supply no evidence for unseen-day generalization. Beyond 1.5 km the plain graph estimator had lower ratio error than residual boosting (0.4005 versus 0.4216, 1,628 observations). [Zero-shot CSV](results/stage_c/model_comparison.csv) · [Distance bins](results/stage_c/distance_decay.csv)

**Calibrated virtual sensors answer a different question.** Thirty-three sweeps on November 24–25 supply retired-target calibration. Data available before the cutoff fit the target’s overnight normalization and Ridge model. Permanent probes keep static baselines. On 45,384 later readings across five dates, time-only Ridge scored 4.32 km/h, sensors-only Ridge 2.83 and sensors plus time 2.80 (ratio MAE 0.2161, R² 0.8465). These scores require available neighbors and prior target observations. [Virtual sensor CSV](results/stage_c/virtual_sensor_comparison.csv)

**Serving evidence.** The API’s `midpoint_top3` answered 45,570 / 57,937 eligible observations (78.65%) within a fixed 750 m search radius. On those exact answers it scored **7.06 km/h and 0.5647 ratio MAE**, versus **6.86 and 0.5512** for the citywide mean. The map precomputes up to three graph neighbors per background edge and renormalizes available weights. Its dashed estimates use static graph ratios. Observed corridor colors use retrospective overnight or fallback baselines. The 3,249 nearby graph features (403.58 centerline km) describe geometric reach. They have no independently verified live edge speeds. [Estimator-specific scores](results/stage_c/report.json) · [Map implementation](traffic_sensing/corridor_map_export.py)

![Research estimators by distance and virtual sensor calibration](results/stage_c/spatial_inference_comparison.png)

## Combined replay · What survives a hard polling budget?

Six withheld spines form three pairs. Each pair has a separate source fleet (27, 27 or 36 callable corridors). A whole source corridor is excluded for shared directed edges, reversed node pairs, or at least 50 m of a leg inside a 25 m target buffer. Only eligible source observations enter scheduler training, validation and cache updates. One minute after each dispatch, the same midpoint estimator reads returned probes at most 60 minutes old. The test contains 1,999 usable arterial target observations on November 29?30. Calls below sum three separate simulations. [Holdouts, dates and fleet sizes](results/combined/design.json)

| Source budget | Simulated calls per policy | Answers, fixed / ML | Cases answered by both and full polling | Matched speed MAE, fixed / ML / full (km/h) |
|---|---:|---:|---:|---:|
| 20% | 664 | 189 / 187 | 64 | 7.66 / 7.16 / 7.17 |
| 35% | 1,167 | 328 / 322 | 214 | 10.34 / 9.80 / 9.97 |
| 50% | 1,664 | 469 / 417 | 360 | 9.51 / 9.09 / 9.20 |
| 75% | 2,497 | 527 / 538 | 492 | 9.61 / 9.43 / 9.64 |
| Full | 3,330 | 582 / 582 | 582 | 9.71 / 9.71 / 9.71 |

Each row has its own matched cases. At 35%, fixed and ML identified 66 and 56 of 753 severe observations respectively, counting abstentions as missed. Allowing unlimited age raised ML answers from 322 to 557, but mean contributing-probe age rose from 8.7 to 142.8 minutes. One withheld spine received zero answers in 222 opportunities from either policy at 35%. For dispatchers needing more fresh answers, 50% fixed rotation buys 141 more answers than 35% fixed. Even full polling leaves 70.89% unknown under this spatial holdout. These results support direct checks for critical roads. [Budget and tier metrics](results/combined/budget.csv) · [Matched cases](results/combined/matched_budget.csv) · [Cache-age sensitivity](results/combined/unlimited_age.csv) · [Spine variation](results/combined/spines_35.csv)

![Answer coverage and matched-case speed error by source polling budget](results/combined/cache_tradeoff.png)

In the exploratory full-poll comparison, all six methods answered 434 common cases. Speed MAE was 6.70 km/h for citywide mean, 7.08 for class mean, 8.04 for midpoint, 7.63 for graph interpolation, 7.41 for the map and 7.32 for residual boosting. The map uses the held leg's middle configured edge as a proxy because individual edge labels are unavailable. When all six spines were withheld together, only four source corridors remained. On 37 common cases the ordering reversed for map and midpoint (7.98 versus 4.24 km/h). Retain the lightweight demonstrations with explicit abstention. An API switch requiring coordinate-to-edge matching lacks independent evidence of improved accuracy. [Coverage, common-case speed and ratio errors](results/combined/estimators.csv) · [Joint holdout](results/combined/joint/estimators.csv)

## Operating limits and responsible use

- **Harm from missed congestion.** A low average ETA error can coexist with undetected changes and refused queries. Use direct checks for consequential route changes, isolated blockages, emergency response or unfamiliar weather. Never show a refused estimate as free-flow traffic. [Detection evidence](results/stage_b/policy_comparison.csv) · [Severe-case counts](results/combined/budget.csv)
- **Geographic representation.** Geometry rejection varies by configured sector. The monitored arterial fleet underrepresents local roads. Inspect spatial support and refusal by spine before extrapolating to another district. [Sector audit](results/combined/sector_quality.csv) · [Withheld-spine results](results/combined/spines_35.csv)
- **Provenance and privacy.** The saved fields describe route aggregates. The collector’s historical `live_probe_pct` is the fraction of provider congestion annotations that are known. It cannot establish GPS penetration or identify observation age at the provider. Release aggregate evidence and use authorized archive access for reproduction. [Collector field calculation](traffic_sensing/corridor_collector.py)
- **Operating cost.** 26 full sweeps × 61 routes × 30 days gives 47,580 scheduled calls before failures, retries or caps. A 35% allowance implies about 16,653. The collector has a 30,000-request monthly guard. Zero-cost operation depends on account eligibility, actual consumption, current pricing and safety caps. The replay is a prospective scheduling experiment.

## Reproduce and demonstrate

The [evidence index](results/README.md) lists the pinned archive, environment, native commands and checks. From an authorized clone with Git, POSIX shell and Docker Compose, run:

```sh
sh scripts/run_demo.sh
```

Open `http://127.0.0.1:8000/map/` for the archived map or `/docs` for interactive requests. The preparation does not send traffic-provider requests. The map’s background tiles require a network connection. For an independently checkable research result, filter the Stage B policy CSV to `budget_fraction=0.35` and compare fixed with ML. Both spend 790 calls. Fixed catches 4.58 percentage points more changes within an hour.

**Representative served case.** Send the following controlled single-probe example to `POST /predict/spatial`. The one-probe weighted average and a mean of that same input both equal 1.7. Expect `INFERRED`, tier 2 and the probe’s normalized weight 1.0. This checks units, routing to the estimator and attribution.

```json
{"lat":33.927667,"lon":35.5864615,"highway":"trunk","live_leg_delays":{"c01_north_coastal_inbound__L00":1.7},"leg_ages_minutes":{"c01_north_coastal_inbound__L00":5}}
```

**Difficult case.** Set that age to 61. Expect `NO_USABLE_PROBES` and a null tier. Changing the road class to `residential` returns `UNSUPPORTED_LOCAL_STREET`. Without caller ages the service labels freshness unspecified. Snapshot-based responses identify their archived timestamp. A leg-level `POST /predict/schedule` requires cache features, a decision time, the slot allowance and last dispatched sentinel state to match replay. Corridor-summary input is an approximation.

## Interpretation, next evidence and contributions

A longer freeze with independent weekends and wet days could reverse the budget recommendation. Independent GPS or instrumented travel times on withheld roads, especially severe congestion and opposing carriageways, would permit edge-level validation. Until then, use the map for contextual research and compare against direct confirmation before using it for route decisions. [Research report](docs/project_report.pdf) · [Day-level results](results/combined/days.csv)

Git history credits **Raymond Masri** with the spatial coverage benchmark, controlled waypoint comparison and benchmark tests (`0d5a208`). The team also credits his viewer and evaluation work. **Alex Chbib** contributed the road graph, collection infrastructure, Stage C research, external comparison and API/Docker service (`b5ade8b`, `0592fb0`, `61c200d`, `e1072e9`). **Sarmad Osman** contributed monitoring, geometry auditing, replay, evaluation fixes and experiment coordination (`9bdd438`, `5af4f45`, `05a5387`). The team report credits **Ricardo Ghossoub** with presentation, comparative review and demo integration. Academic and presentation work is only partly represented in commit history. [Team report](docs/project_report.tex)

**References.** Cho and Garcia-Molina on refresh policies, Yates et al. on age of information, and Li, Mehr and Horowitz on traffic sensor placement provide the research context. The road graph uses OpenStreetMap, with Mapbox Directions and Open-Meteo as the primary archived inputs. [Annotated primary references](docs/LITERATURE_AND_PRODUCT_REVIEW.md) · [OSM attribution](https://www.openstreetmap.org/copyright)
