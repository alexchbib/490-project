# Budget-Constrained Traffic Monitoring for Greater Beirut (EECE 490, Path A)

Authors: Alex Chbib · Sarmad Osman · Raymond Masri · Ricardo Ghossoub (EECE 490 Capstone, American University of Beirut).

## In plain words

**The problem.** Beirut has no public road-sensor feed, and published traffic-flow APIs such as TomTom Orbis Traffic and HERE Traffic v7 omit real-time coverage for Lebanon ([literature & product review](docs/LITERATURE_AND_PRODUCT_REVIEW.md)). Fleet operators must therefore watch the network through single-trip consumer apps or per-call routing APIs: each check of one corridor costs one call, and across our 61 Greater Beirut corridors (`433` legs) traffic shifted materially `4,201` times across two held-out weekdays (`~2,100` segment changes/day). Polling all 61 corridors on our 26-sweep schedule (`47,580` calls/30 days) costs `$425.80/month` on Google Routes Pro, while scaling to 10-minute polling over an 18-hour operating day reaches `197,640` calls/30 days (exceeding even Mapbox's `100,000`/month free tier). *(Coverage and pricing figures come from published provider documentation and our 9-day logs; no external fleet field trial has been conducted yet.)*

**Who it is for.** A traffic-monitoring operator, for example a delivery-fleet dispatcher, who watches Beirut's main roads and must stay inside a fixed monthly call budget.

**What the app does.** We split the main roads into 61 fixed routes ("corridors"). Every cycle the app:

1. **chooses** which corridors to check again, within the budget;
2. **shows** the rest from their last saved reading, with its age;
3. **estimates** nearby roads that are never checked, but only where it has enough fresh evidence. Elsewhere it says "Unknown" instead of guessing.

**Main result.** With 35% of the calls (555 a day, **65% fewer** than checking every corridor every time), the map stays within both quality targets: at most 25% of road length out of date and at most 15 s average error in trip time. Our ML scheduler (20.98% out of date, 13.09 s error) and a simple fixed rotation (21.45%, 13.96 s) both meet the targets at this budget. ML's trip-time error is lower, but on out-of-date share the two are statistically tied. ML is clearly better at tight (10–20%) and generous (75%) budgets.

**Why these targets and when the tool pays off.** Configured corridors average `7.1` legs (`433 / 61`, `8.33 km` mean length), so keeping per-leg error `<= 15 s` bounds worst-case additive corridor ETA drift to `~1.8 min` (and less when leg errors partially cancel), whereas a `10%` budget (`30.98–39.40 s/leg`) risks `3.7–4.7 min` additive drift. Keeping `<= 25%` of road length out of date ensures at least three-quarters of monitored arterial km reflect current congestion, versus `31.8%` stale under naive peak-hour polling or `34–51%` at `10–20%` budgets. Where a paid or capped quota binds, meeting both targets at `35%` saves `$309.30/month` on Google Routes Pro per 61-corridor region (`$116.50` vs. `$425.80`) or stretches a fixed call quota `~2.8×`; if a free tier already covers `100%` polling (`47.6%` of Mapbox today), polling everything remains preferable.

**How to start.** With Docker installed, run `sh scripts/run_demo.sh` and open <http://127.0.0.1:8000/map/>. Details are in the [Reviewer quickstart](#reviewer-quickstart-10-minutes). The [technical report (PDF)](docs/project_report.pdf) gives the full method in 5 pages, and the [presentation slides (PDF)](docs/Budget-Constrained%20Traffic%20Monitoring%20for%20Greater%20Beirut.pdf) give the overview in 7.

**Data.** The December 2, 2026 freeze of our own collection (`data-collection` branch, commit `1003d900`): 215 sweeps over 9 days (Nov 24 – Dec 2), 93,095 road-segment readings.

### Key terms (defined once)

| Term | Meaning |
|---|---|
| **Corridor** | One of the 61 fixed routes along Beirut's main roads. Checking a corridor costs one routing call. |
| **Leg / road segment** | A piece of a corridor between two checkpoints (433 in total). Results are measured per leg. |
| **Sweep** | One collection cycle: 26 a day at fixed times. Checking all 61 corridors in a sweep is "full polling". |
| **Budget** | The share of full polling we may spend. 35% means 555 of 1,586 possible calls a day. |
| **Polled / deferred (cached)** | Polled corridors are checked this sweep. Deferred corridors show their last saved reading. |
| **Outdated rate** | The share of road length, weighted over time, whose shown reading differs materially from the true current value. A road with no reading counts as outdated. Lower is better. |
| **ETA MAE** | Mean absolute error of the shown trip time per leg, in seconds. Lower is better. |
| **Fixed rotation** (`optimized_fixed`) | The baseline: a fixed cycle through all corridors, in coverage order (the corridor adding the most new road length first), with no model. |
| **ML scheduler** (`optimized_ml`) | Our model: it predicts which saved readings have probably changed and checks those corridors first. |
| **Delay ratio** | Travel time divided by an uncongested reference time (Stage B: the leg's median overnight reading; Stage C: the OpenStreetMap free-flow time). 1.0 means no delay. |
| **Held-out test** | Dec 1–2 (52 sweeps). These days were never used for training or model choice. |
| **95% CI** | 95% confidence interval from a paired bootstrap. If it excludes zero, the difference is unlikely to be chance. |
| **pp** | Percentage points. |
| **Inferred / Unknown** | Inferred: an estimate for a road that is never checked directly. Unknown: the app declines to estimate. |

---

## Reviewer quickstart (10 minutes)

### 1. Start (one command)

Requires Docker with Compose v2 and a free port 8000:

```sh
sh scripts/run_demo.sh        # same as: docker compose up --build
```

Open <http://127.0.0.1:8000/map/> (operator map), <http://127.0.0.1:8000/docs> (API) and <http://127.0.0.1:8000/health> (model checksum check: `model_manifest` should be `matches_manifest`).
The image serves the committed final model (`models/`) and a ready-built map (`serving/`). It downloads no data, does not retrain, and makes **zero** Mapbox/Google/Apify requests.

**Troubleshooting:** Container name already in use → `docker rm -f beirut-traffic-api`, then run the command again. On Windows, `sh` is not on the default PowerShell PATH: run `sh scripts/run_demo.sh` from Git Bash, or run `docker compose up --build` directly in PowerShell.

### 2. Representative case: one scheduling decision, with its baseline

The map opens on the archived decision at **Wed 2 Dec 2026, 08:07 Beirut** (morning rush hour, a rainy sweep) at a **35% budget** with the ML scheduler (`optimized_ml`):

- **Expected:** 22 corridors polled (solid lines) and 39 deferred to cache (dashed, with their cache age). Switch the policy to `optimized_fixed` (fixed rotation, the baseline) to see which 22 it would poll instead.
- **Panel readouts** are the held-out averages over all 52 test sweeps (Dec 1–2), shown to one decimal: ML **20.98% outdated, 13.09 s ETA MAE** vs fixed rotation **21.45%, 13.96 s**; both meet the quality target (≤ 25% outdated, ≤ 15 s ETA MAE) with 65% fewer calls than polling everything.
- **That single sweep against ground truth** (sweep picker, below, at 2 Dec 08:07, 35%): ML 17.19% outdated, 14.86 s ETA MAE; fixed 16.99%, 15.18 s. At this sweep fixed rotation is 0.2 points better on outdated rate and ML is 0.3 s better on ETA error. Single sweeps vary; the averages and confidence intervals are in [Stage B](#stage-b-when-to-refresh-ml-vs-fixed-rotation).

### 3. Try any held-out moment yourself (sweep picker)

In the map's right panel, scroll to **Held-out Sweep Picker**, pick a date and time on 1–2 Dec (Beirut time) and a budget, then press **Compare**. The app snaps to the nearest held-out sweep (within 15 min) and shows, for ML and fixed rotation at the same number of calls: which corridors each polled or deferred (with cache ages), the ground truth at that sweep (outdated share, ETA error, which road segments each got wrong) and ML minus fixed.

- **Example:** 1 Dec, 17:30, budget 35% → sweep 17:37 (+7.9 min), 21 calls each. ML 12.17% outdated, 11.76 s ETA MAE; fixed 11.82%, 12.15 s.
- **API:** `GET /sweeps/decision?at=2026-12-01T17:30:00%2B02:00&budget=0.35` returns the same answer; `GET /sweeps` lists the 52 sweeps and the bootstrap intervals.

### 4. A hard case

- Ask the picker for **29 Nov, 12:00**: it refuses with `TRAINING_PERIOD`, because that data was used to train or select the model and cannot give an honest result. **2 Dec, 01:30** gives `NO_SWEEP_NEARBY` (no sweep between 00:07 and 03:07); 3 Dec gives `OUTSIDE_HELD_OUT_PERIOD`.
- [docs/HARD_CASES.md](docs/HARD_CASES.md) records three more, regenerated by `scripts/generate_hard_cases.py`: the call budget is respected; a 61-minute-old probe makes the spatial endpoint abstain (`NO_USABLE_PROBES`) and a fresh one recovers it, while malformed input gets HTTP 422 and `/health` stays up; a model built for a different road-graph version makes the API **refuse to start**.

---

## How the system works

1. **Road graph:** a directed OpenStreetMap graph of Greater Beirut (Khalde to Dbayeh): 11,476 nodes, 27,695 directed edges, 3,485.11 km, of which 511.95 km are major roads (motorway, trunk, primary, secondary and their links).
2. **Collection (from Nov 24; now stopped):** cron-job.org triggered [the workflow](.github/workflows/collect_beirut_corridors.yml) 26 times a day (Beirut time): every 30 min 06:37–10:07 and 15:07–19:37, hourly in between, then 20:37, 22:07, 00:07 and 03:07. Each run made one Mapbox Directions request per corridor (61) and recorded Open-Meteo weather.
3. **Route audit:** every returned route is checked against its corridor (25 m tolerance, checkpoint order, direction). Of 93,095 readings, 84,787 (91.08%) are usable, 5,970 (6.41%) diverted and 2,338 (2.51%) uncertain; the 8,308 rejected readings are excluded from training and inference and shown as Unknown.
4. **Stage A (where to query):** weighted greedy corridor packing; the 61 deployed corridors cover 407.29 unique directed km, including 65.6% of the 511.95 km of major roads.
5. **Stage B (when to refresh):** the ML scheduler chooses which corridors to re-query each sweep within the budget.
6. **Stage C (what to infer):** estimates nearby unmonitored roads from fresh corridor readings, or abstains.
7. **Serving:** FastAPI (`/health`, `/model/info`, `/corridors`, `/predict/refresh`, `/predict/schedule`, `/predict/spatial`, `/sweeps`, `/sweeps/decision`) plus the Leaflet map at `/map/`.

Rain: **12 sweeps with rain recorded** (3 on 30 Nov in validation, 9 on 2 Dec in test); **none in training**.

---

## Results (Dec 2 freeze, `1003d900`)

### Stage A: where to query

At 30 hypothetical calls, 5 seeds ([report](results/stage_a/report.md)); weights 4× motorway/trunk, 3× primary, 2× secondary, 1× other:

| Strategy at 30 calls | Unique directed km | Major-road coverage |
| --- | ---: | ---: |
| Random single directed edges | 3.57 km | 0.10% |
| Random generated multi-waypoint routes | 194.63 km | 28.04% |
| Greedy generated multi-waypoint routes | 314.29 km | 50.25% |
| Random subset of the 61 deployed corridors | 228.56 km | 36.70% |
| **Greedy subset of the 61 deployed corridors** | **264.47 km** | **48.93%** |

### Stage B: when to refresh (ML vs fixed rotation)

**Method.** For every cached road segment the model predicts the probability that its traffic has changed materially since the cached reading: a change of at least 15 s that is also at least 20%, or at least 15 s together with a congestion-tier change and a delay-ratio change of at least 0.18. A corridor's score is the sum of segment length × probability (segments with no cached reading count as 1.0), and the highest-scoring corridors are polled. Once per 3-hour block a sentinel slot goes to the corridor with the largest length × cache age, so no corridor is starved. The delay ratio divides travel time by each segment's median overnight reading (before 05:00) from the training days. At 35% the budget is 555 calls a day, on average 21.3 of 61 corridors per sweep (21 or 22).

**Data split (chronological, by Beirut day):** train Nov 24–28 (169,065 examples), validation Nov 29–30 (82,118), test Dec 1–2 (81,891 examples, 52 sweeps, 3,172 full-polling calls, 4,201 reference changes). The selected `hist_gbdt__history` has test Brier 0.13918 (PR-AUC 0.8468) vs 0.24136 (PR-AUC 0.4010) for a constant prior. The weather variant (17 features) scored 0.13217 vs 0.13218 on validation, inside the selection tolerance of 0.00623 (one daily standard error of the best candidate), so the simpler history model was kept ([model comparison](results/stage_b/model_comparison.csv)). Note that `logistic__history` and `logistic__weather` degraded sharply on validation (Brier 0.38508 / 0.38509 and log-loss 4.45162 / 4.45158, worse than `logistic__core` at 0.18758 and the constant prior at 0.22078) and were rejected during selection; their exact cause was not isolated because tree models performed substantially better.

**Held-out replay at 35%** (same calls for every policy; [policy comparison](results/stage_b/policy_comparison.csv)):

| Policy at 35% | Outdated | ETA MAE | Mean detection delay | Changes caught ≤ 60 min |
| --- | ---: | ---: | ---: | ---: |
| `historical_change` | 27.08% | 19.41 s | 45.1 min | 48.23% |
| `optimized_oldest_first` | 26.98% | 18.21 s | 45.1 min | 43.68% |
| `peak_hour` | 31.80% | 18.96 s | 37.3 min | 54.39% |
| `random_fixed` (5 seeds) | 22.86% | 13.95 s | 33.2 min | 55.41% |
| `optimized_fixed` (fixed rotation) | 21.45% | 13.96 s | 34.0 min | 54.94% |
| **`optimized_ml`** | **20.98%** | **13.09 s** | **31.1 min** | **55.03%** |
| *`hindsight_oracle` (uses the future, upper bound)* | *15.16%* | *10.89 s* | *20.3 min* | *67.29%* |

**ML − fixed rotation at every budget, paired bootstrap over the 52 held-out sweeps** (10,000 resamples, seed 490; [docs/SWEEP_PICKER.md](docs/SWEEP_PICKER.md)):

| Budget | Outdated ML / fixed | Diff (pp) | 95% CI | Sweeps ML better / fixed better | ETA MAE ML / fixed (s) | Diff (s) | 95% CI |
|---|---|---|---|---|---|---|---|
| 10% | 48.12% / 51.29% | −3.17 | [−4.50, −1.86] | 38 / 14 | 30.98 / 39.40 | −8.41 | [−10.10, −6.40] |
| 20% | 34.06% / 35.55% | −1.49 | [−2.66, −0.29] | 27 / 25 | 21.56 / 23.28 | −1.72 | [−3.39, −0.28] |
| 35% | 20.98% / 21.45% | −0.46 | [−1.37, +0.52] | 26 / 26 | 13.09 / 13.96 | −0.86 | [−1.73, −0.13] |
| 50% | 12.57% / 12.10% | +0.47 | [−0.63, +1.41] | 22 / 30 | 8.29 / 8.54 | −0.25 | [−1.03, +0.55] |
| 75% | 4.11% / 5.89% | −1.78 | [−2.55, −1.11] | 40 / 12 | 3.02 / 4.19 | −1.17 | [−1.67, −0.71] |

At 100% both poll everything and there is nothing to compare. **Reading it:** ML has clearly lower outdated rate at 10%, 20% and 75%, is tied at 35% and 50%, and has lower ETA error at every budget (the interval excludes zero except at 50%).
**Caveat:** consecutive sweeps share cache state, so they are not independent samples; these intervals probably understate the uncertainty, and they cover two held-out days only.

### Stage C: what can be inferred safely

Leave-spines-out cross-validation over 84,787 usable readings (5 folds, source legs sharing a directed edge with a withheld leg removed), and a virtual-sensor test calibrated on Nov 24–25 (33 sweeps) and evaluated on Nov 26 – Dec 2 (71,771 readings) with the target road no longer polled ([report](results/stage_c/report.json)). The zero-shot folds use free-flow times from the OSM graph as their baseline.

| Experiment and model | Ratio MAE | R² | Speed MAE | Tier ±1 | Congested F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero-shot: `citywide_mean` | 0.6089 | 0.1852 | 6.95 km/h | 88.4% | 0.881 |
| Zero-shot: `class_mean` | 0.5726 | 0.2346 | 6.67 km/h | 91.3% | 0.887 |
| Zero-shot: `graph_idw` | 0.5406 | 0.2961 | 6.22 km/h | 92.9% | 0.907 |
| **Zero-shot: `spatial_gbdt`** | **0.4533** | **0.4679** | **5.27 km/h** | **96.6%** | **0.922** |
| Virtual sensor (7 days off): `calibrated_time_only` | 0.3220 | 0.6903 | 3.72 km/h | 97.9% | 0.936 |
| **Virtual sensor (7 days off): `calibrated_virtual_sensor_ridge`** | **0.2138** | **0.8584** | **2.60 km/h** | **99.65%** | **0.953** |

`spatial_gbdt` error stays low up to 750 m from a monitored corridor (5.11 km/h within 250 m, 5.50 km/h at 250–750 m), which covers 3,249 nearby road segments (403.58 km) at no extra API cost. That 5.27 km/h (`R² = 0.4679`) benchmark is for the offline `spatial_gbdt` model assuming fresh full polling of neighbouring corridors; the currently served `/predict/spatial` `midpoint_top3` estimator scores `R² = 0.019` (`7.22 km/h` vs. `6.92 km/h` city-wide mean on the same subset), and in the coupled budget stress test `R² <= 0` (`-0.085` fixed and `-0.102` ML at 35%, `-0.005` at 100%, see [Failure analysis](#failure-analysis-criterion-7)).

---

## API budget and the 90,000-call guard (criterion #8)

The constraint is Mapbox's free tier of 100,000 Directions requests a month.

| Budget | Calls/day | Calls per 30 days | Share of free tier | Google Routes Pro equivalent |
|---|---:|---:|---:|---:|
| 10% | 159 | 4,770 | 4.8% | $0.00 |
| 20% | 317 | 9,510 | 9.5% | $45.10 |
| 35% | 555 | 16,650 | 16.7% | $116.50 |
| 50% | 793 | 23,790 | 23.8% | $187.90 |
| 75% | 1,190 | 35,700 | 35.7% | $307.00 |
| 100% | 1,586 | 47,580 | 47.6% | $425.80 |

**The guard:** before each run the collector counts the Mapbox requests already recorded this UTC month in `runs.jsonl` and refuses the run if that count plus the planned requests would exceed **90,000** (also at most 80 requests per run). The limit is one constant, `MAPBOX_MONTHLY_REQUEST_CAP` in `traffic_sensing/corridor_collector.py`; the workflow passes the same value, and `tests/test_collection_cap.py` checks that the two agree and that the full schedule (26 × 61 × 31 = 49,166) fits under it. `tests/test_corridor_pipeline.py` checks that a run over the cap is refused. **Limit:** the count comes from the run log, so a missing log counts as zero; the guard does not fail closed on a lost or damaged log, and the 10,000-call margin plus Mapbox's own account dashboard are the backstop. The demo app and the reproduction route make no provider requests at all.

---

## Recommendation (criterion #12)

- **Who should use it:** an operator monitoring Greater Beirut's main roads who must stay inside a fixed monthly routing-API quota and decides each cycle which corridors to re-query.
- **If your quota covers polling everything, poll everything.** Today's 61 corridors × 26 sweeps fit in Mapbox's free tier (47.6%), and polling everything has a near-zero (0.01%) outdated rate. The scheduler matters when the budget binds: more corridors, more frequent sweeps, a paid provider, or a smaller free tier.
- **Fixed rotation is a fine default around 35–50% of the full budget.** There ML and fixed rotation are statistically tied on outdated rate (ML is slightly worse at 50%), and fixed rotation needs no model.
- **ML pays off at tight or generous budgets:** clearly lower outdated rate and ETA error at 10%, 20% and 75% (for example 48.12% vs 51.29% outdated and 30.98 s vs 39.40 s ETA MAE at 10%).
- **Prefer fixed rotation when estimates for unmonitored roads matter.** In the coupled test below, fixed rotation keeps more neighbouring corridors fresh and lets Stage C answer more roads (470 vs 391 of 2,813).
- **Keep the current method** if the corridor set, provider or road graph changes before the model is revalidated; the API refuses a model built for another graph or corridor version.

## Failure analysis (criterion #7)

1. **ML does not always win.** At 35% ML has lower outdated rate on only 26 of 52 held-out sweeps (fixed on the other 26); at 50% fixed rotation is ahead on average (12.10% vs 12.57% outdated) and catches more changes within 60 minutes (74.96% vs 70.72%). Example of a losing sweep: 1 Dec 17:37 at 35% (fixed 11.82%, ML 12.17%).
2. **No rain in training.** All 12 rainy sweeps are in validation and test, so the model has never learned rain conditions; that is also why the weather features could not help. Its behaviour in heavy rain is untested, even though the 2 Dec 08:07 demo sweep is itself rainy.
3. **Coupled budget stress test** ([results/combined/](results/combined/budget.csv)): with corridors withheld *and* the neighbour fleet cut to 35% with a 60-minute expiry (Dec 1–2, 2,813 target readings: 1,408 dry, 1,405 rainy), 83–86% of targets go Unknown. Fixed rotation answers 470, ML 391 (matched error 8.90 vs 8.95 km/h on 255 shared cases). The south-airport tertiary corridor `g34_tert` gets 0 of 310 answered under either policy. With only 4 non-overlapping source corridors (`--joint`), 96.3% of targets stay Unknown even at full polling.
4. **About 9% of readings fail the route audit** (6.41% diverted, 2.51% uncertain), unevenly: 10.8% in the eastern suburbs and 10.0% on the central coast vs 4.5% on the northern corridor ([sector table](results/combined/sector_quality.csv)). Those areas are more often Unknown.
5. **The live spatial endpoint is weaker than the best offline model.** `/predict/spatial` uses a simple estimator (up to 3 nearby corridor midpoints within 750 m) that answers 78.63% of eligible readings at 7.22 km/h MAE, slightly worse than a matched city-wide mean (6.92 km/h). On 622 common coupled cases, offline `spatial_gbdt` scores 7.60 km/h vs 8.75 km/h for the midpoint estimator. Upgrading the endpoint is the main next step for Stage C.
6. **Single provider, no road sensors.** All ground truth is Mapbox's own travel-time estimate; the only external check is a 10-corridor Google Maps comparison (Pearson `r = 0.986` on the 8 route-matched corridors and `r = 0.976` across all 10, Mapbox 6.14 km/h slower on average; computed by `traffic_sensing/external_validation.py`, raw output not committed — Figure 1 of [docs/project_report.pdf](docs/project_report.pdf) and [mapbox_vs_google_validation.png](docs/figures/mapbox_vs_google_validation.png) preserve the committed record).

## Responsible ML (criterion #9)

1. **Abstention instead of guessing.** The spatial endpoint returns `UNSUPPORTED_LOCAL_STREET` on residential streets, `OUTSIDE_SEARCH_RADIUS` beyond 750 m and `NO_USABLE_PROBES` when nearby readings are missing or older than 60 minutes; the map draws these as Unknown, and estimates are labelled "Inferred … not an observation". The sweep picker refuses training-period times. Evidence: [docs/HARD_CASES.md](docs/HARD_CASES.md), the coupled test (Unknown rises to 83–86% rather than inventing values), and `tests/test_api_server.py`, `tests/test_sweep_picker.py`.
2. **Data validity and provenance.** Every reading is route-audited and 8,308 failing readings are excluded; every result is tied to the archive commit, corridor version and road-graph hash, which the API checks at startup; `/health` checks the model checksum; the map only shows an archived decision if it reproduces the published results exactly. Evidence: `results/README.md`, `tests/test_final_model.py`, `scripts/reproduce.sh`.
3. **Distribution shift and honest evaluation.** The split is chronological and the held-out days were never used for training or selection; the sweep picker only exposes those days. Known shifts are stated rather than hidden: no rain in training, two test days, offline replay rather than live closed-loop polling, one provider, one corridor set. Evidence: `results/stage_b/report.json` (split), [docs/SWEEP_PICKER.md](docs/SWEEP_PICKER.md) (intervals and their caveat), failure items 1–2 above.

**Personal data:** none. The archive holds route travel times for fixed public corridors and city-level weather; there are no vehicles, drivers, devices or user accounts. The collector redacts API tokens from what it stores, and scans of the full git history (all branches, Dec 3 and again Dec 4) found no keys or tokens.

## Limitations and known issues

- **Provider terms:** Mapbox's standard Product Terms (§1.9, §2.10.1, §1.10) don't permit automated querying, storing or redistributing Directions results. This was a non-commercial research prototype; automated collection has been stopped, and a production deployment would require a licensed data agreement or the operator's own GPS data. The raw archive (`data-collection` branch) and the derived files in `serving/` are published only so course reviewers can verify and reproduce the results; they are not licensed for reuse.
- **Collection is disabled.** Although [collect_beirut_corridors.yml](.github/workflows/collect_beirut_corridors.yml) retains its manual `workflow_dispatch` trigger in Git, the workflow is disabled in the repository's GitHub Actions settings and the external `cron-job.org` trigger has been stopped so no further Mapbox requests are made.
- **Offline replay, not live operation.** All Stage B results replay the archived sweeps; the scheduler has never steered live collection (see [How the app can be expanded](#how-the-app-can-be-expanded-and-improved)).
- **Known map issues:** inferred and cached roads both use dashed lines. Inferred road colours use the OpenStreetMap free-flow baseline, which is not comparable with the overnight baseline of monitored roads, so at night monitored roads can be green while nearby inferred roads show yellow or orange. Thin lines need precise clicks.
- Evaluation limits (two held-out days, no rain in training, one provider) are listed under [Failure analysis](#failure-analysis-criterion-7) and [Responsible ML](#responsible-ml-criterion-9).

## How the app can be expanded and improved

1. **Plug the better Stage C model into the API.** `/predict/spatial` uses the simple midpoint estimator (7.22 km/h error); offline, `spatial_gbdt` reaches 5.27 km/h (and 7.60 vs 8.75 km/h on 622 common coupled cases). Serving `spatial_gbdt` behind the same abstention rules is the main Stage C step.
2. **Live operation, in three steps.** This requires a licensed data agreement or the operator's own GPS data (see [Limitations](#limitations-and-known-issues)).
   - *Latest snapshot:* a map view fed directly by the collector, instead of the archived decision.
   - *Shadow mode:* the scheduler decides each sweep alongside full collection, and its choices are scored against the full data. This costs no extra calls.
   - *Adaptive collection:* the collector calls `/predict/schedule` each run and polls only the corridors it chooses.
3. **Quality monitoring and retraining.** Run periodic full sweeps or random spot checks of skipped corridors to measure the real outdated rate. Retrain when quality drops below the targets.
4. **Wider evaluation.** Test on days after Dec 2 and on rainy periods (the model has never trained on rain). Validate travel times against GPS drives.
5. **Virtual sensors in the product.** The calibrated virtual sensor estimated retired corridors at 2.60 km/h error after 7 days without polling. The app could retire some corridors and keep estimating them, saving calls.
6. **Custom priorities.** Rerun Stage A on a company's own routes and weights, for example its delivery areas. Add adapters for other routing providers or the operator's own GPS feed.
7. **Map interface.** Use a distinct style for inferred roads versus cached roads. Put inferred and monitored colours on comparable baselines. Widen click targets on thin lines. Simplify the panel text.

---

## Reproduce the main results (criterion #13)

```sh
sh scripts/reproduce.sh
```
*(On Windows, run this from Git Bash because `sh` is not on the default PowerShell PATH.)*

This fetches the pinned collection archive, then inside the same Docker image reruns the route audit, replays the archived Stage B decision and all 52 held-out sweeps with `models/selected_model.joblib`, rebuilds the map, and compares every served file with `serving/` (`outputs/regenerated/serving_comparison.json`, nonzero exit on any difference). From a fresh clone all **6 of 6 files are identical** (about 5 minutes). The replay only keeps a policy's decision if it reproduces every column of its row in `results/stage_b/policy_comparison.csv`, and the per-sweep results must add up exactly to those aggregates, so the tolerance on this route is **zero**.

- **Access:** the raw archive lives on this repository's public `data-collection` branch, so a plain `git clone` of the repository is enough (a ZIP download is not: it has no git history). A plain clone downloads every branch, about 306 MB. If the archive cannot be found, the script stops with an explanation; with a copy of the archive folder, use `python -m traffic_sensing.prepare_demo --data-dir <folder> --output outputs/regenerated` instead.
- **Reference platform:** Docker (Linux). A native Windows run can differ in `unmonitored_roads.geojson` only: 2 of 14,504 roads list the other of two tied reference legs, because math libraries round a bearing weight differently in the last bit.
- **Retraining is optional** (`sh scripts/reproduce.sh --retrain`). It writes a new Stage B study and Stage C evaluation under `outputs/regenerated/retrain/` and never replaces the served model. It is not bit-identical across machines: a local retrain gave 21.04% outdated and 13.34 s ETA MAE at 35% (published: 20.98%, 13.09 s), with the same conclusions.
- Native Python route (Python 3.13.7, `pip install -r requirements-demo.txt`): `python -m traffic_sensing.prepare_demo --git-ref 1003d900a5d03f786a4ff360489bf00a7ea14a2e --output outputs/regenerated`, then `uvicorn traffic_sensing.api:app --host 127.0.0.1 --port 8000`. The Stage A benchmark and the coupled cache study have their own commands in [results/README.md](results/README.md).

## Final model

`models/selected_model.joblib` is `hist_gbdt__history` (scikit-learn `HistGradientBoostingClassifier`, 13 features), trained once by the team on the Dec 2 freeze (data `1003d900`; train before 2026-11-28 22:00 UTC, test from 2026-11-30 22:00 UTC) with Python 3.13.7, scikit-learn 1.9.1, numpy 2.5.4, pandas 3.1.1, scipy 1.16.2 and joblib 1.6.0. SHA-256 `eb68b3fe8d6226940f4432e74d3bd5480bb97c6f2c8838c38abc4abe20ee8617`; metadata in `models/selected_model.json`. It is committed (288 KB), copied into the Docker image, checked by `/health` and by `tests/test_final_model.py`. The API refuses to start if the model's corridor or road-graph version does not match the served configuration.

## Repository structure

| Path | Contents |
|---|---|
| `traffic_sensing/` | All code. Data: `corridor_collector.py` (collection), `corridor_audit.py` (route-geometry audit), `road_graph.py`. Models and evaluation: `spatial_coverage_benchmark.py` (Stage A), `corridor_study.py` (Stage B), `spatial_inference.py` (Stage C), `combined_study.py`, `sweep_picker.py`. Serving: `api.py` (FastAPI), `corridor_map_export.py` (map), `scheduling_decision.py`, `prepare_demo.py`. Several other modules are earlier experiment paths, see [docs/LEGACY_WORKFLOWS.md](docs/LEGACY_WORKFLOWS.md). |
| `config/` | Pinned corridor definitions (61 corridors, 433 legs) and cross-validation folds, versioned by hash. |
| `output/` | OpenStreetMap road graph of Greater Beirut (`beirut_graph.graphml`) and its exports. |
| `models/` | The final Stage B model and its manifest. |
| `serving/` | Ready-built map (`beirut_corridor_map/`) and the sweep picker file served by the API. |
| `results/` | Aggregate evidence per stage (CSV, JSON, Markdown, plots); index in [results/README.md](results/README.md). |
| `docs/` | The [technical report](docs/project_report.pdf), [HARD_CASES.md](docs/HARD_CASES.md), [SWEEP_PICKER.md](docs/SWEEP_PICKER.md), [SUBMISSION_REVIEW.md](docs/SUBMISSION_REVIEW.md), and historical planning notes ([docs/README.md](docs/README.md) is the index). |
| `scripts/` | `run_demo.sh` (start), `reproduce.sh` (reproduction), `generate_hard_cases.py`. |
| `tests/`, `map_viewer/tests/` | 316 Python tests (`python -m unittest discover -s tests`) and 20 map-viewer tests (`node --test map_viewer/tests/*.test.mjs`). |
| `.github/workflows/` | The collection workflow (now disabled). Raw data lives only on the `data-collection` branch. |

---

## Path A criteria map

| # | Criterion | Where to look |
|---|---|---|
| 1 | User and problem | [In plain words](#in-plain-words); [technical report](docs/project_report.pdf), section 1 |
| 2 | Definition of success | Quality target ≤ 25% outdated and ≤ 15 s ETA MAE with the fewest calls, inside the Mapbox quota ([Stage B](#stage-b-when-to-refresh-ml-vs-fixed-rotation), [API budget](#api-budget-and-the-90000-call-guard-criterion-8)) |
| 3 | Current alternative | Fixed rotation and four other rule-based policies, plus polling everything ([policy comparison](results/stage_b/policy_comparison.csv)) |
| 4 | ML design decision | Change-probability model × corridor length with a sentinel; model and feature comparison with the parsimony rule ([model comparison](results/stage_b/model_comparison.csv)); Stage C model ladder |
| 5 | Data and test validity | Route audit, chronological split, leave-spines-out folds with shared-edge removal, training-period refusal ([results/README.md](results/README.md)) |
| 6 | Measured user outcome | Stage B tables with paired bootstrap CIs; calls saved per budget |
| 7 | Failure analysis | [Failure analysis](#failure-analysis-criterion-7) |
| 8 | Approved constraint | [API budget and the 90,000-call guard](#api-budget-and-the-90000-call-guard-criterion-8) |
| 9 | Responsible ML | [Responsible ML](#responsible-ml-criterion-9), [Limitations](#limitations-and-known-issues) |
| 10 | Working application | [Reviewer quickstart](#reviewer-quickstart-10-minutes): `sh scripts/run_demo.sh`, `/map/`, `/docs` |
| 11 | End-to-end reliability | [docs/HARD_CASES.md](docs/HARD_CASES.md), API refusals, `/health` checksum, 316 + 20 tests |
| 12 | Recommendation and depth | [Recommendation](#recommendation-criterion-12), [How the app can be expanded](#how-the-app-can-be-expanded-and-improved) |
| 13 | Independent reproduction | [`scripts/reproduce.sh`](#reproduce-the-main-results-criterion-13): 6/6 files identical, zero tolerance |

## Team contributions

- **Alex Chbib:** road-graph extraction, the automated collection pipeline, the Google Maps cross-check, Stage C research, the FastAPI service, and reliability and map updates.
- **Sarmad Osman:** corridor QA, the route-geometry audit, temporal replay infrastructure, evaluation bug fixes, experiment coordination, and the API hard-case evidence report (`docs/HARD_CASES.md`, `scripts/generate_hard_cases.py`).
- **Raymond Masri:** the Stage A coverage benchmark and waypoint ablations, the map viewer and its tests; in the final week, the archived scheduling decision with API–replay parity, the shipped final model with checksum checks, the one-command start and `scripts/reproduce.sh`, the 90,000-call guard, and the held-out sweep picker with paired bootstrap confidence intervals.
- **Ricardo Ghossoub:** product framing and the operator workflow, presentation structure, comparative review, demo integration and walkthrough validation.

## License and attribution

**License:** the [MIT License](LICENSE) covers the code only. It does not cover the Mapbox-derived data: the raw archive on the `data-collection` branch, the map files in `serving/`, the aggregate results in `results/` and the trained model in `models/` are not licensed for reuse (see [Limitations](#limitations-and-known-issues)). The OpenStreetMap road graph in `output/` remains under the ODbL.


- **Road graph:** © OpenStreetMap contributors, available under the Open Database License (ODbL); see <https://www.openstreetmap.org/copyright>.
- **Traffic data:** travel times from the Mapbox Directions API (© Mapbox), collected for this non-commercial research prototype.
- **Weather:** Open-Meteo (<https://open-meteo.com>).

[Technical report (PDF)](docs/project_report.pdf) · [Presentation slides (PDF)](docs/Budget-Constrained%20Traffic%20Monitoring%20for%20Greater%20Beirut.pdf) · [Results index](results/README.md) · [Submission review](docs/SUBMISSION_REVIEW.md) · [Literature context](docs/LITERATURE_AND_PRODUCT_REVIEW.md)
