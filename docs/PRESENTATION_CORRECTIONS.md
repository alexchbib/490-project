# Beirut traffic sensing · presentation correction plan

**Opening question:** A Beirut dispatcher has one more route query. Should it refresh an old corridor estimate, or can a nearby observation answer the question? The experiments support fixed rotation as a strong baseline for monitored routes. They also show why the dispatcher still needs direct confirmation on many withheld roads.

## Nine slides · 8 minutes 50 seconds

### 1. The dispatch decision · 0:40

Show the configured corridor map. Mark one monitored route and one nearby unmonitored road. Ask the audience which of the two a 35% polling budget can serve reliably. Introduce the two study limits, at most 25% outdated-or-unknown supported road time and at most 15 seconds conditional leg ETA MAE. These are research acceptance conditions. A dispatcher field trial would be needed to establish acceptable operational risk. [Corridor map](../presentation_kit/figures_LOCKED/Slide1_beirut_corridors_map.png) · [Metric definitions](SUBMISSION_REVIEW.md)

### 2. What one call buys · 0:45

Draw the path from directed graph → route placement → reference sweeps → simulated polling cache → spatial estimate or unknown. Use distinct arrows for archived collection and simulated decisions. One full sweep requests 61 routes covering 433 configured legs. At 26 scheduled sweeps/day that implies 47,580 calls per 30 days before caps. The configured monthly guard is 30,000. Pricing, eligibility and actual usage determine spend. Replace the old uptime, indefinite free operation and sixfold national scaling headlines with this arithmetic. [Architecture and operating limits](../README.md) · [Collection workflow](../.github/workflows/collect_beirut_corridors.yml)

### 3. Which observations can answer the question? · 0:50

Use a stacked count bar for 64,084 readings from 148 compatible sweeps. Label 58,400 usable, 4,076 diverted and 1,608 uncertain. Rejected geometry means unknown. Beside the bar, show the earlier ten-route provider scatter. ETA correlation was 0.976 overall and 0.986 on the eight passing distance agreement. Mapbox speed averaged 6.14 km/h lower on those eight. Similar provider estimates leave physical accuracy and live GPS coverage unresolved. Avoid claiming ratio normalization cancels provider bias. [Audit and counts](../results/README.md) · [Scatter](../presentation_kit/figures_LOCKED/Slide3_mapbox_vs_google_validation.png) · [Paired routes](../presentation_kit/tables_csv/google_vs_mapbox_corridors.csv)

### 4. Where to spend 30 calls · 1:00

Use four bars of **unique directed km**. In the generated uniform waypoint pool, random gives 194.63 and greedy 314.29. In the curated production pool, random gives 228.56 and greedy 264.47. Annotate the first difference: 95.40 more traversed km plus 24.26 fewer repeated km gives 119.66 additional unique km. The five paired seed gains span 102.65–135.36 km. Holding endpoints **and selection order** fixed reduces the mean waypoint gain on direct greedy uniform pairs to 2.03 km, with a range of −0.63 to +4.87. The 407.29 km complete production footprint describes static reach. Use the current 1/5/10/20/30/40/80-call curves for the inset. [Controlled comparisons](../results/stage_a/report.md) · [Coverage figure](../results/stage_a/coverage_by_budget.png)

### 5. Can a model recognize a stale estimate? · 0:55

Show a three-part calendar. Fit Nov 24–27, select Nov 28, test Nov 29–30, with a partial last day. The label requires ≥15 seconds change plus either ≥20% duration change or a tier change with ≥0.18 ratio shift. Four cache ages produce 227,527 examples for 57,992 targets. Under the timeline show validation Brier, lower is better: prior **0.21630**, core logistic **0.17787**, core forest **0.16844**, core HistGBDT **0.16306**. Selected `hist_gbdt__core` uses nine features. History and weather HistGBDT scored 0.18289 and 0.18207. On test the selected model scored 0.16010 versus 0.23516 for the prior. Only one validation date and no recorded rainy sweep limit the weather conclusion. [Model ladder](../results/stage_b/model_comparison.csv) · [Partitions](../results/stage_b/report.json)

### 6. Which policy should refresh monitored roads? · 1:10

Show the budget curve and highlight the 35% column, where each policy spends 790 of 2,257 possible calls. Put the complete comparison in speaker notes if the table competes with the plot. [Budget plot](../results/stage_b/budget_tradeoff.png) · [Policy results](../results/stage_b/policy_comparison.csv)

| Policy | Outdated or unknown | ETA MAE on known cases, s | Changes caught within 60 min |
|---|---:|---:|---:|
| Random fixed | 21.78% | 10.86 | 55.51% |
| Optimized fixed | 19.59% | 10.76 | 55.28% |
| Peak-hour | 30.94% | 14.51 | 54.43% |
| Oldest first | 24.44% | 13.29 | 44.36% |
| Historical change | 25.66% | 14.40 | 47.28% |
| Optimized ML | 19.53% | 9.95 | 50.70% |
| Hindsight reference | 14.22% | 8.74 | 68.49% |

Say why the former **18.7% faster detection** headline is superseded. ML averaged 36.3 minutes over 1,419 detected changes. Fixed averaged 36.8 over 1,552. Both faced 2,225 sampled changes. At 50%, fixed reached 10.82% outdated with 1,129 calls. Full polling copies its own reference upon receipt and reaches only 70.25% freshness within an hour. Reference support is 91.69% of length-weighted time. [Replay audit](SUBMISSION_REVIEW.md)

### 7. Three spatial questions, three accuracy claims · 1:05

Use three labeled rows. **Never-polled leg:** five held-spine folds sharing dates, static free flow, 58,400 observations. Citywide, class mean, graph interpolation and residual HistGBDT scored 6.90, 6.57, 6.13 and 5.14 km/h respectively. **Previously calibrated leg:** 33 calibration sweeps then 45,384 later observations. Clock, sensors-only and sensors-plus-clock scored 4.32, 2.83 and 2.80 km/h. **API request:** midpoint answered 45,570/57,937 (78.65%). On those answers midpoint scored 7.06 km/h and 0.5647 ratio MAE versus citywide 6.86 and 0.5512. The API radius of 750 m is a search rule. Five-fold CV removes common directed edges but allows some reverse-road overlap. [Research comparison](../results/stage_c/spatial_inference_comparison.png) · [Virtual sensors](../results/stage_c/virtual_sensor_comparison.csv) · [API evidence](../results/stage_c/report.json)

### 8. What happens when inference receives the actual polling cache? · 1:30

Give this experiment the former standalone demo slot. Use the two-panel cache figure. Six target spines were withheld in three pairs, leaving 27, 27 and 36 callable source corridors. Each scheduler used only source data. One minute after dispatch, a fixed midpoint estimator could use returned probes up to 60 minutes old. At 35%, the policies each spent 1,167 calls **summed across those simulations**. Fixed answered 328/1,999 and ML 322/1,999. On the 214 cases both and full polling answered, speed MAE was 10.34 fixed, 9.80 ML and 9.97 full. At 50%, fixed answered 469 and ML 417. Even full polling answered only 582. Unknowns and changing matched sets must stay visible. [Cache figure](../results/combined/cache_tradeoff.png) · [Design](../results/combined/design.json) · [Counts](../results/combined/budget.csv) · [Matched errors](../results/combined/matched_budget.csv)

For the estimator decision, say that the map’s precomputed graph neighbors scored 7.41 versus midpoint 8.04 km/h on 434 common cases, while citywide scored 6.70. Holding all six spines out together left four source corridors and reversed the graph/midpoint ordering, 7.98 versus 4.24 on just 37 common cases. This exploratory comparison uses leg labels for representative map edges. Keep the map and API as limited demonstrations. [Six estimators](../results/combined/estimators.csv) · [Sparse-fleet comparison](../results/combined/joint/estimators.csv)

### 9. Use, refusal and independent check · 0:55

Show two saved responses from the README example. At five minutes old the single 1.7-ratio probe returns tier 2, agreeing with the one-probe mean. At 61 minutes it returns `NO_USABLE_PROBES` with a null tier. For monitoring, 35% fixed met the study limits. When freshness matters, compare the 50% fixed operating point first. For urgent withheld-road decisions, request direct confirmation. At 35% fixed identified 66 of 753 severe observations, ML 56, and both refused all 222 cases on one spine. End with the evidence index and `sh scripts/run_demo.sh`. A new weekend, wet-weather sample or independent road-speed reference could change the recommendation. [Demo payload](../README.md) · [Spine failures](../results/combined/spines_35.csv) · [Reproduction entry point](../results/README.md)

## Existing PowerPoint crosswalk

| Existing slide | Destination and edit |
|---:|---|
| 1 | New 1. Replace Nov 28, 98 sweeps and 42,434 rows with the Nov 30 freeze and new 3’s counts. |
| 2 | New 1–2. Replace universal zero-sensor and quota exhaustion claims with a concrete dispatcher decision and the configured call arithmetic. |
| 3 | New 2. Present 26 sweeps/day as scheduled reference collection. Move cost assumptions to backup A. |
| 4 | New 3. Preserve the dated paired study. Relabel “same route” as passing distance agreement. |
| 5 | New 4. Retire the 61-call mixed-run comparison (7.45, 313.90, 461.52, 407.29 km) and the causal pruning claim. |
| 6 | New 5. Replace 148,509 examples, the Tue–Wed training split and the 13-feature winner. |
| 7 | New 6. Replace the whole seven-policy table and the 35.2/43.3-minute headline. |
| 8 | New 7. Replace 4.01 km/h and 95.7% within one tier with residual-model 5.14 and 96.7%. |
| 9 | New 7. Replace 25,626 later cases and Ridge R² 0.805 / 2.60 km/h with 45,384 and 0.8465 / 2.80. |
| 10 | New 9. Endpoint returns delay ratio, tier and contributing legs. Use actual refusal codes including `OUTSIDE_SEARCH_RADIUS`. Map displays archived sweeps. |
| 11 | New 3 and 9. Replace geographic fairness assertion with measured sector rejection and spine-level abstention. Explain aggregate data and uncertain probe provenance. [Sector audit](../results/combined/sector_quality.csv) |
| 12 | New 9. Replace the proposed cap increase, national expansion and future freeze with operating limits and evidence that could change them. |
| 13 | New 8–9. Replace indefinite free operation, −18.7% delay and 0.805 R² with matched outcomes and refusal counts. |
| 14 | Backup A. Separate scheduled 47,580/month from observed-slot projections. Remove the old 416.5 calls/day as a current estimate. |
| 15 | Backup B. Label density as retained spines. At 25/50/75/80%, graph ratio MAE is 0.5728/0.5213/0.5094/0.4755. These percentages measure a different constraint from temporal polling. [Density CSV](../results/stage_c/density_ablation.csv) |
| 16 | Backup A. Replace interpolated 373/376 calls per day with tested 790 calls over 37 sweeps at 35%. |
| 17 | Backup B. Replace preliminary learning-curve extrapolation with the nine-feature model’s validation calibration bins. [Calibration plot](../results/stage_b/model_calibration.png) |
| 18 | Backup B. Keep the ten paired corridor records with their November 28 timestamp and distance-rule caveat. |
| 19 | Backup B. Replace the old distance table. Beyond 1.5 km graph ratio MAE is 0.4005 and residual boosting 0.4216 on 1,628 cases. This diagnostic cannot validate an API cutoff. [Distance table](../results/stage_c/distance_decay.csv) |
| 20 | Backup C. Credit Raymond’s spatial benchmark, controlled waypoint comparison and benchmark tests (`0d5a208`). Use the documented distinctions between Git evidence and team-reported contributions for all four members. [Attribution](../README.md) |

## Academic report edits for the next edition

The November 30 academic report already supersedes the deck’s early numerical results. Use the same edits in the LaTeX and HTML sources when preparing the next PDF. [LaTeX](project_report.tex) · [HTML](project_report.html) · [Current PDF](project_report.pdf)

| Exact location | Proposed revision |
|---|---|
| Abstract, final two sentences | Add the paired-holdout full-poll ceiling of 582/1,999 answers. Restrict the monitoring recommendation to supported corridors. |
| §1 “Scope, collection and data quality,” second paragraph | Retain 148/64,084/58,400 and 4,076/1,608. Add sector rejection denominators from the sector table. |
| §2 “Stage A,” paragraph after the 30-call table | Retain 119.66 and 2.03 km. Add their paired seed ranges from new 4 and identify 407.29 as the full production pool’s unique directed km. |
| §3 “Stage B,” paragraph beginning “At 35%” | Qualify 10.76 and 9.95 s as conditional on a usable reference and known cache. Add 1,552 and 1,419 detected out of 2,225, alongside the existing within-hour rates. Explain reference support before interpreting full-poll error. |
| §4 “Stage C,” first and third paragraphs | Retain published estimator-specific metrics. Document 15–25 remaining source legs per fold sharing an unordered endpoint pair. Record the independent residual rerun of 5.13 km/h beside published 5.14. Label the map’s static interpolation and retrospective observed colors. |
| Immediately after §4, before “Delivery, responsibility and limitations” | Insert the design, figure and matched-case comparison from new 8. Explicitly distinguish 790/2,257 single-fleet calls from 1,167/3,330 across the three reduced-fleet simulations. |
| “Delivery, responsibility and limitations,” second paragraph | Add the severe-case counts and the 0/222 spine refusal. Distinguish caller-supplied ages, archived timestamps and unspecified freshness. |
| “Conclusion and reproducibility,” first paragraph and team contributions | Qualify “Graph estimates offer context near reliable probes” using the exploratory reversal in new 8. Keep fixed rotation as the operating baseline. Add Raymond’s benchmark tests to the existing attribution. |
