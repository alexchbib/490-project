# Run the real-data refresh study: steps 1–5

Run commands from the repository root. The section-aware conversion, training, replay and
monthly projection software are implemented. No new paid acquisition was started.

The readiness check on the existing regional sweep found **one decision round / one day**.
The supplied section review export has **zero approved fragments**, so feature preparation
correctly produced **zero training examples**. See:

- [Saved-data readiness](../outputs/section_events_readiness_20261117/report.json)
- [Training-example readiness](../outputs/section_features_readiness_20261117/report.json)

## 1. Collect repeated reference observations

A small course-study plan is already saved in `outputs/ml_reference_minimal_20261118`:

- Dates: **18 November–1 December 2026**, 14 days.
- Six locations: seaside, Khalde, end of Dbayeh, Sin el Fil, Hazmieh and Baabda.
- One zoom-16 tile per location. This is a geographically distributed **sample**, not full-area coverage.
- Beirut times: **08:00, 08:15, 08:30, 16:00, 16:15, 16:30** daily.
- **504 traffic runs / 504 requested tile units** in total; no paid weather collection.
- Total reservation cap **$2**, divided across runs. This is a safety guard, not an estimated bill.

To recreate the plan with fresh dates or settings, choose a new output directory:

```bash
python3 -m traffic_sensing.reference_campaign plan \
  --start-date 2026-11-18 --days 14 \
  --graph outputs/monitoring_graph_20261117_v2/monitoring.graphml \
  --radius 0 --max-tiles-per-round 6 \
  --traffic-times 08:00 08:15 08:30 16:00 16:15 16:30 \
  --weather-times \
  --max-total-charge-usd 2 \
  --output outputs/my_ml_reference
```

The plan is local only. To execute the **already prepared** plan with `APIFY_TOKEN` exported
privately in your terminal:

```bash
python3 -m traffic_sensing.reference_campaign run-due \
  --campaign outputs/ml_reference_minimal_20261118 \
  --execute --watch --maximum-watch-minutes 21600
```

This is the paid command. Keep that terminal and computer/server running. The 15-day watch
deadline leaves room before the first slot; it exits when the 14-day campaign finishes or
on the first error. Missed slots stay missed; no historical observations or paid retries are
invented. Inspect saved output after an error. A too-small run cap can prevent usable output.
If the dates have passed, create a new plan rather than editing a started campaign.

The larger preview `outputs/ml_reference_20261118` uses six radius-2 patches and a $30 cap.
It has 12,600 tile units and is optional; it has not been executed. Both are sampled-area
reference designs. The completed 30-patch regional sweep remains preserved separately.

For a **24/7** cost estimate, reference opportunities must cover overnight/off-peak hours too.
These six windows alone support a projection for these six windows. The software does not
pretend that a rush-window study measures month-long continuous monitoring.

## 2. Match and review the actual section observations

After collection, match the original capture files against the same monitoring graph:

```bash
python3 -m traffic_sensing.match_traffic \
  --captures outputs/ml_reference_minimal_20261118/captures \
  --graph outputs/monitoring_graph_20261117_v2/monitoring.graphml \
  --observation-unit road_section \
  --output outputs/ml_matches

python3 -m traffic_sensing.review_map \
  --matches outputs/ml_matches \
  --graph outputs/monitoring_graph_20261117_v2/monitoring.graphml \
  --output outputs/ml_review_map

python3 -m http.server 8001 --bind 127.0.0.1 --directory outputs/ml_review_map
```

Open **http://localhost:8001**. Review spatial alignment/parallel roads. Accept section
matches only with spatial evidence; leave uncertain or reject unsupported cases. The current
source does not establish traffic direction. Download the decisions to
`outputs/ml_matches/reviews.csv`, then apply them using the same inputs:

```bash
python3 -m traffic_sensing.match_traffic \
  --captures outputs/ml_reference_minimal_20261118/captures \
  --graph outputs/monitoring_graph_20261117_v2/monitoring.graphml \
  --observation-unit road_section \
  --reviews outputs/ml_matches/reviews.csv \
  --output outputs/ml_reviewed
```

Use original `--captures` for this pipeline. The builder verifies each accepted interval's
category and clocks against its original raw capture hash; a normalized-export hash is a
different provenance contract. No pending candidate becomes a supervised label automatically.

## The former immediate blocker: construct section events

This command is now implemented:

```bash
python3 -m traffic_sensing.section_dataset \
  --collections outputs/ml_reference_minimal_20261118 \
  --reviews outputs/ml_reviewed/section_observations.json \
  --graph outputs/monitoring_graph_20261117_v2/monitoring.graphml \
  --target-scope planned_patches \
  --output outputs/ml_events
```

It writes `dataset.json` and `report.json`. It keeps one physical action per tile patch,
reviewed partial section fractions, actual collection/availability clocks, missed slots,
and unreconciled expenses. It does not duplicate a category onto two graph directions.
Future, not-yet-attempted campaign slots do not count as observed days.

`--target-scope planned_patches` declares the study population as **all graph sections in
the planned patch footprints and region**, including roads with missing labels. It does not
select only successfully observed roads. Use `--target-scope region` to assess the complete
configured region; sparse reference collection will then expose large unknown fractions.
Keep the same target population for every policy. A sampled-area result is not a citywide result.

## 3. Train on earlier dates

First inspect the prepared examples:

```bash
python3 -m traffic_sensing.prepare_graph \
  --dataset outputs/ml_events/dataset.json \
  --graph outputs/monitoring_graph_20261117_v2/monitoring.graphml \
  --cells-per-unit 10 \
  --output outputs/ml_examples
```

Read `outputs/ml_examples/report.json`: example count, distinct targets, observed dates and
unsupported cells. Only fully observed, uniform fixed section fractions become labels.
Gaps, mixed categories and conflicting simultaneous observations are not filled in.

For the dates above, use **18–24 Nov training**, **25–27 Nov validation**, and **28 Nov–1 Dec test**.
The combined study below prepares the same examples, trains and compares policies. Do not
change the split after inspecting test results. Learned candidates need 100 training targets,
7 training days, both classes, and 30 validation targets across 3 days; otherwise the existing
baseline fallback is explicitly reported. An empty partition cannot train a model.

## 4. Replay and count the selected acquisitions

```bash
python3 -m traffic_sensing.course_study \
  --dataset outputs/ml_events/dataset.json \
  --graph outputs/monitoring_graph_20261117_v2/monitoring.graphml \
  --train-before 2026-11-25T00:00:00+02:00 \
  --test-from 2026-11-28T00:00:00+02:00 \
  --cells-per-unit 10 \
  --budgets 0 6 12 24 36 \
  --maximum-unknown 0.20 --maximum-reference-error 0.20 \
  --minimum-fresh-fraction 0.70 \
  --output outputs/ml_study
```

Budgets are **requested tile units per sampled day**, not USD. The largest allowance here
can buy all 6 tiles × 6 rounds. Thresholds above are example declared requirements; choose
course requirements before running the comparison. If none are feasible, the result says so.

Inspect:

- `model/metrics.json`: chosen classifier, evidence floors and held-out probability scores.
- `query_log.csv`: selected physical patches, policy, phase, tile reservations and outcomes.
- `quality_vs_cost.csv`: unknown coverage, freshness, disagreements and detection results.
- `validation_operating_point.json`: operating allowance selected using validation only.
- `map/study.json`: saved section observations and expected acquisition footprints.

Each policy gets its own cache. It sees selected results only after actual availability;
reference observations are hidden from policy decisions. Original sequential sweep delay is
retained rather than pretending all patches were measured simultaneously. Reference timing
and quality measure source categories, not independently verified physical traffic.

## 5. Project monthly costs from those decisions

Supply the **applicable per-tile price** explicitly. This example uses $0.001/tile as an
assumption; verify your Actor/account pricing before treating it as your tariff:

```bash
python3 -m traffic_sensing.project_monthly_cost \
  --study outputs/ml_study \
  --tile-price-usd 0.001 \
  --days 30 \
  --output outputs/ml_monthly_cost
```

The outputs are `monthly_cost.csv`, `daily_requests.csv`, and `report.json`. They use held-out
test decisions by default, include zero-spend days, and retain each policy's quality metrics.
Add `--actor-start-price-usd YOUR_PRICE` only when that component is known. Unpriced weather,
platform/storage/transfer, subscription/tax and credits remain explicit; no all-in bill is claimed.

The projection is **the same sampled areas, acquisition settings and time windows for 30 days**.
It is not automatically a 24/7 whole-Beirut estimate. Expand the predeclared reference design
and repeat evaluation before making that claim. A tiny preliminary `reported_usage_usd` is
not used as a complete sweep price. Actual reference-data spending is separate from the
counterfactual monthly operating estimate; reconcile final provider charges independently.
