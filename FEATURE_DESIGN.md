# Compact features, conservative selection, and collection budgets

The real-data pipeline compares three fixed feature sets rather than searching many
combinations. A simpler constant predictor is also eligible. We cannot identify the
best empirical feature set without real reference data. The code selects conservatively
on later validation dates and reports performance on a final held-out period.

## At most 13 model inputs

| Group | Feature | Meaning |
| --- | --- | --- |
| Current state | `age_minutes` | Age of retained traffic capture |
| Current state | `last_speed_level` | Last collected source category |
| Current state | `last_observed_change` | Difference between the last two collected categories |
| Calendar | `hour_sin`, `hour_cos` | Continuous local hour representation |
| Calendar | `day_of_week` | Local Beirut weekday |
| History | `historical_busy_rate` | Smoothed historical share of non-free-flow observations |
| History | `historical_change_risk` | Historical observed-change rate adjusted for current observation age |
| History | `history_support_days` | Number of distinct matching historical days |
| Weather | `rain_condition` | Rain-related condition text indicator |
| Weather | `rain_onset` | Recent dry-to-rain condition transition |
| Weather | `weather_age_minutes` | Age of the weather reading |
| Weather | `weather_missing` | No usable recent weather |

Temperature, humidity, and wind remain in normalized source records but are excluded
from candidate model inputs. No raw road ID, coordinates, one-hot location columns,
or large stack of correlated lag features is supplied to the classifier. Historical
summaries capture interval-specific behavior without adding a column per road.

These choices limit complexity; they do not establish that discarded weather fields
can never help. Evaluate a justified extension as a new experiment, rather than
repeatedly searching combinations on the same test period.

## Historical profiles

Profiles use the same observed interval, up to 28 previous days, in two-hour local
time buckets and weekday/weekend groups. They require at least three distinct prior
days overall. A densely sampled single day does not satisfy that requirement.

Busy shares are averaged within days, then smoothed toward that interval's broader
daily history using three prior-day equivalents. Non-free-flow means source level
other than 1, including closures. It is context for collection, not a map forecast.

The change index uses observed category transitions divided by observed exposure.
Pairs more than 90 minutes apart are excluded: a long gap cannot be assumed stable.
The matching-window rate is smoothed toward the broader interval rate with 120 prior
exposure minutes, then transformed to `1-exp(-rate*age)` with age bounded at 24 hours.
This is an exposure-adjusted index for the classifier, not a calibrated physical
incident probability. Sparse sampling can miss transitions; an independent reference
collection is still needed to assess monitoring quality.

All historical inputs must have been available by the **cached observation's
availability time**. This prevents withheld intermediate reference readings from
leaking into a simulated older cache's features. The current local day is excluded.
Only known prior captures contribute; absent profiles remain missing with zero support.
Training and recommendation use the same feature functions. Weather is joined using
its own availability and valid times and retains the existing 90-minute expiry rule.

Intervals still use exact geometry hashes, not verified persistent directed-road IDs.
Changing source geometry can reset a profile. Road matching remains a deployment task.

## Selection and overfitting controls

Candidates:

| Artifact | Effective inputs |
| --- | --- |
| `constant_baseline.joblib` | 0 (training change prevalence) |
| `without_weather.joblib` | 6 current-state/calendar features |
| `with_history.joblib` | 9: current-state/calendar + history |
| `with_weather.joblib` | 13: current-state/calendar + history + compact rain features |
| `selected.joblib` | Automatically chosen candidate; recommendation default |

The forest uses 100 trees, depth at most 4, at most 16 leaves per tree, at least 10
rows per leaf, minimum weighted leaf mass 2.5%, and a restricted feature sample per
split. There is no hyperparameter grid. Up to four cached variants of one collected
target share a total training weight of one; they are not four independent observations.

Training, validation, and test remain chronological. Labels unavailable at a partition
boundary cannot train or validate before that boundary. Missing-value preprocessing
is fit on training only. Validation Brier loss is averaged per observed target, then
per local date. Selection chooses the simplest model within `max(0.002, one daily
standard error)` of the best validation score. The daily standard error is a pragmatic
tolerance, not a formal independence guarantee or proof against overfitting.

Selection requires at least 100 distinct training interval/timestamp targets across
7 local days and 30 validation targets across 3 local days. These are conservative
pilot floors, not proof that the dataset is sufficient. Below them the selected
artifact is the constant baseline; diagnostic feature-set artifacts also use priors.
More observed dates and weather variation may be needed. Both training classes are
still required. All counts and eligibility appear in `metrics.json`.

Only after freezing selection are the selected model and the constant baseline
evaluated on final test labels. Other candidates receive validation scores, not final
test rankings. Check train/validation differences and day-to-day scores. Do not keep
changing the features after inspecting the final test results.

## Budget behavior

Profiles and features use existing local captures and initiate **zero additional
collection requests**. Weather is still a shared cached source; collection costs must
include it. Feature probabilities influence priorities only; the optimizer separately
checks positive integer action costs and available tiles, deduplicating overlapping
interval value. Invalid costs/probabilities fail rather than relaxing the cap.

```bash
python3 -m traffic_sensing.recommend_collected --budget-tiles 9 --remaining-daily-tiles 4
```

This plans at most four tiles. The remaining-daily value is tracked by the caller;
this command does not maintain a persistent spending ledger or dispatch collection.
The recommendation's `allowed_tiles`, `planned_tiles`, and selected actions make the
cap reviewable. Per-run dollar caps in `apify_fetch` are a separate safeguard. Tile
allowance is not a combined daily dollar budget for traffic, weather, proxies, and
other resources. Sentinels/daily pacing still belong in the live orchestrator.

## Use

Rebuild examples after this schema change:

```bash
python3 -m traffic_sensing.prepare_collected
python3 -m traffic_sensing.train_collected --train-before '2026-11-09T00:00:00+02:00' --test-from '2026-11-12T00:00:00+02:00'
python3 -m traffic_sensing.recommend_collected --budget-tiles 9
```

Replace the example cutoffs with dates matching your actual data. Run
`python3 -m unittest discover -s tests -v` to check profile leakage, evidence counts,
regularized selection, final-test isolation, and budget limits. Fixture results are
software checks, not empirical Beirut findings. Equal-budget replay remains the
required test of whether better probabilities improve monitoring.
