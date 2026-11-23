# Traffic and weather Actor integration

The code can now plan/capture both sources, normalize their output, build refresh
labels, train models with/without weather, and recommend area queries. This is a
pilot pipeline, not a verified live Beirut monitoring deployment. The road Actor's
claimed real-time behavior has not been independently tested. No paid run was made.

## Research findings (25 October 2026)

| Source | Useful output | Important limitation |
| --- | --- | --- |
| `romy/google-maps-traffic-scraper` | GeoJSON line intervals and `speed_level` | Queries tiles/areas, not A→B; live coverage and directionality need pilot verification |
| `epctex/weather-scraper` | Weather.com current temperature, humidity, wind, condition text | Also returns day/night or future rows; location search can resolve the wrong place |

Sources: [road README](https://apify.com/romy/google-maps-traffic-scraper),
[road input](https://apify.com/romy/google-maps-traffic-scraper/input-schema),
[weather README](https://apify.com/epctex/weather-scraper),
[weather input](https://apify.com/epctex/weather-scraper/input-schema).

The road author describes `seconds=-1` as current traffic. Positive seconds describe
a weekly pattern, not a dated archive. The normalizer rejects pattern requests and
responses that explicitly advertise a conflicting pattern mode. Requesting -1 alone
does not prove that returned traffic is actually live. Validate repeated samples
against visible conditions before making live-accuracy claims.

The weather README says metric defaults, while the input schema says imperial. Code
always explicitly requests `metric`, `today`, one `Beirut, Lebanon` location, and
Apify proxy. Its example current record has `time`, `temperature`, `humidity`,
`windSpeed`, and `forecast` (a condition string). It does not document precipitation
intensity or visibility in that example. We do not invent those measurements.

## 1. Preview inputs, no token needed

For graph-based selected routes, the [corridor adapter](ROUTE_ACQUISITION.md) now
translates saved A→B paths into shared tile patches and retains actual responses
through the same capped runtime. This is explicitly a tile backend; it does not
change the Actor's input into a literal source/destination request.

```bash
python3 -m traffic_sensing.apify_fetch --source traffic --radius 0
python3 -m traffic_sensing.apify_fetch --source weather
```

The traffic pilot is centered at latitude 33.8938, longitude 35.5018, zoom 17.
The one-tile default cannot cover all Beirut. Larger radii request `(2r+1)^2` tiles.
For the full Greater Beirut extent, use `python3 -m traffic_sensing.collect_region
--max-total-charge-usd 2` to preview a regional batch. Add `--execute` to start its
runs with a shared monetary reservation and a fetched-tile allowance. Each success
updates the local map. See [regional collection](REGION_PLAN.md#collect-across-the-region)
for exact coverage, limits, and interruption handling.
Weather pilot input:

```json
{"locations":["Beirut, Lebanon"],"timeFrame":"today","units":"metric","maxItems":1,"proxyConfiguration":{"useApifyProxy":true}}
```

`maxItems=1` limits locations; it does not guarantee only one weather output row.
Verify the resolved city/country. Once confirmed, a pinned Weather.com location ID
or URL can avoid repeated location lookup; edit the input construction accordingly.

## 2. Execute explicitly when ready

Set `APIFY_TOKEN` privately in your environment. Do not commit it or paste it into chat.
These commands start potentially billable runs:

```bash
python3 -m traffic_sensing.apify_fetch --source traffic --radius 0 --execute --max-charge-usd 0.05
python3 -m traffic_sensing.apify_fetch --source weather --execute --max-charge-usd 0.05
```

They create timestamped `outputs/captures/*.json` files and `.metadata.json` sidecars.
Successful traffic fetches also update the local viewer's feed; its open map loads
the change within 10 seconds. For captures downloaded before that behavior was added,
run `python3 -m traffic_sensing.map_feed` once. This export reads local files only and
does not initiate collection. See [viewer instructions](../map_viewer/README.md).
Each sidecar records the input, run ID, collection/availability timestamps, status,
reported usage, and charged event counts when supplied. Output paths are not overwritten.
The Actor is started asynchronously so the ID can be saved before polling or downloading.
No automatic restart/retry is requested. Network errors preserve available run metadata.
Inspect Console before retrying a failed request; it may have started a run already.

HTTPS uses the Python default trust roots plus the `certifi` CA bundle, with hostname
and certificate-chain verification enabled. This handles Python installations whose
default CA file is missing. Install the updated `requirements.txt` in each environment.
Errors now record the request phase and a sanitized underlying reason (TLS, DNS,
timeout, or provider HTTP error) in the metadata. API tokens are redacted. A persisted
run ID lets you investigate a polling/download failure without starting another run.

The cap uses Apify's `maxTotalChargeUsd` parameter. This is a **per-run** cap, not
the system's daily budget. Default run timeout is 120 seconds. See
[start options](https://docs.apify.com/api/v2/actors-runs-post).

## 3. Cache weather separately from road queries

Start with one shared Beirut weather refresh every 30–60 minutes as a pilot setting,
then measure source update frequency and costs. Do not scrape weather for every road.
Keep collection/availability time and the source's weather valid time separately.

Normalized records retain temperature, humidity, wind in source metric units, a rain-condition
indicator, recent dry-to-rain change, weather age, and a missing-weather flag. The compact
model candidates use the last four, alongside current traffic and historical profiles;
temperature, humidity, and wind are currently excluded to limit complexity. Wind's
exact unit still needs checking in actual metric output before downstream interpretation.
`rain_condition` is parsed from English condition text, not mm/h or a probability.
The word parser is a baseline; inspect vocabulary/locale in pilot results.

Only numeric, current-weather rows for the configured city/country are accepted.
Daily values such as `24/16` and future valid times are excluded. Reports count ignored
rows, so schema/location mismatches are visible. Weather older than 90 minutes is
treated as missing; that threshold is a configurable modeling choice, not a guarantee.

For a decision at 09:15, a weather report downloaded at 09:20 cannot be used, even
if it describes 09:00. The feature join enforces both availability and valid time.
Forecasts can be a later extension, but must preserve issue/availability and target
times. The current adapter deliberately uses current-condition records only.

## 4. Build the labeled data

Collect repeated reference snapshots independently of the learned policy, starting
with a feasible small region. For weather to help, the data must contain meaningful
variation; a long dry period alone cannot establish a rain-related improvement.

```bash
python3 -m traffic_sensing.prepare_collected --captures outputs/captures --output outputs/collected
```

Outputs: `traffic_intervals.csv`, `weather.csv`, `training_examples.csv`, and a report
of accepted/ignored captures. Preserve sidecars; plain JSON exports lack the availability
metadata needed for reliable replay. Console exports can be used only after adding
honest capture/availability metadata in the same sidecar format.

The target is **whether the newly collected interval category differs from a cached
category**, not predicted congestion. For each collected target the builder uses up
to four earlier cached histories to represent different refresh gaps. Future weather
and the target's traffic never enter those features. Unknown intervals have no fabricated
labels. Only actual collected target times are evaluated; sparse/adaptive collection
can still create selection bias and doesn't reveal unobserved incidents.

Intervals currently use exact geometry hashes. This deduplicates identical overlap
but is not map matching, a verified traffic direction, or a persistent road identity.
Changing geometry produces a new interval. Before city-scale evaluation, map returned
intervals to stable road IDs and measure matching quality. Unmatched/opposing flows
must not be silently combined. Request times are collection proxies, not independent
proof of the provider's physical observation time.

## 5. Compare models with and without weather

The first real-data baseline was fitted locally to the 25 October captures with:

```bash
python3 -m traffic_sensing.train_collected --examples outputs/collected/training_examples.csv --train-before 2026-10-25T20:46:00Z --test-from 2026-10-25T20:47:00Z --output outputs/real_model
```

Those cutoffs only exercise the pipeline on one evening's data. They are not an
independent multi-day performance study and should not be reused as a validation
design as the dataset grows. With the current evidence floors the selected artifact
is a **constant prior fitted to real observations**, not a model that learns when
to scrape from time, weather, or historical features. The recommender explicitly
prints that limitation and records `model_mode: constant_prior`. It uses the same
probability for every interval; differences in selected areas come from coverage
and tile cost. No paid collection is started by training or recommendation.

To enable learned candidates, repeatedly sample a fixed, manageable set of the
same areas using a reference schedule independent of the model. Cover different
times and days rather than spending the whole budget on new spatial areas.
Preserve failed attempts and collection/availability timestamps. Rebuild examples
after new captures. Training currently requires both changed and unchanged labels,
at least 100 distinct training targets over 7 local days, and at least 30 validation
targets over 3 local days before learned candidates become eligible. Reserve later
unseen dates for the final test; these minimums do not guarantee generalization.

A low-budget discovery subset can be previewed without a provider request using:

```bash
python3 -m traffic_sensing.collect_region --max-tiles 100 --max-total-charge-usd 0.20
```

This deterministic four-patch plan can serve as a starting reference subset. Review
its footprints and measured road coverage; keep the subset and acquisition settings
fixed across rounds so the same intervals are revisited. Sampling frequency and
number of rounds must fit the total daily budget: rounds × measured cost per round,
plus shared weather acquisition and failures. A per-batch cap is not a daily limit.
No recurring execution is scheduled by this guide or by the preview command.

Current examples have no usable prior-day history and all weather is missing.
Collect fresh shared Beirut weather alongside traffic if evaluating that feature
set; a single old weather record cannot train a weather effect. Do not fabricate
rain, history, or congestion labels to populate missing inputs.

Use cutoffs matching your actual collection dates; the following dates are examples:

```bash
python3 -m traffic_sensing.train_collected --examples outputs/collected/training_examples.csv --train-before '2026-11-09T00:00:00+02:00' --test-from '2026-11-12T00:00:00+02:00' --output outputs/real_model
```

Earlier labels train the model, the middle period validates, and the final period
tests. Labels still unavailable at a partition cutoff are excluded from that partition.
Both classes must occur in training. The command saves constant, 6/9/13-feature
candidate artifacts plus `selected.joblib` and `metrics.json`. It selects with
validation only, preferring a simpler candidate when differences are small. The
selected model and constant baseline are then evaluated on the final test period.
Missing weather remains explicit and is imputed within each fitted pipeline. Small
datasets select a constant prior until evidence floors are met. See
[FEATURE_DESIGN.md](FEATURE_DESIGN.md) for exact features, history rules, and thresholds.

These are probability checks, not proof of monitoring savings. Test equal-budget
collection policies on a sufficiently observed held-out reference period. Keep
weather acquisition identical in the timing comparison, and account for its cost
separately when reporting end-to-end savings.

## 6. Recommend the next areas

```bash
python3 -m traffic_sensing.recommend_collected --budget-tiles 9
```

This uses `selected.joblib` and prepared observations, includes weather available
at the decision time, and writes `outputs/recommendation.json`. It selects known
candidate areas by additional predicted refresh value per expected tile cost. It
does **not** dispatch runs. Overlapping road value is counted once; tile-fetch costs
remain additive because two Actor runs may still fetch/charge the same tile twice.

Initial candidate areas come from prior captures. New regions need discovery/sentinel
queries. The recommender does not yet enforce daily pacing, dollar budgets, a maximum
age guarantee, or sentinel allocation. Historical geometry coverage can change on the
next fetch. Keep the existing synthetic experiment for comparing scheduling mechanics;
do not mix its model artifacts with these real-data feature schemas.

Raw/normalized GeoJSON can be imported into the local viewer. Weather changes priorities;
it never paints predicted congestion onto the map.

## Cost accounting

Keep separate counts for traffic tile events, traffic result events, weather result
events, Actor starts, and any applicable compute/proxy costs. Total collection cost
includes **both** sources and reference collection. Reconcile the sidecars' reported
usage with finalized Console charges. Apify notes that first completion cost/event
figures can be preliminary: [run details](https://docs.apify.com/api/v2/actor-run-get).

Current event tables are in [road pricing](https://apify.com/romy/google-maps-traffic-scraper/pricing)
and [weather pricing](https://apify.com/epctex/weather-scraper/pricing). The traffic README
and input examples have inconsistent example rates; neither should be hardcoded as
your actual bill. Credit is shared across collection, not a separate free allowance
for every Actor. Check the source's permitted retention/display conditions as part
of choosing it for the project.

## Source feasibility review: 9 November 2026

The [Actor schema](https://apify.com/romy/google-maps-traffic-scraper/input-schema)
still specifies a center, zoom, tile radius and weekly-cycle parameter rather than
ordered endpoints. Price examples differ from the store headline; neither is
hardcoded as an actual bill. The [README](https://apify.com/romy/google-maps-traffic-scraper)
describes -1 as current traffic and nonnegative weekly values as repeating patterns.
Saved fields do not independently verify physical observation time or direction.
Local pilots establish capture compatibility, not accuracy or permission for ML use.

The [Google Maps Platform terms](https://cloud.google.com/maps-platform/terms),
section 3.2.3, include restrictions on extraction, caching, use with non-Google maps,
and using Google Maps Content for ML training/testing/validation. This is relevant
source-selection evidence, not a determination of every agreement applicable to a
third-party Actor. Its presence on Apify does not establish permission for this
project's retention, display or learning use. No permission is asserted here.

The [weather documentation](https://apify.com/epctex/weather-scraper) identifies
Weather.com as its source and notes that location search can resolve the wrong place.
The normalizer requires current metric Beirut/Lebanon records with valid/availability
times. Successful execution alone establishes neither an archive nor use permission.

B02's technical assessment is complete; real source acceptance remains unverified.
The [course workflow](COURSE_EXPERIMENT_PLAN.md) uses real OSM geometry and explicitly
synthetic traffic as the already defined fallback. No new source, paid reference
run or licensing assumption was introduced to claim a live citywide monitor.
