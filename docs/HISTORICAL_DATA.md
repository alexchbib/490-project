# Historical traffic and weather

The [Tari'ak Lebanon traffic dataset](https://huggingface.co/datasets/tari2ak/lebanon-traffic-dataset)
contains individual automotive speed samples. Use these to investigate historical refresh/change
prediction before relying on a long new collection campaign. They are not Google traffic colors,
and importing them does not train a model or populate the live map.

## Download once

Hugging Face requires account consent. The publisher also provides the data publicly in
[the original GitHub repository](https://github.com/ramikay/lebanon-traffic-dataset).
The CSV is about 540 MB and the original street geometries about 14 MB. Save both in ignored
`outputs/`; do not commit the national dataset. These downloads do not use Apify.

```bash
mkdir -p outputs/historical_traffic_source
curl --fail --location \
  https://media.githubusercontent.com/media/ramikay/lebanon-traffic-dataset/main/data/velocities.csv \
  --output outputs/historical_traffic_source/velocities.csv
curl --fail --location \
  https://raw.githubusercontent.com/ramikay/lebanon-traffic-dataset/main/data/streets.geojson \
  --output outputs/historical_traffic_source/streets.geojson
```

The normal raw GitHub URL for `velocities.csv` returns a small Git LFS pointer rather than the
actual data. The importer rejects this. The published CSV checksum is recorded in the command below;
if the publisher updates its dataset, inspect that change rather than disabling a failed check.

## Filter to Khalde–Dbayeh and attach weather

```bash
python3 -m traffic_sensing.import_tari2ak \
  --velocities outputs/historical_traffic_source/velocities.csv \
  --streets outputs/historical_traffic_source/streets.geojson \
  --weather outputs/historical_weather_audit/beirut_weather_2014_2019.csv \
  --expected-sha256 1651cbeb16c09320534a540ca5b26c15668d3f69d59a14e3f0d9384b7bb1be6c \
  --output outputs/historical_greater_beirut
```

The weather CSV was prepared locally from [Open-Meteo ERA5](https://open-meteo.com/en/docs/historical-weather-api).
It is generated data, not part of a fresh checkout. Omit `--weather` for a traffic-only import.
To reproduce the weather download, request the archive endpoint with `latitude=33.89`,
`longitude=35.50`, `start_date=2014-01-01`, `end_date=2019-10-17`, `models=era5`, `timezone=UTC`
and `hourly=temperature_2m,precipitation,weather_code,wind_speed_10m`.
Export hourly timestamps as `valid_at_utc`, precipitation as `precipitation_mm_previous_hour`,
and derive `rain_previous_hour` from precipitation > 0. `rain_onset_previous_hour` is 1 only
when the previous contiguous hour was dry and the current hour wet; otherwise 0, or missing
if either hour is unknown. Do not invent historical publication timestamps.

The importer streams the national CSV in chunks and selects points **inside the exact configured
polygon**, including its boundary. The polygon is the editable planning envelope in
`config/greater_beirut.geojson`, including seaside Beirut, Khalde, end of Dbayeh, Sin el Fil,
Hazmieh and Baabda. A latitude-only filter or selecting an entire road that merely crosses the
polygon would include unrelated observations. Use `--region PATH` to explicitly choose another extent.

Outputs:

- `traffic_points.csv`: selected points, original record references and road IDs, local timestamps,
  UTC observation timestamps, speeds in both m/s and km/h, and optional joined weather.
- `streets.geojson`: referenced original road geometries clipped to the polygon; original IDs retained.
- `coverage_by_day.csv` and `coverage_by_street.csv`: actual sample support, not imputed coverage.
- `region.geojson` and `report.json`: exact boundary, file hashes, rejection counts, missing road
  geometries, date range, attribution and interpretation limits.

Existing output directories are refused. Use a new directory when changing inputs or parameters.
An interrupted directory without `report.json` is incomplete. The importer makes no network calls.

## Local import completed November 19, 2026

The saved result is `outputs/historical_greater_beirut/`. Its CSV source matches the publisher's
Git LFS checksum. Counts come from the actual file, not the dataset card:

| Measure | Result |
| --- | ---: |
| National source samples | 6,006,401 |
| Samples outside the configured polygon | 3,788,594 |
| Ambiguous/nonexistent local timestamps excluded | 332 |
| Retained regional samples, all with a matching weather hour | 2,217,475 |
| Distinct historical road IDs | 5,389 |
| Observed local dates | 1,673 |
| Roads observed on at least 30 dates | 2,974 |

The retained date range is **March 20, 2015 through October 17, 2019**, despite the dataset card's
introductory 2014 start date. The card also gives a slightly different national sample count.
All retained road IDs exist in the original street file, but **32 supplied street geometries
do not intersect the polygon**, even though their assigned points do. Those assignments need
review before graph-based training; the export keeps the selected point records and reports
the discrepancy. The remaining 5,357 referenced geometries are clipped and exported.
Repeated dates and sample counts do not establish sufficient observations in consecutive
time windows, independent vehicle support, road-matching accuracy or model accuracy.

## Aggregate road/time observations and construct refresh labels

The quality-screening and label step is implemented. Run:

```bash
python3 -m traffic_sensing.aggregate_tari2ak \
  --imported outputs/historical_greater_beirut \
  --weather outputs/historical_weather_audit/beirut_weather_2014_2019.csv \
  --output outputs/historical_refresh_15min_v2
```

This is offline: no scraper requests, spending or model fitting. It verifies the original street
file against the import manifest and uses it for geometry/direction checks. Use a new output
directory when changing settings. `python3 -m traffic_sensing.aggregate_tari2ak --help` lists
the configurable thresholds. Defaults are declared engineering choices, not fitted standards.

The unit of observation is an **approximately 200 m section of an original OSM way, with travel
direction separated by device course relative to that way's geometry**. It is not a current
monitoring-graph section ID. Geometry is checked in approximate local metres:

- Discard invalid values and speeds above 160 km/h; retain zero speed.
- Exclude missing/invalid road geometries and points more than 25 m from their assigned way.
- Require course within 35 degrees of the local road axis and compatibility with static oneway tags.
- Withhold assignments when another compatible nearby way is within the assigned distance plus
  3 m. This reduces parallel-road ambiguity without silently rematching IDs.
- Remove exact duplicate retained samples across the complete dataset, including chunk boundaries.

**15-minute windows** use the median of per-minute median speeds. Each occupied minute has
one vote so dense GPS bursts do not dominate. A supported window requires at least three occupied
minutes, at least 120 seconds between its first/last samples, a latest sample no more than five
minutes before the window ends, and a speed interquartile range no larger than 20 km/h. Rejected
windows retain their reason; entirely missing windows are not filled. These criteria do not prove
independent vehicles or complete spatial/temporal coverage.

The binary target asks whether a newer supported window materially differs from a cached one.
For cached median speed `v`, the change threshold is `max(10 km/h, 0.30 * v)`. Compare the two
windows' middle-half speed ranges (`q25` to `q75`):

- `refresh_needed = 1` only if the smallest absolute difference between those ranges is at least
  the threshold.
- `refresh_needed = 0` only if their largest possible absolute difference is below the threshold.
- Otherwise the pair is uncertain and withheld. Quartile ranges are sensitivity bands, **not
  confidence intervals**.

Cache offsets of one, two and four windows are considered only within an unbroken chain of
supported adjacent windows. Missing or rejected windows break that chain. Cache age uses the
cached observation's actual last sample, not just its bin boundary. Each decision is at the end
of the target window; this is retrospective detection of a preceding-window change, not an
instantaneous or future-traffic label. Physical publication/availability remains unverified.

Outputs:

| File | Meaning |
| --- | --- |
| `road_windows.csv` | Observed windows, medians, quartiles, timestamps, support counts and quality status |
| `units.csv` | Mapping from segment/direction unit IDs to original street IDs |
| `refresh_examples.csv` | Binary labels, past-only features, weights and separately identified audit columns |
| `coverage_by_day.csv`, `coverage_by_street.csv` | Support and label coverage; missing roads/times remain unknown |
| `report.json` | Input hashes, exact settings, exclusions, class counts, coverage and limitations |

The feature whitelist is recorded in `report.json`:

- Core: `age_minutes`, `last_speed_kmh`, `last_speed_change_kmh`, `hour_sin`, `hour_cos`, `day_of_week`.
- Optional weather: `rain_condition`, `rain_onset`, `weather_age_minutes`, `weather_missing`.

The preceding speed change uses only observations before/at the cached window. Weather is
rejoined from ERA5 at the decision time; target-point weather columns are not averaged into
features. Reanalysis still represents hindsight context with unverified historical availability.
All cache variants of one target have total sample weight one.

**Never train on every numeric column.** `observed_median_change_kmh`, change bands, target
window statistics and similar audit columns reveal the answer. Use only the feature whitelist,
keep all variants of a target in the same chronological partition, and reserve final test days.
This historical speed schema is intentionally separate from the reviewed Google-category schema
accepted by `prepare_graph`/`train_graph`; do not rename fields to bypass their provenance checks.
The next step is training/evaluating a classifier on this historical target, followed by validation
against recent monitoring data. This command does not train one.

## Aggregation findings from the current archive

The completed default run is saved in `outputs/historical_refresh_15min_v2/`. With the declared
200 m segments, direction separation and 15-minute windows:

| Measure | Result |
| --- | ---: |
| Imported regional points screened | 2,217,475 |
| Points retained after speed/geometry/course/ambiguity checks | 409,684 |
| Observed segment/direction/time windows | 397,344 |
| Windows with at least three occupied minutes | 421 |
| Windows passing all support checks | 142 |
| Supported segment/direction units | 107 |
| Eligible consecutive-window comparisons | 1 |
| Refresh labels | One negative, zero positives |

**This result cannot train a useful binary refresh classifier.** Missing windows were not
converted into negatives and gaps were not bridged. The national sample count is large but
repeated nearby-in-time observations at the chosen spatial resolution are sparse. Nearly
98.4% of observed windows have only one occupied minute after screening.

There is also a material unit/data-quality concern: the publisher documents velocity in m/s,
but **40.68%** of regional values imply speeds above 160 km/h after that conversion, and **5.32%**
imply speeds above 300 km/h. The importer follows the documented units. These findings do not
prove that the units are wrong, and the aggregator does not silently reinterpret them as km/h.
Physical units need independent clarification before trusting speed magnitudes or change labels.

The saved labels are exploratory historical proxies, not validated traffic ground truth. Use
`report.json`, the rejected window reasons and coverage CSVs to assess support. Do not loosen
filters or increase window/segment sizes solely to produce more labels. A separately declared
coarser-resolution study could be explored, but it would answer a different monitoring question
and would still need unit validation. Fine-resolution refresh training needs denser repeated
reference observations; weather cannot replace missing traffic labels.

## Interpretation limits

The actual CSV uses `OSM ID` and extra whitespace in its coordinate header; the importer also
accepts the dataset card's `StreetID` name. Coordinates are longitude first and speed is in m/s.
Zero speed is valid. Invalid/missing course becomes unknown rather than discarding valid speeds.
Invalid coordinates/speeds/timestamps are rejected and counted. Local dates use `Asia/Beirut`;
ambiguous autumn timestamps and nonexistent spring timestamps are rejected rather than guessed.

Weather is joined to the hour ending at or before the observation, so later weather hours are
not used. ERA5 is retrospective reanalysis. This join does **not** verify what weather or traffic
was available to a live scheduler at that historical time. Its grid is regional, not road-level.

Sample counts do not equal independent vehicle counts: device IDs are absent. Historical speed
change cannot be assumed equivalent to Google congestion categories. The support/uncertainty
filters select a subset of roads and times, so future model results must report that supported
population rather than claim citywide accuracy. Any future baseline/threshold fitting must use
training data only. Compare the same compact classifier with and without rain features on
chronological validation/test days; do not tune settings using the final test results.

Historical OSM way IDs are retained separately from the current monitoring graph. A way may cover
multiple current sections and road geometry may have changed since 2015–2019. Do not automatically
treat an old way ID as a current section ID or turn individual GPS points into reviewed Google
section observations. Use recent captures to validate transfer to the actual monitoring source.

Attribute Tari'ak / tari2ak.com and OpenStreetMap contributors, retain the traffic dataset's
[ODbL license](https://github.com/ramikay/lebanon-traffic-dataset/blob/main/LICENSE.md), and retain
the weather provider's attribution and manifest when sharing derived data.
