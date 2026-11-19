# Repeated real reference collection

The reference campaign records fixed traffic patches and shared current weather
independently of model predictions. It supplies repeated observations for later
training/evaluation; it does not train a model, reconstruct missing traffic or
automatically verify source direction/use rights.

## Prepare a concrete schedule without spending

```bash
python3 -m traffic_sensing.reference_campaign plan \
  --start-date 2026-11-14 \
  --output outputs/my_reference_preview
```

Choose a future start date in Beirut local time. The example date follows the
13 November implementation session; if running later, replace it. Planning makes
no provider calls and starts no background process. Without a total cap, execution
is disabled even if a token exists or `--execute` is subsequently supplied.

Defaults are the existing course reference proposal:

- 14 days; traffic at 08:00, 08:30, 09:00, 16:00, 16:30 and 17:00 Asia/Beirut.
- Four fixed, geographically spread zoom-16 radius-2 patches per round.
- Shared current-weather polls at 07:55 and 15:55 for Beirut, Lebanon.
- 336 traffic requests / 8,400 fetched tile units plus 28 weather requests.
- A ten-minute maximum start lateness; missed slots are not backfilled.

The four-patch study is subset evidence, not every-road/citywide reference. The
frozen graph still has its known northern omission; no new graph download or
missing-road reconstruction is performed. The schedule and patch selection never
change in response to traffic, weather, model predictions or failed observations.

`plan.json`, `schedule.csv` and `planned_patches.geojson` make the schedule
inspectable. Its content fingerprint includes the graph version, region, schedule,
inputs and caps. Existing campaign directories are never overwritten.

## Set the campaign spending cap

Prepare a new directory with an explicit total cap, replacing `CAP_USD` below:

```bash
python3 -m traffic_sensing.reference_campaign plan \
  --start-date 2026-11-14 --max-total-charge-usd CAP_USD \
  --output outputs/my_bounded_reference_campaign
```

The cap covers traffic and weather across the entire campaign. By default it is
split equally across all runs, rounded down to six decimal places. This allocates
reservations; it does not estimate provider charges or guarantee that each run can
finish. Too-small individual caps can produce incomplete/rejected captures.

Optional `--traffic-run-cap-usd` and `--weather-run-cap-usd` supply different run
caps. Their total across all scheduled requests must fit the campaign cap; no
automatic refunds fund additional calls. `--days`, `--max-tiles-per-round`,
`--traffic-times`, `--weather-times`, `--zoom` and `--radius` are available when
preparing the campaign. Do not edit a started campaign's plan.

For a verified weather location identifier, use `--weather-location-id ID`.
Otherwise the input uses the explicit search string `Beirut, Lebanon`; returned
city/country, scalar current values and timestamp freshness must still validate.
Wrong-city, daily/forecast-style, stale or empty outputs do not become usable
weather. Current source traffic uses `seconds=-1`; weekly patterns are refused.

## Execute due jobs

First inspect what is due, without starting a run:

```bash
python3 -m traffic_sensing.reference_campaign run-due \
  --campaign outputs/my_bounded_reference_campaign
```

With `APIFY_TOKEN` privately set, execution is explicit:

```bash
python3 -m traffic_sensing.reference_campaign run-due \
  --campaign outputs/my_bounded_reference_campaign --execute
```

One invocation executes at most five due jobs, sequentially, and exits. Run it
periodically while collecting, for example once per minute from your existing
scheduler or a terminal loop. No cron/launch service is installed automatically.
The machine/environment must remain running during observation windows. The
reported `campaign_complete` flag means every slot was attempted or marked missed;
inspect completeness, since it does not mean every observation succeeded.

For a short pilot, start the foreground watcher **before the first slot**:

```bash
python3 -m traffic_sensing.reference_campaign run-due \
  --campaign outputs/my_bounded_reference_campaign --execute --watch
```

It checks locally once per minute, starts only the already planned due jobs, and
exits when every slot is accounted for or at the first error. Keep the computer
awake and terminal open. The default watch deadline is 120 minutes; set
`--maximum-watch-minutes` explicitly for longer sessions. An in-progress provider
request can finish after the watch deadline. Stopping the watcher does not install
or leave a background scheduler. Missed slots from an earlier campaign stay missed;
prepare a new future schedule to obtain additional actual observations.

Only currently due slots can start. Future jobs wait for a later invocation. Jobs
outside the lateness window become `MISSED`, without a scrape or reservation.
Fetching current data tomorrow cannot produce yesterday's missing live reference.
Sequential patches have their own actual request/receipt/availability times; they
are not presented as a simultaneous citywide measurement.

## Reservations, failures and recovery

The runner holds a per-campaign execution lock. It persists each job's reservation
before a potentially billable start, and the existing Actor runtime saves the run
ID as soon as it is returned. Campaign/cost-purpose context is written before the
start call, including for uncertain failures. Successful captures and sidecars are
hashed and audited before subsequent execution. Resume never repeats completed
jobs or releases failed/uncertain reservations.

- `FAILED`: a saved run ID has a terminal failed/aborted/timed-out provider status;
  the observation is missing and its reservation remains. A later invocation may
  continue other fixed slots.
- `ERROR_OR_UNCERTAIN` / `STARTING`: execution is blocked because a run may already
  exist. Inspect the saved provider run before any further action.
- `SOURCE_REJECTED`: returned data failed local source/place/time/footprint checks.
  Collection is blocked for inspection rather than repeatedly paying for bad data.

If the original uncertain run has completed and its original capture/sidecar have
been recovered locally, audit that existing run with:

```bash
python3 -m traffic_sensing.reference_campaign recover \
  --campaign outputs/my_bounded_reference_campaign --job-id JOB_ID
```

Recovery performs no provider calls and cannot substitute a different saved run ID.
It never starts a replacement run or invents historical observations. If the
original result is unavailable, the job remains unresolved; no automatic retry or
silent reservation reset occurs.

## Export actual observations

```bash
python3 -m traffic_sensing.reference_campaign export \
  --campaign outputs/my_bounded_reference_campaign \
  --output outputs/my_reference_data
```

Exports are local and inspect all completed captures:

| File | Contents |
| --- | --- |
| `traffic_intervals.csv` | Actual source intervals, client/source clocks, run and schedule provenance |
| `weather.csv` | Validated shared Beirut current weather with valid/availability timestamps |
| `intervals.geojson` | Source geometry and categories, graph version; direction/edge mapping unverified |
| `completeness.csv` | Every planned slot, attempt/missing status and accepted observation count |
| `expenses.json` | Distinct-run expense manifest with `purpose=reference`; final charges remain unreconciled |
| `report.json` | Capture completeness and separate traffic/weather counts; no trained-model claim |

Failed, missed and rejected data are never imputed as free flow or dry weather.
Exports do not attach expected path categories or duplicate observations for route
aliases. An export is a new directory, allowing earlier data/reviews to be preserved.

The existing conservative graph workflow consumes the exported intervals:

```bash
python3 -m traffic_sensing.match_traffic \
  --intervals outputs/my_reference_data/intervals.geojson \
  --output outputs/my_reference_matching
```

For the current unspecified-direction source, use the original `--captures` and explicit
road-section review, then `section_dataset` to construct recorded events. See
[the real ML study commands](RUN_REAL_ML_STUDY.md). This does not automatically turn
unreviewed geometry into labels. Physical source time and source-use verification remain
open; section observations never become directed labels without direction evidence.

No real campaign was started during implementation: a total acquisition cap has
not yet been supplied. The local preview is `outputs/reference_campaign_preview/`.
