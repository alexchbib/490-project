# Local Beirut traffic observation map

Standalone research viewer, not a deployed Site or live collector. From the repository root:

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory map_viewer/dist
```

Open http://localhost:8000 in your browser. Stop with Ctrl+C. On startup the viewer
automatically loads `dist/data/latest.geojson`, then checks it every 10 seconds.
If no local feed exists yet, it shows clearly labeled illustrative geometry near
Beirut. Leaflet is vendored; basemap tiles require internet.

If all roads appear grey after a saved sweep, choose **Display time → Saved snapshot ·
show captured colors**. The clock moves to the latest available saved observation and a
banner identifies the historical snapshot. Original timestamps are preserved. **Current
time** checks freshness against the present; data older than 30 minutes is grey by default.
Snapshot mode still withholds unavailable records and preserves verified source age.

## Saved graph study

After `python3 -m traffic_sensing.course_study --demo --output outputs/my_course_study`,
choose **Open saved graph study** and select `outputs/my_course_study/map/study.json`.
The import pauses automatic capture loading and uses the saved replay clock. Layer
controls show full target roads in grey, retained source fragments, expected paths
and A/B endpoints. Popups show collection time; the panel shows reservation usage
and unknown target length. The stale threshold and fit controls work on this snapshot.
The synthetic traffic label remains visible; expected paths are never congestion
observations. **Load latest local captures** returns to the standard capture view.

The [regional plan](../docs/REGION_PLAN.md) adds an editable draft target outline from the
seaside to Khalde, the end of Dbayeh, and Sin el Fil/Hazmieh/Baabda. Generate it with
`python3 -m traffic_sensing.plan_region` and reload the page. The map initially fits
that target; traffic colors appear only where observations exist. The boundary and
landmark dots do not indicate measured traffic or complete regional coverage.

If colored traffic is concentrated in one tiny area, the original request fetched
only one tile. To preview a sweep across the target, run
`python3 -m traffic_sensing.collect_region --max-total-charge-usd 2`.
Add `--execute` to collect with a privately configured `APIFY_TOKEN`. This starts
multiple potentially billable runs and publishes the feed after each success;
see [the batch limits and coverage details](../docs/REGION_PLAN.md#collect-across-the-region).

## Automatic import from your captures

Publish captures you have already downloaded, without making a network request:

```bash
python3 -m traffic_sensing.map_feed
```

Reload the viewer once to load the updated application. Every subsequent successful
traffic fetch through `apify_fetch` or `collect_region` also publishes this feed automatically. Within
10 seconds the open map loads the changed feed. **Map refreshes only read local files;
they never run Apify.** New provider observations still require collection.

The feed retains the latest usable snapshot for each collected area, removes old
geometry replaced by a newer area snapshot, and resolves overlapping observations
by their capture times. Exact geometry hashes are not persistent road identities.
Incomplete captures do not overwrite usable data. Conflicting same-time intervals
are excluded. Source observation times are not invented: popup collection times and
unknown observation times remain separate.

The feed is written atomically and ignored by Git. To publish a custom capture folder:

```bash
python3 -m traffic_sensing.map_feed --captures outputs/captures
```

Manual file import and **Load sample** pause automatic loading so your chosen data
is not replaced. Click **Load latest local captures** or check the auto-load option
to resume. A failed local refresh retains the displayed snapshot and reports the
problem. This is an observation viewer, not an automatic collection scheduler.

## Categories and age

| Imported property | Display |
| --- | --- |
| `speed_level: 1` / `congestion: NORMAL` | White: very little congestion |
| `speed_level: 2` or `3` / `congestion: SLOW` | Yellow: some congestion |
| `speed_level: 4` / `congestion: TRAFFIC_JAM` | Red: high congestion |
| `speed_level: 6` / `congestion: closed` | Purple: road closed |
| Unknown category | Gray |

Numeric levels above are the community Actor's codes, **not** the experiment's
zero-based labels. Always use a source-specific adapter. Timestamped stale observations
turn gray. Untimed observations use dashed lines; import time is not observation time.
Optional `observed_at`/`observedAt` fields should be ISO timestamps with timezone.
You can enter a known snapshot observation time in the sidebar. Click intervals for
details. Ages update every minute; this does not fetch new provider traffic. Local
capture changes load automatically when auto-loading is enabled. Missing roads have
no traffic overlay.

Accepts LineString/MultiLineString Features, FeatureCollections, arrays of either,
and explicit `geojson` wrappers. Coordinates are `[longitude, latitude]`. It does not
infer direction or stable road IDs. Place/business exports cannot supply traffic lines.

## Apify pilot

Original Actor ID `nwua9Gu5YrADL7ZDj` is `compass/crawler-google-places`: businesses,
reviews, etc. Popular times and business occupancy are not road congestion.

An alternative to **pilot, not an independently tested recommendation**, is:
https://apify.com/romy/google-maps-traffic-scraper . It advertises traffic LineStrings
and speed levels. A minimal central-Beirut input:

```json
{"lat":"33.8938","lon":"35.5018","zoom":17,"radius":0,"seconds":-1}
```

Radius 0 is one tile, not all Beirut. The author describes `seconds: -1` as current
traffic; other values describe weekly patterns, **not dated historical snapshots**.
Verify Beirut coverage, live updates, directionality, runtime, output, and billing.
The README and input schema disagree on example per-tile rates: use current Console
Pricing/Billing rather than copying those example prices.

Run a pilot in Apify Console, then export Dataset JSON and import it here manually. Alternatively:

```bash
# Preview payload and tile count; no token/network call required.
python3 -m traffic_sensing.apify_fetch

# After privately setting APIFY_TOKEN, this starts a potentially billable run:
python3 -m traffic_sensing.apify_fetch --execute --output outputs/apify_traffic.json
```

The helper now saves the run ID, downloads the Dataset after polling, and supports
traffic/weather with explicit per-run charge caps. Timeouts can leave a run active:
check Console before retrying. Daily budgets still need orchestration. No live run
was made during implementation. See [the integration guide](../docs/APIFY_INTEGRATION.md).

## Consequence for optimization

This Actor selects **center/zoom/tile radius**, not an A→B path. Use tiles/areas as
candidate actions and tile units as costs, deduplicating overlaps by tile ID. Replace
the scheduler's query/coverage construction and cost accounting. Stable directed road
matching is still necessary to train the graph-based model. Don't assume undirected
GeoJSON lines observe both travel directions.

Keep A→B optimization with a route-based source such as the official Routes transport.
Do not treat a tile run as one unit-cost route query.

The generic demo uses an OpenStreetMap basemap. Confirm source-specific storage/display
permissions before using acquired provider data; official Google Routes responses
have their own display requirements. This demo does not establish those permissions.

Tests: `node --test map_viewer/tests/model.test.mjs map_viewer/tests/feed.test.mjs`.
Input normalization, category mapping, stale states, refresh changes/failures, and
manual-import pause behavior are checked. No graphical browser automation is installed,
so rendering has not been browser-verified here.

Leaflet 1.9.4 (BSD-2-Clause): https://leafletjs.com/examples/geojson/ ; license in vendor/.
