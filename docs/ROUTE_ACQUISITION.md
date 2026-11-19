# Tile-backed acquisition for selected A→B corridors

`traffic_sensing.route_acquisition` connects the saved route selections to the
existing Apify tile collector. It implements the **tile-backed option of B06**.
It does not turn the Actor into a literal route API: endpoints define expected
OSM paths, and tiles crossing those paths define the acquisition requests.
B02 source validation and B07 matching to directed roads remain open.

## Preview without scraping

After candidate expansion and its benchmark, run:

```bash
python3 -m traffic_sensing.route_acquisition \
  --selection outputs/expanded_route_candidates/comparison/expanded/selected_routes.json \
  --allowance 20 \
  --max-total-charge-usd 2
```

This reads the expanded pool by default, validates graph/region/query versions,
checks the selected paths against that pool, and writes a new timestamped directory
under `outputs/route_batches/`. It makes no provider request. The `$2` value is an
illustrative traffic-batch cap; it is not a recommended or optimized daily budget.

Each new batch contains:

| File | Meaning |
| --- | --- |
| `plan.json` | Versioned intent, A/B coordinates and node IDs, expected edge paths, shared tile requests and caps |
| `planned_patches.geojson` | Requested patch polygons and associated query IDs; planned geography only |
| `execution.json` | Created only on explicit execution; reservations, run IDs, attempts and failures |
| `normalized/acquisitions.json` | Local import of actual attempts, timing, diagnostics, raw usage and intended queries |
| `normalized/intervals.geojson` | Accepted actual returned geometry/categories; direction unverified and graph IDs null |

The normalizer creates the last two files after execution, or when invoked
separately. Existing batch directories cannot be overwritten. `--output` chooses
a fresh batch directory; `--captures` chooses the raw capture folder for execution.
Inputs, the frozen graph and saved optimizer results are not modified.

For the original 870-query pool, specify both its candidate and selection files:

```bash
python3 -m traffic_sensing.route_acquisition \
  --candidates outputs/route_candidates/candidates.json \
  --selection outputs/route_optimization/selected_routes.json \
  --allowance 20 --max-total-charge-usd 2
```

`--allowance` chooses a selection already saved by the optimizer. It does not rerun
optimization or set the Actor's cost. In particular, an allowance of 20 abstract
route requests does **not** imply 20 tile requests or 20 billable units.

## Tile planning and cost accounting

The planner intersects every segment of each expected route with Web Mercator tile
boxes. Checking only road vertices would miss tiles along long segments. Boundary
touches are included conservatively. Complete paths outside the target polygon still
contribute acquisition tiles; the monitor's evaluation target remains unchanged.

Tiles are grouped into fixed, disjoint squares of side `2 * radius + 1`. A shared
square is requested once per batch and retains all associated A→B query IDs.
Opposing routes can share a request without merging their directed graph identities.
Radius 0 fetches individual corridor tiles; radius 2 fetches 5×5 patches. All fetched
cells count, including cells outside the corridor and empty or sea cells.

The current expanded-pool selection at allowance 20 gives this **offline plan**:

| Setting, zoom 16 | Actor runs | Fetched tile units | Cells outside the route corridor |
| --- | ---: | ---: | ---: |
| Radius 0 | 265 | 265 | 0 |
| Radius 2, default | 25 | 625 | 360 |

Both use the same 265 unique corridor tiles. Independently fetching each route's
radius-2 patches would request 3,650 tile units; deduplication reduces that to 625.
These are planned counts, not measured charge savings. Radius 0 makes more starts;
radius 2 fetches more cells. Measured run/result/tile/compute charges are needed to
compare their dollar costs. Additional roads returned by a tile can be useful, but
planned tile presence alone does not establish observed road coverage.

`--max-tiles` defaults to 1,000. If complete selected corridors exceed it, planning
fails before any request. It does not silently truncate a route. Change the saved
selection allowance, zoom or radius, or explicitly raise the tile limit.
`--zoom` supports 10–18 and `--radius` supports 0–5.

The supplied batch cap is split equally across planned runs, rounded down to six
decimal places. Requested run caps sum to no more than the supplied total. This is
a reservation, not a predicted bill or guaranteed completed dataset. A tiny per-run
cap can stop a run before it returns all requested data. Reservations are retained
for failures and uncertain attempts; reported usage is a separate, potentially
incomplete/preliminary subtotal. Reconcile final charges with the provider.
This batch covers traffic only; weather, reference acquisition and later batches
need separate accounting against any project-wide spending limit.

The legacy spatial selector uses additive route costs. For tile-aware endpoint
choices, use `python3 -m traffic_sensing.optimize_patches` first; see
[ROUTE_OPTIMIZATION.md](ROUTE_OPTIMIZATION.md). This adapter accepts its saved
`selected_routes.json` too and verifies matching zoom/radius, patch IDs and fetched
tile count. The table above describes the older additive selection and should not
be interpreted as a benchmark of the new selector.

## Explicit collection and recovery

Adding `--execute` to a new-plan command starts potentially billable requests using
`APIFY_TOKEN` from the environment. The implementation reuses the existing regional
collector's sequential execution, persisted run IDs, batch lock, shared reservations,
footprint checks and no automatic retry behavior. Successful captures update the
existing local traffic map; this does not display graph-matched observations yet.
No execution was performed while implementing or testing this adapter.

To audit a saved successful prefix without new collection:

```bash
python3 -m traffic_sensing.route_acquisition --resume outputs/route_batches/YOUR_BATCH
```

Add `--execute` to that resume command only to collect its unattempted suffix.
Original caps, plan and capture folder remain in effect. Failed or uncertain attempts
are refused by the shared resume audit; inspect the saved run ID before deciding
how to recover. A completed batch is normalized locally without fetching again.
Concurrent execution of the same directory is refused. This is a per-batch ledger,
not a global daily ledger across independent processes or batches.

To regenerate derived observations from saved responses:

```bash
python3 -m traffic_sensing.route_acquisition --normalize-batch outputs/route_batches/YOUR_BATCH
```

This command makes no network calls. On a preview-only batch it records every
request as `NOT_ATTEMPTED`, with zero observations. It does not attach unrelated
historical captures to newly selected routes merely because their footprints overlap.

## Observation contract and remaining work

Normalization checks the saved plan fingerprint, journal reservations, request input,
Actor, cap, run identity, timezone-aware collection/availability order, advertised
current-traffic mode and response footprint. It retains source-native speed levels
1/2/3/4/6. Missing, failed, malformed, conflicting or rejected data does not become
free flow. Individual geometry outside the request's bounded nearby-context envelope
is discarded and counted, even if other returned roads are nearby. Valid nearby
roads outside the intended corridor are retained as additional actual intervals.

An acquisition record includes associated query IDs, requested input, nullable run
ID and timestamps, requested cap/tile units, reported usage and event counts, raw
capture hash, response diagnostics and normalization status. Intended endpoints and
expected paths live in the report's versioned query records. Actual intervals retain
their geometry, category, availability and capture identity. Association with a
query explains acquisition intent; it does not prove a returned interval belongs to
that route or reveal traffic direction. No provider observation time is invented.

The [B07 matching/review implementation](GRAPH_MATCHING.md) now consumes the normalized
intervals and proposes partial spatial matches on the frozen directed graph. This
acquisition output keeps `edge_id` null; matching results are written separately.
Only explicit direction-evidenced reviews can produce directed fragment observations.
Real source/manual validation remains open. Neither step trains a graph-edge refresh
model or proves live traffic accuracy. Repeated observations and independent reference
data are still needed afterward.
