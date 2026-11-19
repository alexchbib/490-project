# Greater Beirut monitoring extent

The editable draft is [config/greater_beirut.geojson](../config/greater_beirut.geojson).
It covers the requested seaside, including Ain el Mreisseh, south through Khalde,
north to the end of Dbayeh near Le Royal, and east through Sin el Fil, Hazmieh, and Baabda.
The polygon is a **planning envelope**, not a municipal boundary, a verified coastline,
or evidence of traffic coverage. Landmarks are approximate locality reference points;
they are not optimized measurement locations. Coordinate references are retained in
the GeoJSON metadata.

## Prepare the region without collecting anything

```bash
python3 -m traffic_sensing.plan_region
```

This creates:

- `outputs/region_plan/candidate_tiles.csv`: distinct radius-zero candidate tiles.
- `outputs/region_plan/plan.json`: tile counts and six landmark seed requests.
- `map_viewer/dist/data/region.geojson`: outline and landmarks for the local viewer.

At zoom 17 the current draft intersects **1,837 tiles**. A single sweep of that entire
grid would require 1,837 tile units before retries or auxiliary collection. That is
not the proposed polling schedule, a monetary estimate, or an optimized subset.
The envelope includes some sea/non-road areas. A road mask or measured coverage
survey is needed to discard useless candidates before evaluating citywide selection.
Standard tile geometry: https://wiki.openstreetmap.org/wiki/Slippy_map_tilenames .

The original capture is just one small tile. Planning the region neither fetches
the rest nor fills missing areas with guessed conditions. Unobserved roads remain
without a traffic overlay. Refresh the local viewer once after generating the region;
it fits the draft extent on startup. **Fit target region** restores that view;
**Fit observations** zooms to collected conditions.

## Collect across the region

Use the regional collector instead of repeatedly fetching the single central tile.
Preview first; this only writes local planning files:

```bash
python3 -m traffic_sensing.collect_region --max-total-charge-usd 2
```

With the current boundary its defaults are zoom 16, radius 2, and an allowance of
1,000 fetched tile units. The plan has **30 disjoint 5×5 tile patches**, or **750
fetched tile units**, intersecting all **492 target cells** at that zoom. Extra cells
fall outside the boundary or over sea/empty areas. All fetched cells count against
the allowance. Grid coverage is not a guarantee that traffic is returned for every
road. Zoom 16 is a broader initial survey; compare road detail to zoom 17 before
choosing a production resolution.

After setting `APIFY_TOKEN` privately, explicitly execute a potentially billable sweep:

```bash
python3 -m traffic_sensing.collect_region --max-total-charge-usd 2 --execute
```

Here **$2 is the selected maximum batch budget, not a cost estimate**. The collector
divides it across 30 provider run caps, rounding down to $0.066666 each. Their sum
is $1.999980. Each run uses Apify's `maxTotalChargeUsd` parameter; reconcile actual
charges in Console. Current API documentation:
https://docs.apify.com/api/v2/actors-runs-post . A cap can prevent complete output;
the collector stops if the provider reports fetching fewer tiles than requested,
reports conflicting fetch counts or request metadata, returns geometry entirely
away from the requested patch and its nearby context envelope, or reports usage
over its cap. Large results can
contain multiple chunks that repeat the same run-wide fetch count; the collector
counts that report once. Returned feature tile IDs and road geometry can extend
beyond the requested fetch square: this is recorded as a diagnostic, not treated
as proof of extra paid requests. Requested patches are disjoint, but returned road
features can overlap. Tiles without features are not automatically treated as
unfetched. Missing provider footprint information remains unknown, rather than
claimed as coverage. Observed buffering has not been independently verified
against the provider's underlying tile requests.

A coastal/offshore acquisition square can return only nearby shoreline roads.
That case can continue when every output chunk supplies complete matching request
metadata and the same full requested tile count. It is recorded as
`context_only_geometry`, with zero feature bounds intersecting the requested patch;
it does not establish in-patch road coverage. The nearby envelope extends one
patch-width/height on each side, a bounded compatibility check rather than an
assertion about the provider's buffering. Entirely distant data, missing metadata
for nearby-only output, wrong request metadata, and under-fetches still stop the
batch. Failed checks now name the specific reason. Validation runs before map
publication, so rejected new captures are saved for inspection without being
published by that collection attempt.

Requests run sequentially, prioritizing landmark patches. Each successful capture
and its sidecar is saved directly under `outputs/captures/`, and the local map feed
is rebuilt. An open viewer with automatic loading enabled picks up published changes
within 10 seconds. This is one sweep; it does not schedule recurring paid collection.
Its snapshots have different collection times, and source observation times remain
unverified. Nothing fills unobserved roads with predicted conditions.

Every invocation creates a new directory under `outputs/regional_batches/` containing:

- `plan.json`: exact requests, tile allowance, target-cell coverage, and monetary caps.
- `planned_patches.geojson`: planned footprints, explicitly labeled as uncollected.
- `execution.json`: execution-only journal with reservations, attempts, capture paths,
  preliminary usage, and footprint diagnostics.

All requested caps and tile units are reserved before the first call. An error or
interruption stops the batch, keeps reservations, and never retries or resumes
automatically. Inspect the journal, capture sidecars, and Console before starting
another sweep; a timed-out client can leave an Actor active. Creating a new execution
over an existing journal is refused. Explicit audited continuation is described
below. The allowance applies to this batch, not all collection in a
day or simultaneous batches; it excludes separate weather collection.

### Continue after a local validation stop

If the Actor succeeded and the batch stopped afterward, inspect the existing batch
without making requests or modifying its files:

```bash
python3 -m traffic_sensing.collect_region --resume outputs/regional_batches/20261025T182059752823Z
```

To continue that batch's unattempted requests, keeping its original caps, add
`--execute` to the same command. Do **not** provide a new monetary budget:

```bash
python3 -m traffic_sensing.collect_region --resume outputs/regional_batches/20261025T182059752823Z --execute
```

The audit requires a contiguous prefix of successful attempts with matching saved
capture inputs, Actor and run IDs, terminal `SUCCEEDED` metadata, valid footprints,
and unchanged cap/tile reservations. It skips those captures and starts at the
next request; it never redistributes their caps or retries an uncertain request.
The corrected footprint check accepts this batch's first capture: all 15 chunks
repeat `tiles_fetched: 25` and matching request metadata, while returned roads
extend outside the original square. The first request is kept, not fetched again.
The same batch's request 10 reports complete matching inputs and 25 fetched tiles,
but its offshore square has only nearby shoreline output. It is retained with a
nearby-only diagnostic; an audited resume skips all ten successful captures and
continues at request 11 using the original caps.

Resume is refused for uncertain/polling failures or missing/corrupt captures. An
exclusive `.execution.lock` prevents simultaneous execution of one batch. A force
kill can leave the lock behind; inspect the process and provider state before
manual recovery. No automatic continuation runs in the background.

For a smaller, geographically dispersed pilot, preview:

```bash
python3 -m traffic_sensing.collect_region --max-tiles 150 --max-total-charge-usd 0.50
```

This selects six disjoint patches, prioritizing all six landmarks before spreading
to other patches. It is **partial regional coverage**, not a complete sweep. To
execute that pilot add `--execute`. Higher detail is available with `--zoom 17`;
the preview reports its larger full-sweep tile requirement and explicitly flags a
partial plan when it exceeds `--max-tiles`. No allowance expands automatically.

## Named pilot locations

These commands preview requests only:

```bash
python3 -m traffic_sensing.apify_fetch --area ain-el-mreisseh
python3 -m traffic_sensing.apify_fetch --area khalde
python3 -m traffic_sensing.apify_fetch --area dbayeh
python3 -m traffic_sensing.apify_fetch --area sin-el-fil
python3 -m traffic_sensing.apify_fetch --area hazmieh
python3 -m traffic_sensing.apify_fetch --area baabda
```

Each default request covers **one tile near the landmark**, not the entire neighborhood
or the road corridor between landmarks. Add `--execute --max-charge-usd 0.05` only
when you intend to start a potentially billable run and have set `APIFY_TOKEN` privately.
Per-run caps do not form a shared regional daily budget. Use `collect_region` for
a batch with a shared reservation. `plan_region` remains a local-only grid exporter.

## How this enters optimization

The polygon defines the evaluation target, and tiles are possible acquisition actions.
Next, identify road-bearing candidates and measure which stable road intervals each
tile actually observes. Existing recommendation uses areas with prior captures; the
uncollected planning grid is not automatically eligible for learned prioritization.
Initial discovery/sentinel observations are needed before learning their behavior.

Keep a fixed target road network when comparing strategies. Count missing/stale
roads, not only successfully collected ones; otherwise a small monitored subset can
appear artificially good. Compare schedules at equal overall collection budgets.

A useful staged rollout is the seaside and principal north/south/east corridors,
followed by a measured expansion into side roads. Which corridors get priority and
how many tiles fit the budget should come from measured coverage and validation,
not just the landmark locations. The planner and regional discovery sweep use a
deterministic coverage heuristic, not a proven optimal schedule. The planner makes
no network requests; only explicit `collect_region --execute` starts its runs.
