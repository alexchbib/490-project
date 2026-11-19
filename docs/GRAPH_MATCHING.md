# Matching actual traffic intervals to the frozen graph

The B07 implementation proposes graph-edge matches for actual saved source geometry,
reports ambiguity and partial coverage, and supports explicit review. It does not
scrape, predict traffic, train a model, update the live map, or mark expected A→B
paths as observed.

**Source limitation:** the current Actor output does not provide verified traffic
direction. A LineString's coordinate order, an expected route, or a uniquely nearby
one-way edge does not establish which flow its congestion category describes.
Consequently, an automatic spatial candidate is not a confirmed directed observation.

## Run an offline pilot on existing captures

```bash
python3 -m traffic_sensing.match_traffic \
  --captures outputs/captures \
  --max-intervals 500 \
  --output outputs/my_matching_pilot
```

The input loader checks successful capture/run metadata, current rather than weekly
traffic, timestamps, request footprint and reported cap usage. Wrong-location context
is filtered; skipped captures and normalization diagnostics remain in the report.
It does not associate historical area captures with a newly selected A→B query.
Repeated imports of identical observations are deduplicated. Real repeats at different
collection times remain separate observations.

For a new corridor batch, normalize its actual captures first, then match them:

```bash
python3 -m traffic_sensing.route_acquisition --normalize-batch outputs/route_batches/YOUR_BATCH
python3 -m traffic_sensing.match_traffic \
  --intervals outputs/route_batches/YOUR_BATCH/normalized/intervals.geojson \
  --output outputs/my_batch_matches
```

Normalized inputs must declare the exact graph version in both file metadata and
each interval. A preview-only batch contains no observations; matching it does not
manufacture any. `--capture path1.json path2.json` selects particular raw captures.
`--graph` and `--region` choose explicit local inputs. Output directories must be new
so reviewed annotations and previous results cannot be overwritten accidentally.

`--max-intervals 0` processes all accepted observations; 0 is the default. A positive
limit uses a reproducible, uniformly sampled observation subset with `--seed 42` by
default. This is not a geographically balanced or independent accuracy evaluation.
Repeated snapshots of a location can occur in the subset. The report records accepted
input counts, selected counts, seed, skipped files and whether a subset was used.

## What the matcher checks

1. Project the graph and observations into local approximate metres centered on
   the graph. A local equirectangular calculation is bounded to a 100 km radius and
   latitudes below 70° in absolute value. It is not Web Mercator distance or a precise
   surveying projection. Wrong-city or invalid interval parts are rejected together.
2. Divide each line part into fragments no longer than 15 m. MultiLineString parts
   remain separate; no connector across their gaps is invented.
3. Use a spatial index to find nearby edges. Check start/middle/end distances, local
   axial alignment and positive projected progress along the edge. Perpendicular
   crossing roads are not accepted merely because they intersect the source line.
4. Keep every eligible candidate, with edge ID, name/class, distance, angle, projected
   partial range and topology-orientation diagnostics. Parallel and opposing edges
   remain separate. Coordinate order is ignored for traffic-direction inference.
5. Classify fragments as a single spatial candidate with unverified direction,
   ambiguous direction, ambiguous parallel edges, ambiguous roads, or unmatched.
   Near ties use mean distance within 3 m of the best candidate. All eligible edges
   remain available for review, including alternatives outside that near-tie margin.

Defaults are `--distance-m 12`, `--angle-degrees 25`, `--ambiguity-margin-m 3`, and
`--segment-m 15`. These are initial engineering tolerances, **not calibrated error
bounds**. Three-point distance and local-angle checks are a heuristic, not an exact
trajectory matcher. Curves, offset overlays, junctions, bridges/tunnels, omitted
roads and upstream simplification can still cause false or missing candidates.

Graph geometry is oriented internally against its u/v nodes where identifiable;
reversed geometry is logged and the original graph is not changed. Loops or geometry
whose topology orientation cannot be established cannot become directed observations
through this review path. This graph-orientation check says nothing about source
traffic direction.

## First measured pilot

The implementation processed 500 seeded observations selected from 11,678 usable
saved observations from 25 October. With the default tolerances it produced:

| Fragment result | Count |
| --- | ---: |
| Single spatial candidate, traffic direction unverified | 3,835 |
| Opposing-direction ambiguity | 1,560 |
| Other road ambiguity | 700 |
| Unmatched | 864 |
| Total fragments | 6,959 |

Spatial candidates existed for **87.6% of the sampled source length**. This fraction
weights source geometry fragments, including repeated observations; it is not
matching accuracy, unique road coverage, or citywide monitoring quality. No real
direction reviews were entered, so **confirmed directed fragments remain zero**.
The fixed target still includes all 20,237 exported target directed edges. Missing
northern roads are not invented or removed from the stated graph limitation.

Artifacts for that pilot are under `outputs/graph_matching_beirut_500/`.

## Inspect and review

| File | Purpose |
| --- | --- |
| `report.json` | Input provenance, tolerances, counts, graph version and limitations |
| `matches.geojson` | Actual source fragments, all candidate edges, partial ranges and review state |
| `review_samples.png` | Twelve reproducible panels stratified across spatial result statuses |
| `review_sample.csv` | Full segment IDs corresponding to the panels, with candidate IDs |
| `review_template.csv` | Annotation rows bound to the exact graph/input/settings match version |
| `directed_observations.json` | Only accepted, nonconflicting, reviewed partial-edge observations |
| `reviewed_fragment_coverage.csv` | Union of reviewed projected ranges per edge across selected dates |

In the panels, orange shows the actual source fragment, blue shows eligible graph
edges, and grey shows nearby roads. Labels are graph edge IDs. Panels support spatial
inspection but do not themselves reveal the direction or vertical level of traffic.
The twelve status-stratified examples are not a representative accuracy sample.

Copy the review template to a separate CSV, retain the rows to annotate, and fill:

- `decision`: `accept`, `reject`, or `uncertain`; leave others `pending`.
- `edge_id`: an eligible edge ID for an acceptance.
- `reviewer`: who performed the review for every non-pending decision.
- `direction_evidence`: for acceptance, describe independent evidence that the
  source category applies to that directed flow, rather than just geometric proximity.

The program checks the presence and consistency of these fields; it cannot establish
that the reviewer's evidence is true. Do not fill acceptance rows automatically from
nearest edges or assume source coordinate order is verified direction. If direction
cannot be established, retain `uncertain`; the directed observation remains unknown.

Rerun the exact same inputs, settings and subset with the reviewed CSV into a new
directory, for example:

```bash
python3 -m traffic_sensing.match_traffic \
  --captures outputs/captures --max-intervals 500 \
  --reviews outputs/my_reviews.csv \
  --output outputs/my_matching_reviewed
```

Changed graph, selected records, source payload or matching settings invalidate the
review version. Unknown/duplicate segment IDs, ineligible edges, missing evidence,
and mismatched versions are refused. Overlapping reviewed fragments with conflicting
categories at identical collection/availability times are withheld from directed
observations. Pending/rejected/uncertain fragments never become free flow.

Accepted observations preserve source payload hashes, raw category, collection and
availability times, nullable provider time, evidence and reviewer. Their scope is
**partial edge fragments**, with start/end positions in the internally oriented edge
geometry. A category is not copied to the rest of the edge or the opposite direction.
Projected range union across dates is a geometric diagnostic, not simultaneous
traffic coverage or a freshness metric.

## What is still required

Original-geometry monitoring and explicit unspecified-direction **road-section** matching,
review and export are now available in [MONITORING_SECTIONS.md](MONITORING_SECTIONS.md).
This resolves the need to invent a traffic direction for the current Actor's spatial data.
The directed workflow described above remains available for a source with direction evidence.

The candidate engine and review/export workflow are implemented and tested. B07
still needs a real independently reviewed sample, direction/source validation and
tolerance assessment. B02 is material: if the Actor cannot support directional
interpretation, the team must choose a suitable source or explicitly scope observation
state to undirected spatial intervals. Neither direction nor a road-level category
should be fabricated to unblock training.

The existing geometry-based trainer is unchanged. Preparing graph-edge labels needs
an explicit treatment of partial/conflicting observations, supported identity/direction,
and repeated independent reference data. Static OSM speeds and expected paths remain
separate from collected traffic.

The [real-graph replay engine](GRAPH_REPLAY.md) now supports partial observations,
delays, failures and hidden reference gaps using a separately labeled synthetic
fixture. It provides the B09 baseline/evaluation foundation while real source review
and repeated reference collection remain open. It does not treat spatial candidates
as verified directed observations or convert them into synthetic "real" training data.
