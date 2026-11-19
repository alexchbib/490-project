# Original monitoring geometry and undirected traffic sections

Steps 1 and 2 are implemented. Original road shape and provenance are preserved in a
monitoring snapshot. Traffic can be matched/reviewed as **road-section observations with
unspecified direction**. Directed road arcs remain available for A→B route selection.

## Open the rebuilt pilot now

```bash
python3 -m http.server 8001 --bind 127.0.0.1 \
  --directory outputs/pilot_section_review_map_20261117
```

Open **http://localhost:8001**. Select a capture and fragment. Select its candidate
**section**, inspect the original shape, and enter a spatial explanation under
**Spatial match evidence**. Accepting a section does not require source-direction evidence;
it also never creates a directed traffic label. Use uncertain/reject where spatial identity
is unclear, especially at parallel roads or junctions. No real reviews were filled automatically.

Save decisions locally and download `reviews.csv`. Save it as
`outputs/pilot_section_matches_20261117/reviews.csv`. The CSV is bound to this graph and
matching run; old directed reviews cannot be applied to this rebuilt snapshot.

## What was rebuilt

`outputs/monitoring_graph_20261117_v2/` contains:

| File | Purpose |
| --- | --- |
| `monitoring.graphml` | Original geometry and explicit section identities; all source road components and parallel ways retained |
| `routing.graphml` | Directed arcs with statically supported car access; same section keys link routes to monitoring sections |
| `sections.geojson` | One original geometry per section, OSM way IDs and member directed-edge IDs |
| `report.json` | Source cache hash/date, both graph versions, counts and limitations |

The local Overpass cache is dated **2026-11-06**. It yields **26,200 sections**,
**42,092 monitoring arcs**, **42,026 routing arcs**, and **24 weak components**.
Intermediate OSM shape nodes remain in geometry and `source_node_ids`; only section
endpoints/junctions are represented as connected graph nodes. No coordinates are moved.
The importer splits a way at shared OSM nodes, not at visual coordinate crossings.
It retains parallel ways, loops and disconnected roads. Original OSM tags are stored.

The main `build_beirut_network.py` now also exports monitoring/routing snapshots
**before** consolidation or routing cleanup, with `retain_all=True`. Its existing cleaned
outputs remain compatible with the older workflow. That online builder still requires the
OSMnx dependencies. The offline cache command below needs no OSMnx or new download.

The cached network's extent remains limited: this rebuild does not establish complete
coverage to Nahr el Kalb or recover roads absent from the original cache.

## Pilot results

The same three completed captures still contain **31 source observations / 520 fragments**.
The rebuilt road-section matcher reports:

| Result | Count |
| --- | ---: |
| One section within the near-tie tolerance | 514 |
| Unmatched fragments | 6 |
| Source length with spatial candidates | 98.846% |
| Accepted section observations before human review | 0 |
| Directed observations | 0 |

The previous processed graph supported candidates for 56.226% of source length.
This comparison measures geometric support, **not matching accuracy**, training readiness,
live coverage or cost savings. The six remaining fragments are retained as unmatched;
the distance/angle thresholds were not relaxed to force them onto a road.

## Reproduce from the existing cache

Use new output directories; existing results are protected against overwriting.

```bash
python3 -m traffic_sensing.monitoring_graph \
  --osm-cache cache/cf319b821af5d140cea6e150acfef501ebeaee42.json \
  --output outputs/my_monitoring_graph

python3 -m traffic_sensing.match_traffic \
  --graph outputs/my_monitoring_graph/monitoring.graphml \
  --observation-unit road_section \
  --capture \
    outputs/pilot_20261117/captures/20261117T0830-traffic-16_39227_26227_r0.json \
    outputs/pilot_followup_20261117/captures/20261117T0910-traffic-16_39227_26227_r0.json \
    outputs/pilot_followup_20261117/captures/20261117T0925-traffic-16_39227_26227_r0.json \
  --output outputs/my_section_matches

python3 -m traffic_sensing.review_map \
  --graph outputs/my_monitoring_graph/monitoring.graphml \
  --matches outputs/my_section_matches \
  --osm-cache cache/cf319b821af5d140cea6e150acfef501ebeaee42.json \
  --output outputs/my_section_review_map
```

`match_traffic` automatically selects section mode for new monitoring-schema graphs.
`--observation-unit directed_edge` remains available for a source with verified direction.
Section mode refuses a legacy graph lacking explicit section/provenance identities; it
never groups roads merely because they are close or share endpoints.

## Apply the reviews downloaded from the prepared pilot map

```bash
python3 -m traffic_sensing.match_traffic \
  --graph outputs/monitoring_graph_20261117_v2/monitoring.graphml \
  --observation-unit road_section \
  --capture \
    outputs/pilot_20261117/captures/20261117T0830-traffic-16_39227_26227_r0.json \
    outputs/pilot_followup_20261117/captures/20261117T0910-traffic-16_39227_26227_r0.json \
    outputs/pilot_followup_20261117/captures/20261117T0925-traffic-16_39227_26227_r0.json \
  --reviews outputs/pilot_section_matches_20261117/reviews.csv \
  --output outputs/pilot_sections_reviewed_20261117
```

Accepted records are in `section_observations.json`, with `section_id`, stable source
`section_key`, OSM way IDs, partial section bounds, source geometry, original clock fields,
source payload hash, reviewer and spatial evidence. `reviewed_section_coverage.csv` counts
overlapping geometry once across captures; it is not instantaneous coverage.
`directed_observations.json` stays empty in section mode. Simultaneous conflicting
categories on the same section fraction are withheld, rather than assigned to opposite flows.

## A→B routing stays directed

For new candidate generation:

```bash
python3 -m traffic_sensing.route_candidates \
  --graph outputs/monitoring_graph_20261117_v2/routing.graphml \
  --output outputs/my_rebuilt_route_candidates
```

Both exports carry the same `section_key`/`section_id` mapping, but distinct graph versions.
Route intent is expected geometry, not a traffic observation. Rebuild candidate pools for the
new routing graph; old edge IDs/models/reviews do not transfer across graph versions.
The routing projection also respects `routing_allowed` when given the monitoring graph.
Conditional/dynamic access is excluded from static routing; turn restrictions are not modeled.
Static speed defaults estimate routing cost and are not traffic labels.

## Boundary of this implementation

No paid collection or training was started. Physical source observation time remains unknown.
This implements the geometry and observation-unit changes, including review and export.
The [section-aware event/training pipeline](RUN_REAL_ML_STUDY.md) now consumes these exports,
preserving section identities, partial support and clocks through replay and cost projection.
It does not copy a section category to its two member arcs. Multi-day reference data and spatial
validation are still required before reporting real model accuracy or operating savings.
