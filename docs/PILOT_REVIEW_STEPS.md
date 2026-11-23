# Working with the November 17 pilot

**Update:** the graph repair and road-section review mode are now implemented.
Use [MONITORING_SECTIONS.md](MONITORING_SECTIONS.md) and
`outputs/pilot_section_review_map_20261117` for the rebuilt workflow. The commands and
results below describe the earlier, preserved directed-graph diagnostic.

The interactive review has already been generated at `outputs/pilot_review_map_20261117`.
It uses the three completed traffic captures. No scraping or training was performed.

## 1. Open the actual observations on a map

From the repository root:

```bash
python3 -m http.server 8001 --bind 127.0.0.1 \
  --directory outputs/pilot_review_map_20261117
```

Open **http://localhost:8001**. Keep that terminal running while using the map.
The default view loads local road data; the optional OSM background fetches ordinary map tiles.

1. Choose a capture time, displayed in Beirut time.
2. Choose `unmatched` under matching status.
3. Tick **Show original cached OSM ways**.
4. Click an orange fragment or use **Next**. The details show the closest processed graph edge,
   its distance/angle, and original OSM ways passing the original matching tolerances.
5. Change the status filter to `ambiguous_direction`. Select a candidate edge to highlight
   that edge and its graph direction. The two directions can share exactly the same geometry.

Orange/blue/teal are diagnostic colours, not traffic categories. The source category is listed
as `raw_speed_level`; these historical captures are not a live traffic view.

## 2. What the offline comparison found

All **228 unmatched fragments** have candidate geometry in the original OSM cache passing
the same three-point distance, angle, and projected-span checks. The closest cached candidates
belong to **OSM ways 377716482 and 449599825**, both tagged `tertiary`.

This isolates missing/shifted geometry in the processed graph as a concrete issue to investigate.
It does not prove which cleaning operation caused it, driving access, or source traffic direction.
The existing graph export discards OSM way IDs, preventing direct provenance lookup there.

Inspect `outputs/pilot_review_map_20261117/unmatched_diagnostics.csv` for every fragment and
`diagnostics.json` for all cached candidates and metrics. Repeated fragments across captures
are observations, not additional distinct roads.

The corresponding graph-builder change is to save a monitoring snapshot **before** intersection
consolidation/component pruning/parallel-edge removal, retaining OSM way IDs and original geometry;
derive a separate routing graph for A→B selection. The earlier diagnostic did not rebuild it.
A rebuilt snapshot changes graph IDs/version and requires rematching before new reviews.
That repair and rematching have since been performed in the section workflow linked above.

## 3. Save reviews only when evidence supports them

Choose **Uncertain** and enter your name when direction remains unknown. Use **Accept directed
match** only when independent source evidence establishes which candidate direction the traffic
measurement describes. A nearby road, an arrow in this viewer, or an OSM one-way tag is insufficient
by itself. Missing source direction cannot be recovered by pressing a button or lowering thresholds.

Click **Save decision locally**, then **Download reviews.csv**. Save the download as
`outputs/pilot_graph_review_20261117/reviews.csv`. Drafts are keyed by matching version in this
browser; download the CSV before clearing browser storage. The viewer does not modify original files.

Apply the reviews using the **same captures, graph and settings**:

```bash
python3 -m traffic_sensing.match_traffic \
  --capture \
    outputs/pilot_20261117/captures/20261117T0830-traffic-16_39227_26227_r0.json \
    outputs/pilot_followup_20261117/captures/20261117T0910-traffic-16_39227_26227_r0.json \
    outputs/pilot_followup_20261117/captures/20261117T0925-traffic-16_39227_26227_r0.json \
  --reviews outputs/pilot_graph_review_20261117/reviews.csv \
  --output outputs/pilot_graph_reviewed_20261117
```

The output directory must be new. Check `report.json` for `confirmed_directed_fragments` and
`directed_observations.json` for accepted partial observations. All-uncertain reviews correctly
produce zero accepted observations. This command neither trains a model nor labels entire roads.

## Regenerate the review for a future matching run

```bash
python3 -m traffic_sensing.review_map \
  --matches outputs/pilot_graph_review_20261117 \
  --osm-cache cache/cf319b821af5d140cea6e150acfef501ebeaee42.json \
  --output outputs/pilot_review_map_next
```

Use a fresh output directory. `--osm-cache` is optional and always reads an existing local file.
Graph/observation version checks prevent mixing a new graph with old fragment reviews.

## Before model training

The two immediate dependencies are the graph geometry repair and verifiable source direction
(or an explicitly redesigned model operating on undirected road sections). Do not spend on a large
campaign before resolving these. These three nearby captures are insufficient for the existing
multi-day held-out training pipeline, even after their matches are reviewed.
