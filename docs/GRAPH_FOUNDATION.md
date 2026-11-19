# Real graph foundation: first combined implementation

This implements the offline graph import/audit part of B03 and drafts the B01
interfaces needed by endpoint selection. It loads the teammate's existing local
GraphML export without rebuilding it or making network requests. Traffic matching,
automatic endpoints and ML-driven route scheduling remain separate backlog items.

## Run the audit

From the repository root, with project dependencies installed:

```bash
python3 -m traffic_sensing.audit_graph
```

This writes ignored local artifacts under `outputs/graph_foundation/`:

| File | Purpose |
| --- | --- |
| `manifest.json` | Graph and target-region versions, source hash, output paths |
| `report.json` | Counts, components, topology diagnostics, boundary and landmark gaps |
| `edges.csv` | Versioned edge IDs, lengths, target membership and routing-core membership |
| `roads.geojson` | Every loaded edge, with traffic explicitly unlinked |
| `graph_overview.png` | Static road network and monitoring boundary; no traffic colors |

Inputs default to `output/beirut_graph.graphml` and
`config/greater_beirut.geojson`. Flags include `--graph`, `--region`, `--output`,
`--landmark-radius-m`, `--expected-version` and `--no-plot`. The command writes
derived audit files only; it neither changes the source graph nor the live map feed.

## Current snapshot findings

- 11,476 nodes and 27,695 directed edges are loaded.
- 20,237 edges intersect the shared draft monitoring polygon. 7,458 source edges
  remain outside it and are retained, so future routing can traverse outside the
  target where necessary. These counts do not establish complete road coverage.
- The exported source has one strongly connected component and no parallel endpoint
  pairs or self-loops. The loader nonetheless supports and preserves those structures
  if a future export contains them; tests exercise parallel and disconnected roads.
- Nahr el Kalb is outside the graph's geographic bounds. Its reference point is
  approximately 1,594 m from the nearest exported node. Other named landmarks have
  nodes within the default 1,000 m diagnostic radius.
- The source builder already discarded some roads during cleaning. Their number
  cannot be reconstructed from this normalized export, so upstream omissions remain
  unknown rather than reported as zero.

**B03 is not fully complete:** extend/review the upstream extraction to cover the
agreed north, audit the pre-cleaning graph to quantify upstream removals, and review
the target polygon against the intended road coverage. No missing roads are invented.
The radius check is only a proximity diagnostic; a nearby node does not prove a
neighborhood's road network is complete. Length totals count both directed flows,
and include full boundary-crossing edges rather than clipped in-target length.

## Loader API and version contract

```python
import json
from pathlib import Path
from traffic_sensing.road_graph import load_road_graph, routing_view

manifest = json.loads(Path("outputs/graph_foundation/manifest.json").read_text())
network = load_road_graph(expected_version=manifest["graph_version"])

# MultiDiGraph: no new direction, parallel edge, loop or component is discarded.
graph = network.graph

# Optional read-only routing view; the monitoring graph remains intact.
core = routing_view(network, largest_strong_component=True)

# Resolve a recorded road reference with an explicit snapshot check.
u, v, key = network.edge_location(network.graph_version, edge_id=0)
road = graph.edges[u, v, key]
```

The graph version incorporates the full SHA-256 of the input bytes. It is
deterministic for an unchanged file. Any rebuild or source-byte change creates a
different namespace, even when the new export reuses numeric IDs. This intentionally
favors safe invalidation over silently treating different snapshots as equivalent.
It is not an assertion that OSM IDs or geometries remain stable between downloads.

The loader requires a directed GraphML snapshot, integer node IDs, unique nonnegative
edge IDs, `EPSG:4326` lon/lat geometry, finite positive `length_m`, and valid 2D WKT
LineStrings. Provided static speed/time attributes are typed and validated. It parses
boolean strings explicitly, so `"False"` does not become a true bridge flag.
Topology endpoints must agree with any supplied `u`/`v` attributes. It refuses bad
identities, units or geometry instead of making substitute straight roads.

Graph topology is frozen through NetworkX; algorithms can read it but cannot add or
remove roads. Store mutable traffic/cache state separately. Geometry endpoint gaps
are reported for inspection rather than silently reversing or moving roads.

## B01 draft interfaces for the next components

These are interface commitments for graph integration, not claims that collectors
and trained models already emit the new schema. Team/source decisions remain open.

| Entity | Required identity and meaning |
| --- | --- |
| Target road | `(graph_version, edge_id)`; `u`, `v`, and parallel-edge `key`; static geometry/length |
| Candidate query | `query_version`, `query_id`, `graph_version`, ordered origin/destination node IDs, expected edge IDs |
| Acquisition attempt | Query/version, backend, requested inputs, start/availability times, status, actual returned geometry, cost units and reported usage |
| Matched observation | Graph/version reference, source/raw category, collection/availability times, nullable source observation time, matching/direction quality |
| Policy cache | Last successfully available matched observation and its age; unknown is explicit |

The shared target is the draft Greater Beirut polygon. Source edges outside the
polygon remain available for routing and are marked separately. Opposing flows and
parallel edges remain separate road identities. A routing core does not redefine
the monitoring denominator. Roads missing from the source must be disclosed, not
inferred to be covered by the currently loaded graph.

Before real-data training, B02/B07 must fix the observation vocabulary and matching
criteria. Existing Apify `speed_level` records remain source-native and are not
silently remapped or relabeled by this step. Static free-flow times are not training
labels for actual traffic. Unmatched/ambiguous observations must not be assigned to
both directions. Total route durations alone do not create edge observations.

Operating query budgets remain experimental inputs. Reference-acquisition spending
is separate and must be bounded. Collection age is a proxy when the source's own
observation time is unknown. No source/backend selection or paid execution is
authorized by the audit command.

## Next implementation

Geographically distributed anchors and ordered A→B candidates now use this loader
(B04); see [ROUTE_CANDIDATES.md](ROUTE_CANDIDATES.md). The next implementation is
weighted marginal-coverage selection (B05), with pool expansion guided by the
uncovered-road report. Keep the northern graph gap visible
until the extraction is extended. Do not silently claim full Greater Beirut coverage
from candidate paths built on the current truncated snapshot.
