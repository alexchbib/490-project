# Automatic source–destination candidates

This implements B04 on the versioned real graph. It generates endpoints and expected
directed paths without querying a provider, reading traffic labels, training a model,
or updating the existing traffic viewer. Selecting the best pairs under a budget is
B05 and is not performed by this command.

## Run

```bash
python3 -m traffic_sensing.route_candidates
```

Defaults: 30 anchors, 250 m minimum spacing, 1,000 m landmark snap radius, and shortest
paths weighted by static `free_flow_time_sec`. These are transparent starting
settings, not validated optimal parameters. Compare other settings explicitly:

```bash
python3 -m traffic_sensing.route_candidates --anchors 50 --weight length_m --output outputs/route_candidates_50_distance
```

`--graph` and `--region` select the inputs. `--expected-version` enforces a previously
recorded graph version. `--min-spacing-m` and `--landmark-radius-m` control sampling.
`--no-plot` skips the figure. Anchor count is limited to 2–100 to keep the prototype
candidate pool manageable. All generated files live under ignored `outputs/`.

## Endpoint generation

1. Consider incident nodes inside the target polygon. Prefer junctions with three
   or more distinct neighbors; if too few exist, fall back to other incident nodes.
   Isolated nodes are not usable endpoints and are excluded from the endpoint pool.
2. Seed near the region's named landmarks when an eligible node is within the
   configured radius. Nearby duplicate seeds share an anchor; unavailable landmarks
   are reported instead of moved arbitrarily far away. Very small requested pools
   prioritize landmark order from the region file before farthest-first expansion.
3. Add the node farthest from the currently selected endpoints until the requested
   count, spacing limit or eligible pool is reached. Haversine distance controls
   geographic spread; it is not a traffic-aware or coverage-optimal anchor algorithm.
4. Generate every ordered pair. A→B and B→A are distinct, and unreachable paths
   remain in a separate report. Routing uses the whole source graph, permitting
   connectors outside the monitoring polygon without counting them as target roads.

For parallel roads, the routing projection chooses the lowest static weight, then
the lowest edge ID to break ties. Expected paths retain the exact chosen source
edge IDs. The frozen monitoring multigraph is never pruned. Missing static weights
are errors, not implicit unit weights. Use `--weight length_m` if a graph lacks
static travel times. A single-source shortest-path calculation is shared across
destinations; generating candidates does not mean making one paid request per pair.

## Generated artifacts

| File | Content |
| --- | --- |
| `summary.json` | Versions, parameters, endpoint/landmark status, reachability and target coverage by road class |
| `candidates.json` | Versioned A/B pairs, exact expected edge sequences, target edge sets, static distances/times and unset acquisition costs |
| `routes.csv` | Readable directed path records; edge IDs remain ordered |
| `anchors.geojson` | Endpoint node IDs, coordinates and selection reasons |
| `edge_coverage.geojson` | All source roads with expected candidate-route counts and target membership |
| `unreachable_pairs.csv` | Ordered pairs with no directed path |
| `uncovered_edges.csv` | Every target edge absent from all candidate paths, including unchosen parallel roads/loops |
| `candidate_overview.png` | Geographic endpoint/coverage map and ordered-pair distance matrix |

A candidate's identity is `(query_version, query_id)`, alongside `graph_version`.
The query version hashes the graph, region, settings, selected anchors, expected
routes and unreachable pairs. The graph guard rejects a source changed since an
earlier manifest. No current or future traffic is consulted to construct the pool.

## Results on the current export

The default run produces 30 anchors and **870 reachable ordered pairs**. Their union
contains **2,717 of 20,237 exported target edges**: 13.4% by edge count and **17.4%
by directed full-edge length**. The remaining target roads remain in the denominator
and appear in `uncovered_edges.csv`.

This is an important feasibility result, not a monitoring achievement. Fastest
paths share arterial corridors and miss many local roads. A subset optimizer cannot
cover roads missing from the entire pool. Before claiming citywide monitoring,
expand/test the pool with local endpoints, alternate paths or additional acquisition
actions. More anchors can be tested offline, but must not be assumed to solve coverage
without inspecting the resulting report. B05 must distinguish coverage of the
fixed whole target from coverage of the smaller candidate-coverable subset.

The Nahr el Kalb graph gap remains explicit: no eligible junction lies within its
snap radius. This generator does not rebuild the northern graph or invent roads.
The normalized source itself may omit roads removed upstream. Lengths include full
boundary-crossing edges and opposing flows separately; no exact in-polygon length
or physical undirected road total is claimed.

## What these candidates do not mean

Static path times are not current traffic measurements. Expected paths are not
provider-confirmed routes. `acquisition_cost` is intentionally null: a backend must
establish actual charges, tile bundling and observed coverage. One route is not
silently equated to one tile or one dollar unit. Future traffic matching must update
only actual returned roads, even when the provider takes a different route.

B05's offline comparison is now implemented in
[ROUTE_OPTIMIZATION.md](ROUTE_OPTIMIZATION.md). Run
`python3 -m traffic_sensing.optimize_routes` after regenerating candidates with the
current metadata header. It compares weighted selection against random pairs with
explicit acquisition-cost assumptions. Pool expansion and a feasible monitoring
target remain necessary alongside that optimization.

Local endpoint expansion is now available in [ROUTE_EXPANSION.md](ROUTE_EXPANSION.md).
It preserves this baseline and records genuine extra shortest paths plus unresolved
focus roads, instead of forcing every uncovered street into an artificial route.
