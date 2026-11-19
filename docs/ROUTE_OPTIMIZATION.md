# Budgeted A→B selection

For the tile backend, use the new shared-cost selector:

```bash
python3 -m traffic_sensing.optimize_patches --budgets 0 100 250 500 \
  --output outputs/my_shared_patch_selection
```

It maps every candidate corridor to fixed disjoint patches **before** selection,
then ranks additional expected road-length coverage per additional patch cost.
Already scheduled patches cost nothing extra. All intersecting target roads can
contribute potential value, including roads outside the route, but only the fractions
inside the patch contribute. Opposing edges stay separate; shared boundary support
is counted once. Source metric lengths are apportioned by lon/lat geometry fractions,
an explicit local planning approximation. Returned observations remain separate.

The output is compatible with the existing bounded collector:

```bash
python3 -m traffic_sensing.route_acquisition \
  --selection outputs/my_shared_patch_selection/selected_routes.json \
  --allowance 250 --max-tiles 250 --max-total-charge-usd 2 \
  --output outputs/route_batches/my_shared_patch_preview
```

Both commands above are offline previews. The second supplies a requested USD cap,
not a predicted bill, and does not execute collection. `--allowance` selects the
saved **250 fetched-tile-unit** result, rather than 250 routes. Zoom/radius must match
selection exactly; the adapter audits the resulting patch IDs and fetched count.
`selected_routes.json` retains A/B intent and zero-additional-cost routes supplied
by already selected patches. No extra provider request is made for those routes.

`patch_catalog.json` exports the candidate patches and partial expected support.
Optional `--patch-costs costs.json` accepts calibrated additive costs per patch:

```json
{"unit":"estimated_micro_usd","provenance":"Describe measurement and included overhead here",
 "patch_costs":{"PATCH_ID_FROM_CATALOG":1234}}
```

Provide exactly one positive integer cost for **every** catalog patch; the example
is a format illustration, not a complete cost file. Shared patches are charged once.
The unit label/provenance do not establish invoice accuracy. The acquisition tile
limit and USD reservation remain independent safeguards. This is a greedy bundle
heuristic with a best-single-bundle guard; no global optimality is claimed.

An offline run on the saved expanded Beirut pool produced 4 patches / 100 tiles and
10 patches / 250 tiles. Potential full-target length fractions were approximately
35.0% and 73.3%. These count all potentially visible road fractions inside the
patches, not just route paths, so they are not comparable to old route-path-only
coverage percentages. They are not measured observed coverage, direction, traffic
accuracy or dollar savings. See local `outputs/shared_patch_optimization_v1/`.

The remainder describes the retained additive-cost route baseline. The new selector
does not wire a persistent learned live dispatcher or alter the synthetic course
fixture into measured tile/billing evidence.

This implements the offline B05 experiment on the real graph and B04 candidate
pool. It selects ordered source/destination pairs to cover additional directed road
length under an allowance, then compares them against seeded random selections.
It does not execute queries, estimate traffic, run the refresh model or measure a
provider invoice. Real-source acquisition and timing experiments remain pending.

## Run

Generate or refresh the versioned candidate file first, then run selection:

```bash
python3 -m traffic_sensing.route_candidates
python3 -m traffic_sensing.optimize_routes
```

The optimizer validates graph, region and candidate-content versions, directed path
continuity and target membership. Candidate exports made before the region/schema
header was added must be regenerated; their query fingerprint remains unchanged
when the underlying paths/settings are unchanged.

Default allowances: 1, 5, 10, 20, 40 and 80 **hypothetical route requests per virtual
round**. Each A→B has an assumed cost of one request. This is an explicit experiment
assumption, not a dollar estimate, daily budget, or assertion about the current
tile scraper. One route does not become one tile charge.

```bash
python3 -m traffic_sensing.optimize_routes --budgets 0 5 15 30 --map-budget 15 --random-trials 100
```

`--graph`, `--region`, `--candidates`, `--output`, `--seed` and `--no-plot` are also
available. The default map illustrates the middle tested allowance.

## Selection and comparison

Each target edge's weight is its source `length_m`. At each choice, score an
affordable query by the sum of weights of its not-yet-covered target edges divided
by cost. Update marginal value after each selection. Distinct directed edges stay
distinct; repeated coverage of the same edge adds no benefit. Stop when nothing
adds positive benefit or nothing affordable remains.

For nonuniform costs, a cheap early choice can block a more valuable expensive
query. Compare the greedy result with the best affordable single query and retain
the one with greater coverage. This is still a deterministic heuristic, not a proof
of global optimality. Geographic catchments are reported for diagnosis, not enforced
as hard balance constraints. Costs are additive; bundle-aware tile acquisition is
not implemented by this selector.

The random baseline samples 100 seeded orders of the same candidate pool and takes
affordable queries under the same allowance. The same orders are used across
allowances. Report actual spending as well as allowance: either method can leave
capacity unused, and the heuristic stops rather than buy zero additional coverage.
The random min/max band describes the sampled subsets, not a confidence interval
for future traffic or ML performance.

## Two denominators are always shown

1. **Whole exported target:** all 20,237 directed edges intersecting the draft
   monitoring polygon, including those absent from every candidate path.
2. **Candidate-coverable subset:** the union of roads appearing in at least one
   candidate path. Its total is currently just 17.4% of target directed road length.

The target never shrinks to the selected routes. Reaching 100% of the smaller
subset does not mean complete Beirut coverage. The graph export itself omits some
real roads, including the northern gap, so even the first denominator cannot
establish every-road coverage. Source edge lengths include full boundary-crossing
portions and opposing flows separately.

## Current results

The initial 870-candidate pool yields the following static geometry comparison:

| Assumed request allowance | Selected whole-target length | Random mean whole-target length | Selected fraction of candidate-coverable length |
| ---: | ---: | ---: | ---: |
| 5 | 4.2% | 1.9% | 24.3% |
| 10 | 6.8% | 3.5% | 39.3% |
| 20 | 10.3% | 5.9% | 59.1% |
| 40 | 13.5% | 8.8% | 77.5% |
| 80 | 16.6% | 11.8% | 95.6% |

These results demonstrate a benefit of overlap-aware static selection for this
fixed pool and assumed cost model. They do not establish live traffic accuracy,
freshness, actual dollar savings or a useful ML policy. The pool's 17.4% ceiling
remains a major limitation: more spending or better subset selection alone cannot
reach roads absent from every candidate. Improve the pool with local endpoints,
alternate paths or other acquisition actions before claiming citywide monitoring.

## Artifacts

All output is local and ignored under `outputs/route_optimization/`:

- `summary.json`: versions, explicit cost model, benchmark results, per-allowance
  selected IDs, pool ceiling, and geographic diagnostics for the map allowance.
- `coverage_by_budget.csv` / `.png`: whole-target and pool-relative results, actual
  units used and seeded random mean/range.
- `selected_routes.json`: ordered A/B choices, exact expected edge sequences,
  cost units and marginal added road length at every allowance; `executed: false`.
- `selection_coverage.geojson`: selected, other candidate, unreachable-by-pool, and
  outside-target planning roads. These are not observed congestion categories.
- `selected_routes.png`: map of chosen expected roads/endpoints and each query's
  additional directed target length.

Geographic balance uses the nearest named landmark to each edge midpoint. These
are heuristic catchments, not official neighborhoods. The report also flags named
locations without a graph node within 1,000 m; Nahr el Kalb remains flagged. A
fraction for roads assigned to that catchment does not establish coverage of roads
missing from the northern graph export.

## Optional explicit additive costs

Supply a CSV with exactly one positive integer cost for every candidate:

```text
query_id,cost_units
od:764:3239,3
...
```

```bash
python3 -m traffic_sensing.optimize_routes --costs path/to/costs.csv --cost-unit estimated_events --budgets 10 30 60
```

The rows above illustrate the format, not a complete runnable cost file. Missing,
duplicate, unknown or nonpositive cost entries are rejected. The unit label is
required; providing it does not validate the estimates against a backend. Integer
units can represent a documented discrete resource; unverified costs must not be
presented as reconciled monetary spending. Real tile bundling may have non-additive
marginal costs and needs a separate acquisition model.

## Next work

Inspect selected pairs and the uncovered-road report, expand the candidate pool
where needed, and establish the source/observation/cost contract before live
collection (B02/B06/B07). The later replay/ML experiment must additionally account
for time, unknown observations, source availability and reference data gaps; static
coverage gains alone do not establish monitoring quality.
