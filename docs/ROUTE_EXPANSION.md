# Coverage-driven expansion of A→B candidates

The 30-anchor baseline generates 870 long-range pairs, but their expected paths
cover just 17.4% of exported target road length. This extension adds local endpoint
queries around uncovered roads and tests whether they help the same selector.
It retains every original candidate and keeps the evaluation target unchanged.

## Run offline

After generating the initial pool, expand it and compare both pools:

```bash
python3 -m traffic_sensing.route_candidates
python3 -m traffic_sensing.expand_routes --benchmark
```

The original `outputs/route_candidates/` files are read, not overwritten. Outputs
go to `outputs/expanded_route_candidates/`. Using the same baseline/output directory
is rejected. Source GraphML and traffic captures are never modified. No API calls,
paid requests, traffic observations or model predictions are made by this process.

Defaults bound the work to 1,000 additional candidates and 5,000 examined uncovered
roads. An 80% target-length coverage fraction is a stopping goal, not a promise.
The result explicitly reports whether the goal was reached and why generation stopped.

Other settings can be tested into a separate directory, for example:

```bash
python3 -m traffic_sensing.expand_routes --max-added 2000 --max-focus 10000 --target-coverage 0.8 --benchmark --output outputs/expanded_routes_2000
```

That example requests a larger experiment; it does not imply 2,000 additions will
achieve 80%. `--min-new-length-m` can discard tiny marginal additions. `--budgets`,
`--random-trials` and `--seed` control the optional unit-query comparison.
`--baseline`, `--graph`, `--region` and `--no-plot` are also available.

## How a new pair is proposed

1. Rank currently uncovered target edges by their directed length, longest first.
2. For focus edge u→v, consider the local u→v pair and inbound/outbound connections
   to the nearest and farthest endpoints in the parent pool.
3. Calculate genuine shortest paths under the same static weight as the parent.
   No edge is forced into a route and no waypoint is invented.
4. Keep only previously unseen ordered pairs whose expected path actually includes
   the focus road and adds positive target length. Choose the largest marginal
   addition among that small proposal set, with deterministic tie-breaking.
5. Add only the needed endpoint nodes, update covered roads, then move to the next
   still-uncovered focus edge. Stop at the goal, a work cap, or exhausted focus roads.

Original routes remain byte-equivalent data records in the expanded pool. Extra
endpoints need not satisfy the original 250 m seed spacing; nearby local junctions
are necessary to probe local streets. Boundary-crossing target roads can introduce
endpoints outside the polygon, but only fixed in-target road coverage is scored.
The additional endpoints are NOT expanded into every possible pair combination.

The projection's unchosen parallel edges and positive-cost self-loops remain explicit
coverage gaps. If a strictly cheaper u→v path bypasses the focus edge, it cannot be
part of a shortest path under that frozen cost model; it is logged rather than
claimed as covered. This is a property of the assumed model, not evidence that a
provider can never report that street. Other failed proposals are logged without
claiming that exhaustive endpoint/path search has proved impossibility.

## Measured first run

On the current graph, the bounded default added 1,000 queries:

| Property | Original pool | Expanded pool |
| --- | ---: | ---: |
| Queries | 870 | 1,870 |
| Expected target road-length coverage | 17.4% | 41.7% |
| Residential target length covered | 2.3% | 22.3% |
| Tertiary target length covered | 19.5% | 54.6% |

The run examined 1,141 focus roads; 141 had lower-cost bypasses under the frozen
weight. It stopped at the 1,000-query addition cap, **without reaching 80%**.
Candidate generation searched local shortest paths; these searches are computation,
not acquisition requests. New routes have no measured provider price.

## Same-allowance selection comparison

The optional benchmark reruns the existing weighted selector on both pools at
the same fixed exported target, hypothetical unit request costs, seed and allowances.
The parent queries remain available in the expanded pool. Random baselines are
sampled within each pool; their query distributions therefore differ. A larger
feasible pool does not guarantee a greedy heuristic improves at every allowance.

| Hypothetical requests allowed | Original selected target length | Expanded selected target length |
| ---: | ---: | ---: |
| 5 | 4.2% | 4.3% |
| 10 | 6.8% | 6.9% |
| 20 | 10.3% | 10.5% |
| 40 | 13.5% | 14.1% |
| 80 | 16.6% | 18.6% |

The increased pool ceiling is useful, but selected coverage at small query
allowances improves much less. These are separate results; neither establishes
freshness, learned timing, actual monetary savings or complete Beirut coverage.

## Outputs

- Standard versioned candidate files (`candidates.json`, `summary.json`, route/
  endpoint/coverage exports) remain compatible with `optimize_routes`.
- `growth.csv` records cumulative expected coverage after each added candidate.
- `focus_outcomes.csv` records added or rejected focus probes and reasons.
- `expansion_overview.png` shows original/new/uncovered roads and pool growth.
- With `--benchmark`, `comparison/baseline/` and `comparison/expanded/` contain
  independent optimizer reports and selected routes. `comparison.csv`,
  `comparison.json` and `coverage_comparison.png` compare the two at equal allowances.

Graph, region, parent and expanded query versions are retained. All source roads
outside the candidate pool remain in the full-target denominator. The Nahr el Kalb
gap and roads omitted upstream are still unresolved; this process only proposes
queries on the existing graph. Larger pools, alternate acquisition actions or a
different validated routing model may still be necessary for broad monitoring.
