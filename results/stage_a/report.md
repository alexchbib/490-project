# Greater Beirut spatial coverage benchmark

This offline experiment measures **expected graph coverage** from static routes. Actual traffic coverage would require matching provider-returned, traffic-annotated geometry to the graph. The experiment simulated one call per directed edge or A-to-B corridor and made zero provider requests. The budget represents a virtual query allowance. Provider routing, traffic availability, and billing are unmeasured.

## Method

Run with `python -m traffic_sensing.spatial_coverage_benchmark`.

Graph snapshot `beirut_graph.graphml`, SHA-256 `d1cc397e0fd2d66355636eef9ff1abcc9506de92425c70382da7b04f3af53cdf`. The target is the entire exported graph (27,695 directed edges, 3485.11 km total, 511.95 arterial km). The snapshot supplies each edge's `length_m`. Opposing and parallel directed edge IDs remain distinct. Each covered ID contributes its length once.

The greedy weight is edge length times 4 for motorway or trunk, 3 for primary, 2 for secondary, and 1 otherwise. Links inherit the corresponding road class. The arterial percentage uses the unweighted length of all motorway, trunk, primary, secondary and corresponding link edges as its denominator.

Budgets were 1, 5, 10, 20, 30, 40, 80 calls. Seeds were 11, 22, 33, 44, 55. The single-edge baseline uniformly samples routable directed edges without replacement. Each seed generates 400 distinct ordered A-to-B pairs per corridor pool. The uniform generator samples from the 11,476 nodes in the largest strongly connected routing component. The arterial generator samples from the 2,213 nodes touching a routable arterial edge with both ends in that component.

Both generators use the same shortest-free-flow-time routing, fastest parallel edge per node pair (ties resolve to the lowest edge ID), 3.5–16 km path-length limits, and two graph-node endpoints. The original experiments use zero intermediate waypoints. The whole graph stays in the coverage denominator. Per seed, random selection uses the same shuffled candidate indices across generated pools. Greedy selection repeatedly takes the largest uncovered weighted length and stops at zero marginal gain. The same selection order supplies each strategy's budget prefixes. Calls used can fall below the allowance when the pool or positive gains are exhausted. Greedy is a heuristic.

Unique km per call divides by calls used. Redundant km is total traversed km minus unique km. Selected mean route length divides total traversed km by calls used. Redundant percentage divides redundant km by total traversed km. Ratios with zero denominator are reported as zero. Plot lines show seed means and bands show the minimum and maximum seed results.

Each generated multi-waypoint candidate keeps the corresponding direct candidate's ordered A-to-B endpoints. The generator tries up to two seeded off-path guide nodes within 750 m of directed graph travel from the direct route's midpoint edge tail and uses at most one off-path guide. It joins shortest-free-flow-time paths through a guide only when the resulting path has no repeated nodes and meets the shared length limits. Otherwise the direct path supplies the candidate. Each candidate has 6 intermediate checkpoints in strictly increasing path order, including the guide when accepted. The other stops lie along the routed path and do not independently induce a detour. The CSV records how many candidates changed routes.

For the isolated rerouting comparison, greedy runs once on direct routes. Each budget uses the same selected A-to-B pairs in the same order on both variants. Random selection also keeps pairs fixed through its shared permutation. The combined comparison runs greedy independently on both pools, so changing the generator can change which pairs greedy selects. Both comparisons allow route length to vary.

Production candidates come from `beirut_corridors.json` (3 with 3 intermediate waypoints, 5 with 5 intermediate waypoints, 33 with 6 intermediate waypoints, 20 with 7 intermediate waypoints, 433 legs). The graph hash matches the saved configuration. Each stored leg was checked for directed continuity and for matching the next checkpoint in the configured sequence. Shared checkpoint edges are stitched once. Outer checkpoints sit at edge midpoints, so each query counts half of its first and last directed edges. The two halves are tracked independently to deduplicate overlap while preserving the actual graph lengths. The production pool is evaluated in file order and under random and greedy selection through its 61-call capacity. It is a fixed, curated reference with different endpoint placement, checkpoint counts, length constraints and pool size. The generated pairs provide the controlled waypoint comparison.

## Mean results

### 5 hypothetical calls

| Strategy | Calls used | Unique km | Arterial % | Unique km/call | Mean selected route km | Traversed km | Repeated km | Repeated % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive single edge | 5.00 | 0.70 | 0.01 | 0.14 | 0.14 | 0.70 | 0.00 | 0.00 |
| Random · uniform endpoints | 5.00 | 47.78 | 7.81 | 9.56 | 10.84 | 54.21 | 6.42 | 12.07 |
| Greedy · uniform endpoints | 5.00 | 76.22 | 13.79 | 15.24 | 15.28 | 76.39 | 0.17 | 0.22 |
| Random · arterial endpoints | 5.00 | 32.39 | 6.04 | 6.48 | 6.99 | 34.97 | 2.58 | 7.43 |
| Greedy · arterial endpoints | 5.00 | 75.86 | 14.65 | 15.17 | 15.23 | 76.13 | 0.27 | 0.35 |
| Random · uniform + waypoints | 5.00 | 49.62 | 7.89 | 9.92 | 11.09 | 55.43 | 5.81 | 10.65 |
| Greedy · uniform + waypoints | 5.00 | 76.08 | 13.79 | 15.22 | 15.25 | 76.24 | 0.16 | 0.21 |
| Random · arterial + waypoints | 5.00 | 34.65 | 6.23 | 6.93 | 7.42 | 37.09 | 2.44 | 6.77 |
| Greedy · arterial + waypoints | 5.00 | 76.44 | 14.74 | 15.29 | 15.31 | 76.56 | 0.11 | 0.15 |
| Production · config order | 5.00 | 53.17 | 9.69 | 10.63 | 10.68 | 53.38 | 0.21 | 0.39 |
| Random · production | 5.00 | 40.23 | 6.88 | 8.05 | 8.29 | 41.44 | 1.21 | 2.91 |
| Greedy · production | 5.00 | 65.69 | 12.25 | 13.14 | 13.18 | 65.90 | 0.21 | 0.32 |
| Waypoints on direct greedy pairs · uniform | 5.00 | 76.33 | 13.74 | 15.27 | 15.30 | 76.50 | 0.17 | 0.22 |
| Waypoints on direct greedy pairs · arterial | 5.00 | 76.19 | 14.64 | 15.24 | 15.30 | 76.48 | 0.29 | 0.37 |

### 10 hypothetical calls

| Strategy | Calls used | Unique km | Arterial % | Unique km/call | Mean selected route km | Traversed km | Repeated km | Repeated % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive single edge | 10.00 | 1.15 | 0.04 | 0.12 | 0.12 | 1.15 | 0.00 | 0.00 |
| Random · uniform endpoints | 10.00 | 85.56 | 14.01 | 8.56 | 10.13 | 101.35 | 15.79 | 15.70 |
| Greedy · uniform endpoints | 10.00 | 140.44 | 24.65 | 14.04 | 14.68 | 146.82 | 6.39 | 4.34 |
| Random · arterial endpoints | 10.00 | 64.13 | 12.01 | 6.41 | 7.45 | 74.54 | 10.40 | 14.01 |
| Greedy · arterial endpoints | 10.00 | 138.24 | 26.58 | 13.82 | 14.30 | 143.03 | 4.79 | 3.33 |
| Random · uniform + waypoints | 10.00 | 89.07 | 14.17 | 8.91 | 10.37 | 103.73 | 14.66 | 14.20 |
| Greedy · uniform + waypoints | 10.00 | 140.76 | 24.79 | 14.08 | 14.72 | 147.21 | 6.46 | 4.36 |
| Random · arterial + waypoints | 10.00 | 68.32 | 12.29 | 6.83 | 7.82 | 78.16 | 9.85 | 12.54 |
| Greedy · arterial + waypoints | 10.00 | 141.74 | 27.08 | 14.17 | 14.61 | 146.12 | 4.38 | 2.99 |
| Production · config order | 10.00 | 90.18 | 16.49 | 9.02 | 9.10 | 91.00 | 0.82 | 0.90 |
| Random · production | 10.00 | 77.42 | 12.70 | 7.74 | 8.15 | 81.45 | 4.04 | 4.99 |
| Greedy · production | 10.00 | 111.89 | 21.18 | 11.19 | 11.21 | 112.09 | 0.21 | 0.19 |
| Waypoints on direct greedy pairs · uniform | 10.00 | 140.54 | 24.48 | 14.05 | 14.75 | 147.45 | 6.91 | 4.68 |
| Waypoints on direct greedy pairs · arterial | 10.00 | 139.05 | 26.58 | 13.91 | 14.45 | 144.48 | 5.43 | 3.75 |

### 20 hypothetical calls

| Strategy | Calls used | Unique km | Arterial % | Unique km/call | Mean selected route km | Traversed km | Repeated km | Repeated % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive single edge | 20.00 | 2.51 | 0.09 | 0.13 | 0.13 | 2.51 | 0.00 | 0.00 |
| Random · uniform endpoints | 20.00 | 136.19 | 21.29 | 6.81 | 9.35 | 187.02 | 50.83 | 27.26 |
| Greedy · uniform endpoints | 20.00 | 240.01 | 40.54 | 12.00 | 13.60 | 272.03 | 32.02 | 11.73 |
| Random · arterial endpoints | 20.00 | 112.90 | 20.69 | 5.65 | 7.44 | 148.84 | 35.94 | 23.96 |
| Greedy · arterial endpoints | 20.00 | 222.96 | 42.50 | 11.15 | 13.03 | 260.65 | 37.70 | 14.42 |
| Random · uniform + waypoints | 20.00 | 143.66 | 21.54 | 7.18 | 9.61 | 192.16 | 48.50 | 25.30 |
| Greedy · uniform + waypoints | 20.00 | 243.13 | 40.71 | 12.16 | 13.72 | 274.37 | 31.24 | 11.39 |
| Random · arterial + waypoints | 20.00 | 121.87 | 21.54 | 6.09 | 7.71 | 154.25 | 32.39 | 20.80 |
| Greedy · arterial + waypoints | 20.00 | 230.00 | 43.15 | 11.50 | 13.40 | 268.05 | 38.05 | 14.11 |
| Production · config order | 20.00 | 158.73 | 27.30 | 7.94 | 8.52 | 170.31 | 11.57 | 6.80 |
| Random · production | 20.00 | 156.50 | 25.29 | 7.82 | 8.35 | 166.94 | 10.44 | 6.17 |
| Greedy · production | 20.00 | 191.61 | 35.97 | 9.58 | 10.03 | 200.51 | 8.90 | 4.44 |
| Waypoints on direct greedy pairs · uniform | 20.00 | 239.64 | 40.05 | 11.98 | 13.64 | 272.83 | 33.19 | 12.14 |
| Waypoints on direct greedy pairs · arterial | 20.00 | 224.90 | 42.05 | 11.24 | 13.25 | 264.97 | 40.07 | 15.05 |

### 30 hypothetical calls

| Strategy | Calls used | Unique km | Arterial % | Unique km/call | Mean selected route km | Traversed km | Repeated km | Repeated % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive single edge | 30.00 | 3.57 | 0.10 | 0.12 | 0.12 | 3.57 | 0.00 | 0.00 |
| Random · uniform endpoints | 30.00 | 185.56 | 27.76 | 6.19 | 9.41 | 282.45 | 96.89 | 34.21 |
| Greedy · uniform endpoints | 30.00 | 306.66 | 49.60 | 10.22 | 12.54 | 376.09 | 69.43 | 18.47 |
| Random · arterial endpoints | 30.00 | 155.67 | 28.57 | 5.19 | 7.58 | 227.38 | 71.71 | 31.27 |
| Greedy · arterial endpoints | 30.00 | 277.10 | 52.51 | 9.24 | 11.95 | 358.60 | 81.50 | 22.67 |
| Random · uniform + waypoints | 30.00 | 194.63 | 28.04 | 6.49 | 9.68 | 290.47 | 95.83 | 32.94 |
| Greedy · uniform + waypoints | 30.00 | 314.29 | 50.25 | 10.48 | 12.86 | 385.87 | 71.58 | 18.54 |
| Random · arterial + waypoints | 30.00 | 168.63 | 29.78 | 5.62 | 7.83 | 234.96 | 66.33 | 27.96 |
| Greedy · arterial + waypoints | 30.00 | 287.75 | 53.19 | 9.59 | 12.36 | 370.73 | 82.98 | 22.30 |
| Production · config order | 30.00 | 227.91 | 36.24 | 7.60 | 8.80 | 264.10 | 36.19 | 13.70 |
| Random · production | 30.00 | 228.56 | 36.70 | 7.62 | 8.50 | 254.93 | 26.37 | 10.31 |
| Greedy · production | 30.00 | 264.47 | 48.93 | 8.82 | 9.66 | 289.94 | 25.47 | 8.79 |
| Waypoints on direct greedy pairs · uniform | 30.00 | 308.69 | 48.95 | 10.29 | 12.68 | 380.44 | 71.75 | 18.89 |
| Waypoints on direct greedy pairs · arterial | 30.00 | 280.45 | 51.78 | 9.35 | 12.19 | 365.64 | 85.19 | 23.23 |

### 80 hypothetical calls

| Strategy | Calls used | Unique km | Arterial % | Unique km/call | Mean selected route km | Traversed km | Repeated km | Repeated % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive single edge | 80.00 | 9.72 | 0.28 | 0.12 | 0.12 | 9.72 | 0.00 | 0.00 |
| Random · uniform endpoints | 80.00 | 363.96 | 49.28 | 4.55 | 9.23 | 738.53 | 374.56 | 50.71 |
| Greedy · uniform endpoints | 80.00 | 499.64 | 68.35 | 6.25 | 10.66 | 852.50 | 352.86 | 41.39 |
| Random · arterial endpoints | 80.00 | 286.95 | 52.08 | 3.59 | 8.10 | 648.01 | 361.06 | 55.48 |
| Greedy · arterial endpoints | 80.00 | 406.27 | 73.05 | 5.08 | 9.74 | 779.29 | 373.01 | 47.86 |
| Random · uniform + waypoints | 80.00 | 387.59 | 50.45 | 4.84 | 9.49 | 758.93 | 371.34 | 48.94 |
| Greedy · uniform + waypoints | 80.00 | 528.25 | 70.73 | 6.60 | 11.05 | 884.18 | 355.94 | 40.25 |
| Random · arterial + waypoints | 80.00 | 314.05 | 53.82 | 3.93 | 8.35 | 668.18 | 354.12 | 52.74 |
| Greedy · arterial + waypoints | 80.00 | 437.04 | 74.74 | 5.46 | 10.14 | 811.17 | 374.13 | 46.09 |
| Waypoints on direct greedy pairs · uniform | 80.00 | 511.72 | 67.86 | 6.40 | 10.86 | 868.88 | 357.17 | 41.11 |
| Waypoints on direct greedy pairs · arterial | 80.00 | 420.97 | 72.70 | 5.26 | 9.98 | 798.23 | 377.25 | 47.25 |

## Paired effects at common budgets

Each row averages the changes from the same seeds. Δ unique km equals Δ traversed km minus Δ repeated km before rounding. Ranges show the smallest and largest paired seed effects. Positive seeds count gains in unique km and use a 1 mm tolerance for ties.

### Greedy selection within the same pool

| Comparison | Calls | Δ traversed km | Δ repeated km | Δ unique km | Δ arterial pp | Unique km range | Arterial pp range | Positive seeds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform endpoints | 5 | +22.18 | -6.25 | +28.43 | +5.98 | +22.04 to +36.68 | +4.67 to +7.12 | 5/5 |
| Uniform endpoints | 10 | +45.47 | -9.40 | +54.87 | +10.64 | +38.99 to +64.08 | +7.88 to +12.60 | 5/5 |
| Uniform endpoints | 20 | +85.01 | -18.81 | +103.82 | +19.24 | +87.14 to +120.23 | +14.58 to +21.08 | 5/5 |
| Uniform endpoints | 30 | +93.64 | -27.46 | +121.10 | +21.84 | +101.12 to +137.02 | +18.01 to +23.19 | 5/5 |
| Arterial endpoints | 5 | +41.16 | -2.31 | +43.47 | +8.61 | +36.87 to +49.71 | +7.48 to +9.72 | 5/5 |
| Arterial endpoints | 10 | +68.49 | -5.62 | +74.11 | +14.58 | +69.46 to +84.40 | +13.52 to +17.01 | 5/5 |
| Arterial endpoints | 20 | +111.82 | +1.76 | +110.05 | +21.81 | +99.05 to +118.45 | +18.91 to +24.29 | 5/5 |
| Arterial endpoints | 30 | +131.21 | +9.79 | +121.43 | +23.94 | +104.44 to +132.08 | +20.33 to +25.81 | 5/5 |
| Uniform + waypoints | 5 | +20.80 | -5.65 | +26.46 | +5.90 | +20.33 to +34.44 | +4.34 to +7.02 | 5/5 |
| Uniform + waypoints | 10 | +43.48 | -8.20 | +51.68 | +10.63 | +41.33 to +59.38 | +8.11 to +11.82 | 5/5 |
| Uniform + waypoints | 20 | +82.22 | -17.26 | +99.48 | +19.17 | +81.19 to +113.73 | +14.01 to +21.04 | 5/5 |
| Uniform + waypoints | 30 | +95.40 | -24.26 | +119.66 | +22.20 | +102.65 to +131.52 | +17.59 to +25.36 | 5/5 |
| Arterial + waypoints | 5 | +39.47 | -2.32 | +41.79 | +8.52 | +35.60 to +48.83 | +7.48 to +9.82 | 5/5 |
| Arterial + waypoints | 10 | +67.96 | -5.47 | +73.42 | +14.79 | +70.29 to +80.49 | +13.44 to +16.82 | 5/5 |
| Arterial + waypoints | 20 | +113.80 | +5.66 | +108.14 | +21.61 | +93.32 to +115.42 | +17.68 to +23.01 | 5/5 |
| Arterial + waypoints | 30 | +135.77 | +16.66 | +119.11 | +23.41 | +105.36 to +130.22 | +19.92 to +25.98 | 5/5 |
| Production pool | 5 | +24.46 | -1.00 | +25.46 | +5.37 | +23.08 to +28.66 | +4.80 to +5.76 | 5/5 |
| Production pool | 10 | +30.64 | -3.83 | +34.47 | +8.48 | +26.38 to +44.23 | +6.21 to +10.62 | 5/5 |
| Production pool | 20 | +33.56 | -1.55 | +35.11 | +10.68 | +27.44 to +39.46 | +8.47 to +12.22 | 5/5 |
| Production pool | 30 | +35.01 | -0.89 | +35.91 | +12.23 | +28.78 to +48.69 | +11.09 to +14.13 | 5/5 |

### Arterial endpoint bias with the same selector

| Comparison | Calls | Δ traversed km | Δ repeated km | Δ unique km | Δ arterial pp | Unique km range | Arterial pp range | Positive seeds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random, direct | 5 | -19.24 | -3.85 | -15.39 | -1.77 | -22.82 to -4.57 | -3.25 to -0.26 | 0/5 |
| Random, direct | 10 | -26.81 | -5.38 | -21.43 | -2.00 | -33.89 to -11.40 | -4.49 to +0.86 | 0/5 |
| Random, direct | 20 | -38.18 | -14.89 | -23.29 | -0.61 | -38.34 to -11.70 | -3.64 to +2.93 | 0/5 |
| Random, direct | 30 | -55.06 | -25.17 | -29.89 | +0.81 | -47.23 to -15.26 | -3.11 to +4.44 | 0/5 |
| Greedy, direct | 5 | -0.26 | +0.09 | -0.36 | +0.86 | -1.53 to +2.08 | +0.32 to +1.49 | 1/5 |
| Greedy, direct | 10 | -3.79 | -1.60 | -2.20 | +1.94 | -5.84 to +1.36 | +1.40 to +2.27 | 1/5 |
| Greedy, direct | 20 | -11.37 | +5.68 | -17.06 | +1.96 | -26.07 to -11.38 | +0.60 to +3.36 | 0/5 |
| Greedy, direct | 30 | -17.49 | +12.07 | -29.57 | +2.91 | -49.62 to -14.82 | +1.17 to +5.05 | 0/5 |
| Random, multi-waypoint | 5 | -18.34 | -3.38 | -14.97 | -1.66 | -24.18 to -0.24 | -3.55 to +0.67 | 0/5 |
| Random, multi-waypoint | 10 | -25.57 | -4.81 | -20.76 | -1.88 | -34.01 to -12.65 | -4.28 to +0.08 | 0/5 |
| Random, multi-waypoint | 20 | -37.91 | -16.12 | -21.79 | +0.00 | -36.07 to -7.42 | -4.72 to +3.66 | 0/5 |
| Random, multi-waypoint | 30 | -55.50 | -29.50 | -26.00 | +1.74 | -43.98 to -7.69 | -4.36 to +5.91 | 0/5 |
| Greedy, multi-waypoint | 5 | +0.32 | -0.05 | +0.37 | +0.96 | -1.10 to +1.86 | +0.41 to +1.55 | 3/5 |
| Greedy, multi-waypoint | 10 | -1.09 | -2.07 | +0.98 | +2.29 | -2.84 to +5.27 | +1.48 to +3.66 | 3/5 |
| Greedy, multi-waypoint | 20 | -6.32 | +6.81 | -13.13 | +2.44 | -20.30 to -4.96 | +0.80 to +4.10 | 0/5 |
| Greedy, multi-waypoint | 30 | -15.14 | +11.41 | -26.54 | +2.94 | -38.91 to -14.70 | +1.30 to +4.34 | 0/5 |

### Isolated rerouting on the same selected endpoint pairs

| Comparison | Calls | Δ traversed km | Δ repeated km | Δ unique km | Δ arterial pp | Unique km range | Arterial pp range | Positive seeds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random pairs, uniform endpoints | 5 | +1.23 | -0.61 | +1.84 | +0.08 | -0.26 to +3.82 | -0.15 to +0.35 | 4/5 |
| Random pairs, uniform endpoints | 10 | +2.38 | -1.13 | +3.51 | +0.16 | +1.57 to +7.18 | -0.18 to +0.71 | 5/5 |
| Random pairs, uniform endpoints | 20 | +5.14 | -2.33 | +7.46 | +0.24 | +3.16 to +10.43 | -0.17 to +1.05 | 5/5 |
| Random pairs, uniform endpoints | 30 | +8.02 | -1.05 | +9.07 | +0.29 | +3.57 to +13.46 | -0.43 to +1.08 | 5/5 |
| Direct greedy pairs, uniform endpoints | 5 | +0.11 | +0.00 | +0.11 | -0.05 | -0.05 to +0.32 | -0.13 to +0.02 | 4/5 |
| Direct greedy pairs, uniform endpoints | 10 | +0.63 | +0.53 | +0.10 | -0.17 | -1.44 to +1.23 | -0.54 to +0.02 | 3/5 |
| Direct greedy pairs, uniform endpoints | 20 | +0.80 | +1.17 | -0.37 | -0.49 | -2.74 to +2.27 | -0.98 to +0.25 | 2/5 |
| Direct greedy pairs, uniform endpoints | 30 | +4.35 | +2.32 | +2.03 | -0.65 | -0.63 to +4.87 | -0.98 to -0.34 | 4/5 |
| Random pairs, arterial endpoints | 5 | +2.12 | -0.14 | +2.26 | +0.19 | +0.61 to +6.01 | -0.14 to +1.04 | 5/5 |
| Random pairs, arterial endpoints | 10 | +3.63 | -0.56 | +4.18 | +0.28 | +1.21 to +10.39 | -0.26 to +1.54 | 5/5 |
| Random pairs, arterial endpoints | 20 | +5.41 | -3.55 | +8.96 | +0.85 | +6.17 to +12.27 | -0.03 to +1.89 | 5/5 |
| Random pairs, arterial endpoints | 30 | +7.58 | -5.38 | +12.96 | +1.21 | +9.84 to +16.69 | -0.18 to +2.69 | 5/5 |
| Direct greedy pairs, arterial endpoints | 5 | +0.35 | +0.02 | +0.33 | -0.02 | +0.00 to +0.93 | -0.07 to +0.10 | 4/5 |
| Direct greedy pairs, arterial endpoints | 10 | +1.46 | +0.64 | +0.81 | -0.01 | -1.22 to +1.78 | -0.28 to +0.42 | 4/5 |
| Direct greedy pairs, arterial endpoints | 20 | +4.31 | +2.37 | +1.94 | -0.46 | -5.56 to +4.46 | -1.57 to +0.03 | 4/5 |
| Direct greedy pairs, arterial endpoints | 30 | +7.04 | +3.68 | +3.36 | -0.73 | -5.11 to +7.82 | -1.74 to +0.09 | 4/5 |

### Combined generator-and-selection effect with greedy reselection

| Comparison | Calls | Δ traversed km | Δ repeated km | Δ unique km | Δ arterial pp | Unique km range | Arterial pp range | Positive seeds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform endpoints | 5 | -0.15 | -0.01 | -0.14 | -0.00 | -0.56 to +0.32 | -0.06 to +0.03 | 2/5 |
| Uniform endpoints | 10 | +0.39 | +0.07 | +0.32 | +0.15 | -2.42 to +4.68 | -0.13 to +0.57 | 2/5 |
| Uniform endpoints | 20 | +2.34 | -0.78 | +3.12 | +0.17 | -3.64 to +7.62 | -0.70 to +1.04 | 4/5 |
| Uniform endpoints | 30 | +9.78 | +2.15 | +7.63 | +0.65 | +1.05 to +12.83 | -1.10 to +2.04 | 5/5 |
| Arterial endpoints | 5 | +0.43 | -0.15 | +0.59 | +0.09 | -0.78 to +2.22 | -0.07 to +0.42 | 4/5 |
| Arterial endpoints | 10 | +3.09 | -0.41 | +3.50 | +0.50 | +0.81 to +6.48 | -0.16 to +1.35 | 5/5 |
| Arterial endpoints | 20 | +7.39 | +0.35 | +7.05 | +0.65 | +0.43 to +10.67 | -0.58 to +1.22 | 5/5 |
| Arterial endpoints | 30 | +12.13 | +1.48 | +10.65 | +0.69 | +7.63 to +11.76 | +0.42 to +0.91 | 5/5 |


The pool ceilings measure the union of every candidate in each pool before selection.

| Candidate pool | Mean route km | Mean ceiling km | Mean arterial ceiling % | Mean candidates rerouted |
| --- | ---: | ---: | ---: | ---: |
| Uniform endpoints | 9.20 | 770.82 | 75.94 | 0.00 |
| Uniform waypoints | 9.42 | 852.33 | 79.24 | 212.60 |
| Arterial endpoints | 8.22 | 483.25 | 80.94 | 0.00 |
| Arterial waypoints | 8.48 | 566.18 | 83.50 | 226.40 |
| Configured corridors | 8.33 | 407.29 | 65.63 | 0.00 |

[Per-seed CSV](coverage_by_budget.csv) · [Coverage plot](coverage_by_budget.png) · [Efficiency plot](efficiency_by_budget.png)
