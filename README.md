# Beirut traffic sensing

Beirut traffic sensing studies **where to collect traffic estimates and when to refresh them**
under a query budget. The implemented ML model predicts whether a cached observation needs refreshing.

The current study boundary runs from **Khalde to the end of Dbayeh**, including the seaside,
Sin el Fil, Hazmieh and Baabda. It is an editable planning envelope in
[config/greater_beirut.geojson](config/greater_beirut.geojson).

## Install and open the map

```bash
python3 -m pip install -r requirements.txt
python3 -m http.server 8000 --bind 127.0.0.1 --directory map_viewer/dist
```

Open **http://localhost:8000**. The viewer reads saved local captures. If observations look grey,
select **Display time → Saved snapshot ·
show captured colors**. Current-time mode marks old observations stale.

The heavier OSMnx download/legacy export builder is optional:

```bash
python3 -m pip install -r requirements-geo.txt
```

## Data collection

The ongoing corridor campaign uses Mapbox Directions for traffic estimates and Open-Meteo for weather.
An external schedule dispatches the [collection workflow](.github/workflows/collect_beirut_corridors.yml),
which saves observations and weather under `data/beirut_corridors_live/` on the `data-collection` branch.
The 30 configured corridors are an experimental sample for collecting repeated observations, training
refresh models, and testing schedules. The intended deployment covers a broader Greater Beirut road network.

### Separate regional tile sweep

Preview the requests and caps without contacting the provider:

```bash
python3 -m traffic_sensing.collect_region --max-total-charge-usd 2
```

The current default plan has **30 patches / 750 fetched tile units**, covering all
**492 target grid cells**. Planned grid coverage does not guarantee observed road coverage.
The $2 limit caps spending for the sweep.

For a paid sweep, set `APIFY_TOKEN` privately in the shell, then explicitly execute:

```bash
python3 -m traffic_sensing.collect_region --max-total-charge-usd 2 --execute
```

Keep the terminal open. The collector saves progress and publishes successful captures to the
map. It stops on uncertainty and leaves any retry to the operator. For fixed repeated traffic/weather
slots, see [reference campaigns](docs/REFERENCE_COLLECTION.md).

`.env.example` documents the optional credential file. The standard collection CLI reads the
process environment. The saved regional campaign launcher also supports a local `.env` file.

## Spatial optimization

The offline benchmark compares random single edges, random and greedy corridor selection, uniform
and arterial-biased endpoints, and direct and waypoint routes. Greedy selects the largest gain in
arterial-weighted unique directed length. Generated routes share a 3.5–16 km length limit. A
waypoint route uses at most one off-path guide, with its remaining checkpoints placed along the route.
The saved production corridors provide a curated reference with their own endpoints and constraints.

### Five-seed means at 30 hypothetical calls

| Strategy | Unique km | Arterial coverage | Mean selected route km | Traversed km | Repeated km |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random single edges | 3.57 | 0.10% | 0.12 | 3.57 | 0.00 |
| Random uniform waypoint routes | 194.63 | 28.04% | 9.68 | 290.47 | 95.83 |
| Greedy uniform direct routes | 306.66 | 49.60% | 12.54 | 376.09 | 69.43 |
| Waypoint routes on the same uniform direct greedy pairs | 308.69 | 48.95% | 12.68 | 380.44 | 71.75 |
| Greedy uniform waypoint routes | 314.29 | 50.25% | 12.86 | 385.87 | 71.58 |
| Greedy arterial waypoint routes | 287.75 | 53.19% | 12.36 | 370.73 | 82.98 |
| Full production reference | 227.91 | 36.24% | 8.80 | 264.10 | 36.19 |

- **Selection.** Within the uniform waypoint pool, greedy gained 119.66 unique km over random by
  traversing 95.40 km more and repeating 24.26 km less. Within the production pool, greedy gained
  28.08 unique km over random at 20 calls. Every production ordering covers the full set at 30 calls.
- **Arterial endpoint bias.** With greedy waypoint selection at 30 calls, bias increased arterial
  coverage by 2.94 percentage points and reduced total unique coverage by 26.54 km.
- **Waypoints.** Rerouting the same direct greedy pairs gained 2.03 unique km for uniform endpoints
  and 3.36 km for arterial endpoints. On average, both variants traveled farther, repeated more
  distance and lost arterial coverage. Each gained unique coverage in four of five seeds.
  Regenerating routes and rerunning greedy together gained 7.63 km and 10.65 km respectively.

These numbers estimate **expected graph coverage** from static routes and assume one hypothetical
call per selected edge or corridor. Verified live traffic coverage requires matching returned provider
observations to the graph. Live costs depend on the provider and its actual requests and responses.
The [shared-patch optimizer](docs/ROUTE_OPTIMIZATION.md) models acquisition overlap for the separate
tile sweep.

Run the benchmark and its focused tests offline after installing the dependencies.

```bash
python3 -m traffic_sensing.spatial_coverage_benchmark
python3 -m unittest discover -s tests -p "test_spatial_coverage_benchmark.py" -v
```

The default output directory, `outputs/spatial_coverage_benchmark/`, contains `report.md`,
`coverage_by_budget.csv`, `coverage_by_budget.png` and `efficiency_by_budget.png`. The CSV contains
per-seed results, including the fixed-pair reruns. The report summarizes paired effects and their
ranges. The plots show the original strategy curves.

## Temporal optimization

The corridor replay evaluates four policies under a shared simulated budget. It compares fixed
rotation in a seeded random order, fixed rotation in the optimized order, length-weighted oldest-first,
and ML refresh priority with a periodic oldest-first slot. The classifier predicts the probability
that a cached leg estimate has materially changed. ML scheduling sums length-weighted probabilities
across each corridor. The study compares a constant prior, logistic regression, random forest and
histogram gradient boosting using chronological train, validation and test splits.

The tile workflow retains capture times, run IDs and costs, and reviews ambiguous matches to
[original-geometry road sections](docs/MONITORING_SECTIONS.md) before building repeat observations.
Those sections keep traffic direction unspecified. The [real ML study guide](docs/RUN_REAL_ML_STUDY.md)
covers section review, training, policy replay and monthly cost projections.

## Roadmap

- **Completed.** Offline spatial benchmarking, traffic and weather capture, section review and
  matching tools, and budgeted temporal replay with fixed, oldest-first and learned policies.
- **Ongoing.** Collect repeated Beirut snapshots and build chronological evaluation sets. Compare
  policies on later Beirut observations using calibration, stale and unknown road rates, and measured
  acquisition costs where available.
- **Proposed.** Test time-of-day refresh rules and randomized exploration against the existing policies.
  Evaluate a persistent budgeted scheduler after offline comparisons. External data integration and
  smaller-road reconstruction are separate proposed experiments.

### Local and external dataset integration (proposed)

Compare Beirut-only training, external-only training on a public dataset such as METR-LA, and combined
training or external pretraining followed by Beirut fine-tuning where compatible. Align features,
target definitions and sampling intervals before combining sources. Evaluate each approach on the
same chronologically held-out Beirut observations and keep those observations out of training and
tuning. The existing [Tari'ak traffic and weather import](docs/HISTORICAL_DATA.md) prepares regional
vehicle-speed windows and conservative speed-change labels for a separate historical data source.

### Traffic reconstruction on smaller roads (proposed)

Test whether sparse-observation roads can be estimated from neighboring traffic, graph connectivity,
road characteristics, historical patterns, time of day and weather. Start with historical medians,
neighbor interpolation and regression. Consider graph neural networks if simpler methods leave room
for improvement on held-out roads and times. Label map states separately as directly acquired
provider estimates, model predictions, or unknown conditions when coverage or model support is lacking.

## Where things live

| Path | Contents |
| --- | --- |
| `traffic_sensing/` | Collection, graph matching, optimization and ML code |
| `map_viewer/` | Traffic map, review viewer and JavaScript tests |
| `config/` | Editable monitoring boundary |
| `tests/` | Offline Python tests |
| `docs/` | Technical guides, experiment notes and historical workflows |
| `outputs/` | Ignored local captures, models and experiment results |
| `output/`, `cache/` | Existing graph/OSM inputs, retained for offline reproducibility |

Start with the [documentation index](docs/README.md). The
[simplification review](docs/SIMPLIFICATION_REVIEW.md) records completed changes and proposed cleanup.

## Run checks

```bash
python3 -m unittest discover -s tests -q
node --test map_viewer/tests/*.test.mjs
```
