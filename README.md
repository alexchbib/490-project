# Beirut traffic sensing

Monitor collected road conditions and learn **when to refresh traffic observations** under a budget.
The model does not forecast congestion or fill unobserved roads with predictions.

The current study boundary runs from **Khalde to the end of Dbayeh**, including the seaside,
Sin el Fil, Hazmieh and Baabda. It is an editable planning envelope in
[config/greater_beirut.geojson](config/greater_beirut.geojson).

## Install and open the map

```bash
python3 -m pip install -r requirements.txt
python3 -m http.server 8000 --bind 127.0.0.1 --directory map_viewer/dist
```

Open **http://localhost:8000**. The viewer reads saved local captures; refreshing the map
never starts scraping. If observations look grey, select **Display time → Saved snapshot ·
show captured colors**. Current-time mode marks old observations stale.

The heavier OSMnx download/legacy export builder is optional:

```bash
python3 -m pip install -r requirements-geo.txt
```

## Collect a regional sweep

Preview the requests and caps without contacting the provider:

```bash
python3 -m traffic_sensing.collect_region --max-total-charge-usd 2
```

The current default plan has **30 patches / 750 fetched tile units**, covering all
**492 target grid cells**. Planned grid coverage does not guarantee observed road coverage.
The $2 limit is a spending guard, not an estimated bill or an optimized operating budget.

For a paid sweep, set `APIFY_TOKEN` privately in the shell, then explicitly execute:

```bash
python3 -m traffic_sensing.collect_region --max-total-charge-usd 2 --execute
```

Keep the terminal open. The collector saves progress and publishes successful captures to the
map. It stops on uncertainty and does not retry automatically. For fixed repeated traffic/weather
slots, see [reference campaigns](docs/REFERENCE_COLLECTION.md).

`.env.example` documents the optional credential file. The standard collection CLI reads the
process environment; the saved regional campaign launcher also supports a local `.env` file.

## Match observations and evaluate the project

Use [original-geometry monitoring and road sections](docs/MONITORING_SECTIONS.md) for the current
scraper. Monitoring sections keep traffic direction unspecified; the separate directed graph
supports A→B routing. Section reviews require spatial evidence and never invent directed labels.

The current workflow is:

1. Collect captures and retain their timestamps, run IDs and costs.
2. Match actual source fragments to road sections; inspect ambiguous or unmatched geometry.
3. Build repeated, reviewed section observations for training and evaluation.
4. Compare fixed, oldest-first and learned refresh schedules at equal acquisition costs.

The [real ML study guide](docs/RUN_REAL_ML_STUDY.md) gives runnable steps for repeated collection,
section review/event conversion, chronological training, policy replay and monthly cost projection.
The software supports reviewed sections; current real data still needs approved spatial labels
and repeated dates. Synthetic demos do not establish Beirut accuracy or savings.

For the historical training-data alternative, see [Tari'ak traffic and weather import](docs/HISTORICAL_DATA.md).
It filters the national vehicle-speed archive to the same Khalde–Dbayeh polygon and can attach
historical weather. This prepares samples and coverage reports; it does not automatically train
the model or treat historical vehicle speeds as Google congestion categories.
The same guide includes `aggregate_tari2ak`, which screens geometry and sampling support,
aggregates road-segment/direction windows, and constructs conservative speed-change refresh labels.

[Shared-patch optimization](docs/ROUTE_OPTIMIZATION.md) accounts for acquisition overlap during
selection. Keep this cost model when comparing source/destination candidates.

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
[simplification review](docs/SIMPLIFICATION_REVIEW.md) identifies optional complexity to consider
removing later; it distinguishes proposals from changes already made.

## Run checks

```bash
python3 -m unittest discover -s tests -q
node --test map_viewer/tests/*.test.mjs
```
