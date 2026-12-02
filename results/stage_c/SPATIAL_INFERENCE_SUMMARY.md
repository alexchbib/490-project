# Stage C: Greater Beirut Spatial Traffic Inference (Leave-Spines-Out & Virtual Sensors)

- **Corridors Version:** `beirut-corridors-v1-dbc5b29f58d6` (46 spines, 408 active legs)
- **Data Scope:** `215` snapshots, `84,787` usable observations (`5`-fold Leave-Spines-Out CV)
- **Best Zero-Shot Model:** `spatial_gbdt` (Delay Ratio MAE: `0.4533`, Speed MAE: `5.27 km/h`, Tier +/-1: `96.6%`)
- **Exploratory graph-model distance threshold:** `1000 m`
- Spatial folds use static graph free-flow times and share dates. Source legs that share a directed edge with a withheld leg are excluded. Only the virtual-sensor test measures later-date generalization.
- The API midpoint estimator returned `66,127/84,104` estimates at its fixed `750 m` search radius. See `api_midpoint_estimator` in report.json for its own scores and a matched baseline.

## 1. Zero-Shot Leave-Spines-Out Comparison (Never Probed Once)

| Model | Delay Ratio MAE | RMSE | R^2 | Speed MAE (km/h) | Tier Exact | Tier +/-1 | Congested F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| citywide_mean | 0.6089 | 0.8092 | 0.1852 | 6.95 | 53.8% | 88.4% | 0.881 |
| class_mean | 0.5726 | 0.7842 | 0.2346 | 6.67 | 55.1% | 91.3% | 0.887 |
| graph_idw | 0.5406 | 0.7521 | 0.2961 | 6.22 | 59.4% | 92.9% | 0.907 |
| spatial_gbdt | 0.4533 | 0.6539 | 0.4679 | 5.27 | 66.1% | 96.6% | 0.922 |

## 2. Error Decay vs. Graph Distance to Nearest Monitored Corridor

| Distance Bucket | Model | Obs | Delay Ratio MAE | Speed MAE (km/h) | Tier +/-1 | Congested F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0-250m | citywide_mean | 57822 | 0.5807 | 6.85 | 90.1% | 0.890 |
| 0-250m | graph_idw | 57822 | 0.4928 | 5.83 | 94.2% | 0.915 |
| 0-250m | spatial_gbdt | 57822 | 0.4301 | 5.11 | 97.0% | 0.925 |
| 250-750m | citywide_mean | 21588 | 0.6879 | 7.17 | 86.8% | 0.874 |
| 250-750m | graph_idw | 21588 | 0.6686 | 7.16 | 89.0% | 0.889 |
| 250-750m | spatial_gbdt | 21588 | 0.5213 | 5.50 | 95.4% | 0.912 |
| 750-1500m | citywide_mean | 3012 | 0.6623 | 7.66 | 76.4% | 0.816 |
| 750-1500m | graph_idw | 3012 | 0.6372 | 6.90 | 92.9% | 0.901 |
| 750-1500m | spatial_gbdt | 3012 | 0.4397 | 5.51 | 96.4% | 0.940 |
| >1500m | citywide_mean | 2365 | 0.5104 | 6.32 | 79.0% | 0.811 |
| >1500m | graph_idw | 2365 | 0.4159 | 6.40 | 96.5% | 0.903 |
| >1500m | spatial_gbdt | 2365 | 0.4154 | 6.82 | 98.0% | 0.936 |

## 3. Zero-Shot vs. Calibrated Virtual Sensor (Held-Out Future Day)

Calibrated on `2026-11-24, 2026-11-25` (`33` snaps), then **retired** ($0 ongoing calls) and evaluated on `2026-11-26, 2026-11-27, 2026-11-28, 2026-11-29, 2026-11-30, 2026-12-01, 2026-12-02` (`182` snaps):

| Approach | Delay Ratio MAE | RMSE | R^2 | Speed MAE (km/h) | Tier Exact | Tier +/-1 | Congested F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero_shot_citywide | 0.6045 | 0.8051 | 0.1929 | 6.93 | 53.2% | 88.6% | 0.879 |
| zero_shot_graph_idw | 0.5350 | 0.7468 | 0.3056 | 6.18 | 59.2% | 93.0% | 0.906 |
| zero_shot_spatial_gbdt | 0.4530 | 0.6564 | 0.4636 | 5.29 | 65.9% | 96.6% | 0.922 |
| calibrated_time_only | 0.3220 | 0.4987 | 0.6903 | 3.72 | 72.9% | 97.9% | 0.936 |
| calibrated_bias_idw | 0.3226 | 0.4705 | 0.7244 | 3.85 | 70.7% | 98.0% | 0.929 |
| calibrated_sensors_only_ridge | 0.2215 | 0.3483 | 0.8490 | 2.67 | 79.4% | 99.6% | 0.952 |
| calibrated_virtual_sensor_ridge | 0.2138 | 0.3373 | 0.8584 | 2.60 | 79.9% | 99.7% | 0.953 |

## 4. Monitoring Density Ablation (3 Seeds)

| Monitored Spines % | Spines Kept | Graph-IDW MAE | Citywide MAE | Speed MAE (km/h) | Tier +/-1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | 12 | 0.6073 | 0.6192 | 7.23 | 91.0% |
| 50% | 23 | 0.5529 | 0.5886 | 6.55 | 93.8% |
| 75% | 34 | 0.5394 | 0.6275 | 5.82 | 92.8% |
| 80% | 37 | 0.5028 | 0.5965 | 5.41 | 93.9% |

## 5. Network Coverage Extension (Zero Extra API Calls)

- **Directly monitored arterial/tertiary coverage:** `415.47 km` across `1067.90 km` directed arterial graph edges.
- **Nearby unmonitored arterial/tertiary segments inside `750 m` radius:** `3,249` road segments (`403.58 km` centerline).
