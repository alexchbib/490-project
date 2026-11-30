# Stage C: Greater Beirut Spatial Traffic Inference (Leave-Spines-Out & Virtual Sensors)

- **Corridors Version:** `beirut-corridors-v1-dbc5b29f58d6` (46 spines, 408 active legs)
- **Data Scope:** `148` snapshots, `58,400` usable observations (`5`-fold Leave-Spines-Out CV)
- **Best Zero-Shot Model:** `spatial_gbdt` (Delay Ratio MAE: `0.4229`, Speed MAE: `5.14 km/h`, Tier +/-1: `96.7%`)
- **Exploratory graph-model distance threshold:** `1000 m`
- Spatial folds use static graph free-flow times and share dates. Source legs that share a directed edge with a withheld leg are excluded. Only the virtual-sensor test measures later-date generalization.
- The API midpoint estimator returned `45,570/57,937` estimates at its fixed `750 m` search radius. See `api_midpoint_estimator` in report.json for its own scores and a matched baseline.

## 1. Zero-Shot Leave-Spines-Out Comparison (Never Probed Once)

| Model | Delay Ratio MAE | RMSE | R^2 | Speed MAE (km/h) | Tier Exact | Tier +/-1 | Congested F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| citywide_mean | 0.5773 | 0.7698 | 0.1990 | 6.90 | 51.3% | 88.7% | 0.872 |
| class_mean | 0.5398 | 0.7426 | 0.2545 | 6.57 | 53.5% | 91.6% | 0.878 |
| graph_idw | 0.5083 | 0.7121 | 0.3144 | 6.13 | 58.0% | 93.2% | 0.901 |
| spatial_gbdt | 0.4229 | 0.6127 | 0.4926 | 5.14 | 65.0% | 96.7% | 0.916 |

## 2. Error Decay vs. Graph Distance to Nearest Monitored Corridor

| Distance Bucket | Model | Obs | Delay Ratio MAE | Speed MAE (km/h) | Tier +/-1 | Congested F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0-250m | citywide_mean | 39865 | 0.5492 | 6.80 | 90.3% | 0.879 |
| 0-250m | graph_idw | 39865 | 0.4607 | 5.72 | 94.5% | 0.908 |
| 0-250m | spatial_gbdt | 39865 | 0.3974 | 4.94 | 97.2% | 0.920 |
| 250-750m | citywide_mean | 14834 | 0.6532 | 7.12 | 87.2% | 0.866 |
| 250-750m | graph_idw | 14834 | 0.6320 | 7.07 | 89.3% | 0.884 |
| 250-750m | spatial_gbdt | 14834 | 0.4924 | 5.45 | 95.2% | 0.903 |
| 750-1500m | citywide_mean | 2073 | 0.6446 | 7.81 | 76.3% | 0.807 |
| 750-1500m | graph_idw | 2073 | 0.6214 | 6.98 | 92.5% | 0.896 |
| 750-1500m | spatial_gbdt | 2073 | 0.4194 | 5.44 | 97.1% | 0.939 |
| >1500m | citywide_mean | 1628 | 0.4883 | 6.30 | 80.2% | 0.805 |
| >1500m | graph_idw | 1628 | 0.4005 | 6.40 | 96.8% | 0.896 |
| >1500m | spatial_gbdt | 1628 | 0.4216 | 6.73 | 97.8% | 0.913 |

## 3. Zero-Shot vs. Calibrated Virtual Sensor (Held-Out Future Day)

Calibrated on `2026-11-24, 2026-11-25` (`33` snaps), then **retired** ($0 ongoing calls) and evaluated on `2026-11-26, 2026-11-27, 2026-11-28, 2026-11-29, 2026-11-30` (`115` snaps):

| Approach | Delay Ratio MAE | RMSE | R^2 | Speed MAE (km/h) | Tier Exact | Tier +/-1 | Congested F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zero_shot_citywide | 0.5613 | 0.7513 | 0.2122 | 6.87 | 49.6% | 89.1% | 0.865 |
| zero_shot_graph_idw | 0.4903 | 0.6913 | 0.3329 | 6.04 | 57.3% | 93.5% | 0.897 |
| zero_shot_spatial_gbdt | 0.4204 | 0.6099 | 0.4808 | 5.22 | 63.9% | 96.6% | 0.913 |
| calibrated_time_only | 0.3669 | 0.5476 | 0.5814 | 4.32 | 67.7% | 97.0% | 0.922 |
| calibrated_bias_idw | 0.3270 | 0.4650 | 0.6982 | 4.10 | 67.6% | 97.5% | 0.918 |
| calibrated_sensors_only_ridge | 0.2200 | 0.3392 | 0.8394 | 2.83 | 77.1% | 99.5% | 0.945 |
| calibrated_virtual_sensor_ridge | 0.2161 | 0.3316 | 0.8465 | 2.80 | 77.2% | 99.6% | 0.944 |

## 4. Monitoring Density Ablation (3 Seeds)

| Monitored Spines % | Spines Kept | Graph-IDW MAE | Citywide MAE | Speed MAE (km/h) | Tier +/-1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | 12 | 0.5728 | 0.5864 | 7.17 | 91.2% |
| 50% | 23 | 0.5213 | 0.5581 | 6.46 | 93.8% |
| 75% | 34 | 0.5094 | 0.5995 | 5.75 | 93.2% |
| 80% | 37 | 0.4755 | 0.5679 | 5.35 | 94.2% |

## 5. Network Coverage Extension (Zero Extra API Calls)

- **Directly monitored arterial/tertiary coverage:** `415.47 km` across `1067.90 km` directed arterial graph edges.
- **Nearby unmonitored arterial/tertiary segments inside `750 m` radius:** `3,249` road segments (`403.58 km` centerline).
