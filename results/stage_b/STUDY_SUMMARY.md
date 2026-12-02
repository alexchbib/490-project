# Greater Beirut Directed-Corridor Traffic Study

- **Corridors Version:** `beirut-corridors-v1-dbc5b29f58d6` (61 directed routes, 433 legs, 508.05 km)
- **Selected Model:** `hist_gbdt__history` (sufficient data: `True`)
- **Held-Out Test Brier:** `0.13918` vs. Constant Prior `0.24136`

## Policy Budget Tradeoff (Time-Weighted on Held-Out Test)

| Budget | Policy | API Calls | Outdated Rate | ETA MAE (s) | 60m Freshness |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10% | random_fixed | 318.0 | 53.3% | 39.9 | 11.0% |
| 10% | optimized_fixed | 318 | 51.3% | 39.4 | 11.2% |
| 10% | peak_hour | 318 | 53.1% | 40.7 | 11.2% |
| 10% | optimized_oldest_first | 318 | 51.9% | 39.8 | 11.7% |
| 10% | historical_change | 318 | 54.8% | 40.9 | 11.1% |
| 10% | optimized_ml | 318 | 48.1% | 31.0 | 12.7% |
| 10% | hindsight_oracle | 318 | 44.9% | 27.4 | 13.0% |
| 20% | random_fixed | 634.0 | 36.7% | 24.0 | 22.0% |
| 20% | optimized_fixed | 634 | 35.5% | 23.3 | 22.2% |
| 20% | peak_hour | 634 | 40.6% | 26.9 | 22.2% |
| 20% | optimized_oldest_first | 634 | 40.6% | 29.6 | 21.6% |
| 20% | historical_change | 634 | 42.2% | 31.6 | 19.6% |
| 20% | optimized_ml | 634 | 34.1% | 21.6 | 23.7% |
| 20% | hindsight_oracle | 634 | 29.2% | 18.8 | 23.8% |
| 35% | random_fixed | 1110.0 | 22.9% | 14.0 | 38.5% |
| 35% | optimized_fixed | 1110 | 21.4% | 14.0 | 38.6% |
| 35% | peak_hour | 1110 | 31.8% | 19.0 | 37.5% |
| 35% | optimized_oldest_first | 1110 | 27.0% | 18.2 | 33.9% |
| 35% | historical_change | 1110 | 27.1% | 19.4 | 32.2% |
| 35% | optimized_ml | 1110 | 21.0% | 13.1 | 36.9% |
| 35% | hindsight_oracle | 1110 | 15.2% | 10.9 | 37.5% |
| 50% | random_fixed | 1586.0 | 13.0% | 8.5 | 55.0% |
| 50% | optimized_fixed | 1586 | 12.1% | 8.5 | 55.0% |
| 50% | peak_hour | 1586 | 23.5% | 13.8 | 43.6% |
| 50% | optimized_oldest_first | 1586 | 17.8% | 12.8 | 43.7% |
| 50% | historical_change | 1586 | 17.2% | 12.2 | 44.2% |
| 50% | optimized_ml | 1586 | 12.6% | 8.3 | 48.5% |
| 50% | hindsight_oracle | 1586 | 7.2% | 6.8 | 48.9% |
| 75% | random_fixed | 2380.0 | 6.6% | 4.1 | 65.6% |
| 75% | optimized_fixed | 2380 | 5.9% | 4.2 | 65.7% |
| 75% | peak_hour | 2380 | 10.0% | 6.0 | 55.2% |
| 75% | optimized_oldest_first | 2380 | 5.9% | 4.1 | 65.6% |
| 75% | historical_change | 2380 | 5.5% | 3.9 | 63.9% |
| 75% | optimized_ml | 2380 | 4.1% | 3.0 | 64.4% |
| 75% | hindsight_oracle | 2380 | 1.6% | 2.0 | 65.2% |
| 100% | random_fixed | 3172.0 | 0.0% | 0.0 | 76.1% |
| 100% | optimized_fixed | 3172 | 0.0% | 0.0 | 76.1% |
| 100% | peak_hour | 3172 | 0.0% | 0.0 | 76.1% |
| 100% | optimized_oldest_first | 3172 | 0.0% | 0.0 | 76.1% |
| 100% | historical_change | 3172 | 0.0% | 0.0 | 76.1% |
| 100% | optimized_ml | 3172 | 0.0% | 0.0 | 76.1% |
| 100% | hindsight_oracle | 3172 | 0.0% | 0.0 | 76.1% |
