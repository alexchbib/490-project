# Greater Beirut Directed-Corridor Traffic Study

- **Corridors Version:** `beirut-corridors-v1-dbc5b29f58d6` (61 directed routes, 433 legs, 508.05 km)
- **Selected Model:** `hist_gbdt__core` (sufficient data: `True`)
- **Held-Out Test Brier:** `0.1601` vs. Constant Prior `0.23516`

## Policy Budget Tradeoff (Time-Weighted on Held-Out Test)

| Budget | Policy | API Calls | Outdated Rate | ETA MAE (s) | 60m Freshness |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10% | random_fixed | 226.0 | 50.0% | 26.3 | 10.2% |
| 10% | optimized_fixed | 226 | 48.2% | 26.3 | 10.5% |
| 10% | peak_hour | 226 | 51.0% | 26.9 | 10.5% |
| 10% | optimized_oldest_first | 226 | 47.5% | 24.5 | 11.0% |
| 10% | historical_change | 226 | 50.6% | 26.3 | 10.6% |
| 10% | optimized_ml | 226 | 45.8% | 21.5 | 11.9% |
| 10% | hindsight_oracle | 226 | 42.1% | 19.9 | 11.6% |
| 20% | random_fixed | 451.0 | 35.1% | 18.0 | 20.4% |
| 20% | optimized_fixed | 451 | 32.9% | 16.8 | 20.6% |
| 20% | peak_hour | 451 | 39.4% | 19.7 | 20.8% |
| 20% | optimized_oldest_first | 451 | 35.3% | 18.6 | 20.3% |
| 20% | historical_change | 451 | 39.8% | 21.2 | 18.7% |
| 20% | optimized_ml | 451 | 32.0% | 15.0 | 21.9% |
| 20% | hindsight_oracle | 451 | 26.9% | 13.8 | 21.5% |
| 35% | random_fixed | 790.0 | 21.8% | 10.9 | 35.8% |
| 35% | optimized_fixed | 790 | 19.6% | 10.8 | 35.9% |
| 35% | peak_hour | 790 | 30.9% | 14.5 | 35.4% |
| 35% | optimized_oldest_first | 790 | 24.4% | 13.3 | 31.5% |
| 35% | historical_change | 790 | 25.7% | 14.4 | 30.2% |
| 35% | optimized_ml | 790 | 19.5% | 9.9 | 35.4% |
| 35% | hindsight_oracle | 790 | 14.2% | 8.7 | 34.1% |
| 50% | random_fixed | 1129.0 | 12.0% | 6.7 | 51.1% |
| 50% | optimized_fixed | 1129 | 10.8% | 6.9 | 51.2% |
| 50% | peak_hour | 1129 | 24.2% | 11.2 | 41.1% |
| 50% | optimized_oldest_first | 1129 | 14.5% | 8.8 | 40.9% |
| 50% | historical_change | 1129 | 15.8% | 9.9 | 40.7% |
| 50% | optimized_ml | 1129 | 11.3% | 6.7 | 45.7% |
| 50% | hindsight_oracle | 1129 | 6.4% | 5.2 | 45.1% |
| 75% | random_fixed | 1693.0 | 6.0% | 3.3 | 60.7% |
| 75% | optimized_fixed | 1693 | 5.1% | 3.3 | 60.9% |
| 75% | peak_hour | 1693 | 10.5% | 5.6 | 51.0% |
| 75% | optimized_oldest_first | 1693 | 5.4% | 3.3 | 61.0% |
| 75% | historical_change | 1693 | 5.8% | 3.5 | 58.6% |
| 75% | optimized_ml | 1693 | 3.9% | 2.5 | 60.1% |
| 75% | hindsight_oracle | 1693 | 1.7% | 1.5 | 60.5% |
| 100% | random_fixed | 2257.0 | 0.0% | 0.0 | 70.2% |
| 100% | optimized_fixed | 2257 | 0.0% | 0.0 | 70.2% |
| 100% | peak_hour | 2257 | 0.0% | 0.0 | 70.2% |
| 100% | optimized_oldest_first | 2257 | 0.0% | 0.0 | 70.2% |
| 100% | historical_change | 2257 | 0.0% | 0.0 | 70.2% |
| 100% | optimized_ml | 2257 | 0.0% | 0.0 | 70.2% |
| 100% | hindsight_oracle | 2257 | 0.0% | 0.0 | 70.2% |
