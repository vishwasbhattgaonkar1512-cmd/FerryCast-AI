# FerryCast-AI — Model Evaluation Report

**Evaluation Set:** `2025-01-01` to `2025-12-21` (out-of-sample chronological split)  
**Calibration Set:** `2024-01-01` to `2024-12-31` (90% residual quantiles)  
**Training Set:** `2015-05-01` to `2023-12-31`  
**Source Files:** `models/evaluation_results/model_comparison.csv`, `models/evaluation_results/uncertainty_summary.csv`

---

## 1. Sales Count — Out-of-Sample Evaluation

| Horizon | Model | MAE | RMSE | WAPE (%) | sMAPE (%) | MAPE Non-Zero (%) | Forecast Accuracy (%) | Peak Miss Rate (%) | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 (15m) | Naive | 16.3211 | 67.5620 | 36.89 | 87.31 | 119.28 | 63.11 | 19.05 | 0.00 |
| H1 (15m) | MovingAverage | 14.9364 | 55.0591 | 33.76 | 87.10 | 106.20 | 66.24 | 18.76 | 0.00 |
| H1 (15m) | LinearRegression | 13.7611 | 49.8769 | 31.10 | 92.06 | 118.73 | 68.90 | 18.40 | 0.68 |
| H1 (15m) | RandomForest | 13.0517 | 49.4063 | 29.50 | 96.98 | 100.43 | 70.50 | 17.10 | 68.39 |
| H1 (15m) | **GradientBoosting** | **12.8473** | **49.2078** | **29.04** | 96.24 | **97.02** | **70.96** | **16.42** | 3.24 |
| H2 (30m) | Naive | 17.2865 | 68.6093 | 39.07 | 89.24 | 125.15 | 60.93 | 20.38 | 0.00 |
| H2 (30m) | MovingAverage | 16.3561 | 56.6799 | 36.97 | 90.34 | 114.24 | 63.03 | 20.87 | 0.00 |
| H2 (30m) | LinearRegression | 14.6214 | 50.7366 | 33.05 | 93.60 | 130.64 | 66.95 | 20.54 | 0.54 |
| H2 (30m) | RandomForest | 13.3324 | 49.8971 | 30.13 | 97.25 | 100.92 | 69.87 | 17.95 | 69.47 |
| H2 (30m) | **GradientBoosting** | **13.0825** | **49.4603** | **29.57** | 97.48 | **98.16** | **70.43** | **17.91** | 2.88 |
| H3 (60m) | Naive | 19.4050 | 70.7053 | 43.86 | 93.07 | 129.57 | 56.14 | 24.67 | 0.00 |
| H3 (60m) | MovingAverage | 19.7430 | 60.4249 | 44.62 | 98.06 | 138.57 | 55.38 | 26.36 | 0.00 |
| H3 (60m) | LinearRegression | 16.3922 | 52.3531 | 37.05 | 96.23 | 156.30 | 62.95 | 24.99 | 0.46 |
| H3 (60m) | RandomForest | 13.7182 | 50.2722 | 31.00 | 97.22 | 104.16 | 69.00 | 19.65 | 70.93 |
| H3 (60m) | **GradientBoosting** | **13.4737** | **49.9300** | **30.45** | 96.41 | **99.56** | **69.55** | **19.13** | 4.18 |
| H4 (120m) | Naive | 26.1237 | 78.4649 | 59.04 | 108.11 | 166.97 | 40.96 | 34.57 | 0.00 |
| H4 (120m) | MovingAverage | 27.4372 | 70.5335 | 62.01 | 114.00 | 176.65 | 37.99 | 37.61 | 0.00 |
| H4 (120m) | LinearRegression | 20.7768 | 56.9813 | 46.96 | 103.51 | 223.52 | 53.04 | 35.75 | 0.51 |
| H4 (120m) | RandomForest | 14.5972 | 51.1217 | 32.99 | 98.64 | 111.28 | 67.01 | 22.77 | 69.03 |
| H4 (120m) | **GradientBoosting** | **14.3277** | **50.8573** | **32.38** | **92.43** | **105.49** | **67.62** | 22.89 | 3.95 |

---

## 2. Redemption Count — Out-of-Sample Evaluation

| Horizon | Model | MAE | RMSE | WAPE (%) | sMAPE (%) | MAPE Non-Zero (%) | Forecast Accuracy (%) | Peak Miss Rate (%) | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 (15m) | Naive | 17.3831 | 68.9362 | 38.99 | 81.14 | 135.27 | 61.01 | 18.24 | 0.00 |
| H1 (15m) | MovingAverage | 15.5533 | 56.8096 | 34.88 | 74.03 | 109.38 | 65.12 | 17.68 | 0.00 |
| H1 (15m) | LinearRegression | 14.3059 | 51.2625 | 32.09 | 94.56 | 114.74 | 67.91 | 17.80 | 0.44 |
| H1 (15m) | **RandomForest** | **12.7974** | 49.9838 | **28.70** | 98.91 | **93.65** | **71.30** | 15.81 | 70.42 |
| H1 (15m) | GradientBoosting | 12.8860 | **49.8806** | 28.90 | 93.76 | 94.55 | 71.10 | **15.45** | 3.39 |
| H2 (30m) | Naive | 18.2784 | 70.3509 | 41.00 | 83.83 | 126.13 | 59.00 | 20.24 | 0.00 |
| H2 (30m) | MovingAverage | 17.2064 | 59.1888 | 38.59 | 79.62 | 114.86 | 61.41 | 20.32 | 0.00 |
| H2 (30m) | LinearRegression | 15.1477 | 52.4950 | 33.97 | 95.23 | 118.73 | 66.03 | 20.08 | 0.47 |
| H2 (30m) | **RandomForest** | **13.0871** | 50.4774 | **29.35** | 99.14 | **91.32** | **70.65** | **16.93** | 73.07 |
| H2 (30m) | GradientBoosting | 13.1846 | **50.3314** | 29.57 | 97.89 | 92.41 | 70.43 | 17.25 | 4.50 |
| H3 (60m) | Naive | 20.1318 | 73.4603 | 45.15 | 86.10 | 126.87 | 54.85 | 24.43 | 0.00 |
| H3 (60m) | MovingAverage | 20.8475 | 64.1774 | 46.76 | 91.72 | 133.16 | 53.24 | 24.87 | 0.00 |
| H3 (60m) | LinearRegression | 16.8526 | 54.5127 | 37.80 | 100.17 | 142.71 | 62.20 | 24.03 | 0.54 |
| H3 (60m) | **RandomForest** | **13.5086** | 50.9598 | **30.30** | 99.43 | 96.24 | **69.70** | 18.92 | 82.56 |
| H3 (60m) | GradientBoosting | 13.5739 | **50.9428** | 30.44 | 96.96 | **94.10** | 69.56 | **18.72** | 3.99 |
| H4 (120m) | Naive | 27.5439 | 83.4152 | 61.78 | 105.59 | 148.97 | 38.22 | 34.13 | 0.00 |
| H4 (120m) | MovingAverage | 29.4926 | 77.4991 | 66.15 | 112.25 | 175.96 | 33.85 | 36.61 | 0.00 |
| H4 (120m) | LinearRegression | 21.4273 | 60.1410 | 48.06 | 108.34 | 194.85 | 51.94 | 34.09 | 0.50 |
| H4 (120m) | **RandomForest** | **14.2915** | 52.0092 | **32.05** | 100.16 | 98.18 | **67.95** | **20.40** | 73.56 |
| H4 (120m) | GradientBoosting | 14.3867 | **51.9271** | 32.27 | 94.62 | **96.22** | 67.73 | 20.68 | 4.04 |

---

## 3. Best Model Selection & Error Drift Analysis

- **Sales Count:** `GradientBoosting` (`HistGradientBoostingRegressor`) outperforms all other models on MAE, RMSE, and WAPE across every horizon, while training ~18× faster than `RandomForest` (3–4s vs. ~69s).
- **Redemption Count:** `RandomForest` achieves the lowest MAE (`12.80` at H1 → `14.29` at H4), while `GradientBoosting` achieves slightly lower RMSE (`49.88` at H1 → `51.93` at H4).
- **Error Drift (H1 → H4):**
  - `Naive` degrades sharply from H1 to H4 (`Sales MAE`: `16.32` → `26.12`, +60.0%).
  - `GradientBoosting` degrades gracefully (`Sales MAE`: `12.85` → `14.33`, +11.5%), demonstrating that lag, rolling, and cyclical temporal features preserve predictive signal 2 hours ahead.

---

## 4. Prediction Interval Coverage (90% Nominal)

- **Sales Count (`GradientBoosting`):** Empirical coverage of **89.57%** (H1), **89.54%** (H2), **89.56%** (H3), and **89.42%** (H4), with mean interval widths of `44.70` to `51.94` tickets.
- **Redemption Count (`RandomForest`):** Empirical coverage of **88.91%** (H1), **88.96%** (H2), **88.67%** (H3), and **88.81%** (H4), with mean interval widths of `43.80` to `50.26` tickets.

---

## 5. Model Limitations

- **ARIMA / SARIMA:** Not implemented in the current environment (`statsmodels` is not installed, and full seasonal SARIMA on 373,189 15-minute intervals is computationally prohibitive without heavy downsampling).
- **Zero-inflated MAPE:** Standard MAPE on non-zero actuals remains elevated (~91%–105%) because small denominators (1–3 tickets) amplify percentage errors; WAPE (28.7%–32.4%) is the more reliable operational metric.
