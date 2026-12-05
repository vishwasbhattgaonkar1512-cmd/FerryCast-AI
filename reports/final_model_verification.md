# FerryCast-AI — Final Model Verification & Quality Audit

**Audit Date:** 2026-12-05  
**Pipeline:** `python -m src.models.model_trainer`  
**Status:** **PASSED** (Exit Code 0)

---

## 1. Training Execution Status

- The background training and evaluation pipeline (`python -m src.models.model_trainer`) completed with **exit code 0**.
- All 40 model-target-horizon combinations were trained on `< 2024-01-01`, calibrated on `2024-01-01` to `2024-12-31`, and evaluated out-of-sample on `>= 2025-01-01`.

---

## 2. Models Successfully Trained

1. `Naive` (`NaiveForecaster`)
2. `MovingAverage` (`MovingAverageForecaster`, 4-interval rolling mean)
3. `LinearRegression` (`StandardScaler` + `Ridge(alpha=1.0)`)
4. `RandomForest` (`RandomForestRegressor(n_estimators=80, max_depth=14, min_samples_leaf=5)`)
5. `GradientBoosting` (`HistGradientBoostingRegressor(max_iter=150, max_depth=8, learning_rate=0.08)`)

---

## 3. Model-Target-Horizon Coverage

- **Targets (2):** `Sales Count`, `Redemption Count`
- **Horizons (4):** `H1` (15 min), `H2` (30 min), `H3` (60 min), `H4` (120 min)
- **Models (5):** `Naive`, `MovingAverage`, `LinearRegression`, `RandomForest`, `GradientBoosting`
- **Total Combinations:** `2 × 4 × 5 = 40` — **40/40 verified** in `models/evaluation_results/model_comparison.csv`, `models/evaluation_results/uncertainty_summary.csv`, and `models/trained/*.joblib`.

---

## 4. Evaluation Metrics (2025 Out-of-Sample Test Set)

### Sales Count — Best & Baseline Comparison

| Horizon | Model | MAE | RMSE | WAPE (%) | sMAPE (%) | Peak Miss Rate (%) |
|---|---|---:|---:|---:|---:|---:|
| H1 (15m) | Naive | 16.32 | 67.56 | 36.89 | 87.31 | 19.05 |
| H1 (15m) | **GradientBoosting** | **12.85** | **49.21** | **29.04** | 96.24 | **16.42** |
| H2 (30m) | Naive | 17.29 | 68.61 | 39.07 | 89.24 | 20.38 |
| H2 (30m) | **GradientBoosting** | **13.08** | **49.46** | **29.57** | 97.48 | **17.91** |
| H3 (60m) | Naive | 19.41 | 70.71 | 43.86 | 93.07 | 24.67 |
| H3 (60m) | **GradientBoosting** | **13.47** | **49.93** | **30.45** | 96.41 | **19.13** |
| H4 (120m) | Naive | 26.12 | 78.46 | 59.04 | 108.11 | 34.57 |
| H4 (120m) | **GradientBoosting** | **14.33** | **50.86** | **32.38** | 92.43 | 22.89 |

### Redemption Count — Best & Baseline Comparison

| Horizon | Model | MAE | RMSE | WAPE (%) | sMAPE (%) | Peak Miss Rate (%) |
|---|---|---:|---:|---:|---:|---:|
| H1 (15m) | Naive | 17.38 | 68.94 | 38.99 | 81.14 | 18.24 |
| H1 (15m) | **RandomForest** | **12.80** | 49.98 | **28.70** | 98.91 | 15.81 |
| H2 (30m) | Naive | 18.28 | 70.35 | 41.00 | 83.83 | 20.24 |
| H2 (30m) | **RandomForest** | **13.09** | 50.48 | **29.35** | 99.14 | **16.93** |
| H3 (60m) | Naive | 20.13 | 73.46 | 45.15 | 86.10 | 24.43 |
| H3 (60m) | **RandomForest** | **13.51** | 50.96 | **30.30** | 99.43 | 18.92 |
| H4 (120m) | Naive | 27.54 | 83.42 | 61.78 | 105.59 | 34.13 |
| H4 (120m) | **RandomForest** | **14.29** | 52.01 | **32.05** | 100.16 | **20.40** |

---

## 5. Best Model for Each Target & Horizon

- **Sales Count:** `GradientBoosting` (`HistGradientBoostingRegressor`) achieved the lowest MAE across all four horizons (`12.85` at H1 → `14.33` at H4).
- **Redemption Count:** `RandomForest` achieved the lowest MAE across all four horizons (`12.80` at H1 → `14.29` at H4), closely followed by `GradientBoosting` (`12.89` at H1 → `14.39` at H4).

---

## 6. Forecasting Correctness Checks

- **Chronological splitting:** Train (`< 2024-01-01`), Calibration (`2024`), Test (`>= 2025-01-01`) — no random shuffling.
- **No future leakage:** Lag features (`1, 2, 4, 8`) and rolling windows (`4, 8, 12`) are strictly causal at origin `t`.
- **Horizon alignment:** `build_supervised_dataset` shifts `target_col` by `-horizon_steps` (`1, 2, 4, 8` for 15m, 30m, 60m, 120m) and aligns `target_timestamp` accordingly.
- **Missing intervals:** Regularized onto a 15-minute grid with explicit `is_observed` flag (`261,538` observed + `111,651` reconstructed).
- **Non-negative predictions:** All model predictions and lower bounds are clipped at `>= 0.0`.

---

## 7. Uncertainty Analysis Results

- **Method:** 90% residual-quantile prediction intervals calibrated on 2024 out-of-sample residuals.
- **Empirical Coverage (2025 Test Set):**
  - `Sales Count` (`GradientBoosting`): **89.57%** (H1), **89.54%** (H2), **89.56%** (H3), **89.42%** (H4)
  - `Redemption Count` (`RandomForest`): **88.91%** (H1), **88.96%** (H2), **88.67%** (H3), **88.81%** (H4)
- **Mean Interval Width:**
  - `Sales Count` (`GradientBoosting`): `44.70` (H1) → `51.94` (H4)
  - `Redemption Count` (`RandomForest`): `43.80` (H1) → `50.26` (H4)
- Note: Prediction intervals represent empirical historical error bounds, not guaranteed confidence.

---

## 8. Model Persistence Verification

- **40/40** `.joblib` artifacts verified in `models/trained/`.
- Each artifact stores the fitted model, `q_low`, `q_high`, `interval_level`, `feature_cols`, `target_col`, `horizon`, `horizon_steps`, and `peak_threshold`.
- Verified round-trip loading and inference via `load_model_artifact` and `predict_from_features` in `tests/test_forecasting.py`.

---

## 9. Test Results

- Command: `python -m pytest -v`
- Result: **6 passed, 0 failed** (`tests/test_data_processing.py`, `tests/test_feature_engineering.py`, `tests/test_metrics.py`, `tests/test_forecasting.py`).

---

## 10. Remaining Technical Issues & Limitations

1. **ARIMA / SARIMA:** `statsmodels` is not installed in the current Python environment, and fitting full seasonal SARIMA (`s=96` or `s=672`) across 373,189 15-minute intervals is computationally prohibitive without heavy downsampling/truncation. Documented as a limitation.
2. **Pandas 4 deprecation warnings:** `Series.dt.dayofweek` and `Series.dt.dayofyear` emit `Pandas4Warning` in `src/features/feature_engineering.py` (non-blocking, easy to update to `day_of_week` / `day_of_year`).
