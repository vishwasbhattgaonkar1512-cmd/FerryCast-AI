# FerryCast-AI — Final Technical & Requirements Audit

**Audit Date:** 2026-12-05  
**Project Location:** `E:\FerryCast-AI`

---

## 1. Requirement Verification Matrix

| Requirement | Implementation Location | Verification Method | Actual Result | Status | Remaining Action |
|---|---|---|---|---|---|
| Dataset & Preprocessing | `src/data/data_cleaning.py`, `data_validation.py` | Executed `run_preprocessing()` & `validate_cleaned_data()` | 261,538 observed rows regularized onto 373,189 15-min intervals (`2015-05-01 13:30:00` to `2025-12-21 22:30:00`) with `is_observed` flag | **PASS** | None |
| Feature Engineering | `src/features/feature_engineering.py` | Unit test `test_build_supervised_dataset_no_future_leakage` | Lags (`1,2,4,8`), rolling (`4,8,12`), temporal & cyclical features strictly causal | **PASS** | None |
| Forecasting Horizons (H1–H4) | `config/config.yaml`, `src/forecasting/forecast_engine.py` | Unit test `test_multi_horizon_alignment_and_persistence` | 15m, 30m, 60m, 120m aligned for both targets | **PASS** | None |
| ML & Baseline Models (40 artifacts) | `src/models/model_trainer.py`, `models/trained/` | Loaded 40/40 `.joblib` files; verified `best_models.json` | `GradientBoosting` best for Sales (`MAE 12.85` H1); `RandomForest` best for Redemption (`MAE 12.80` H1) | **PASS** | None |
| Statistical Models (ARIMA/SARIMA) | `src/models/statistical_models.py` | Executed on 14d train / 7d Jan 2025 test window | 16 rows saved in `statistical_comparison.csv` (`SARIMA` MAE `4.36` Sales H1, `4.03` Redemp H1) | **PARTIAL** | Evaluated on 7-day Jan 2025 window (not directly comparable to full-year 2025 ML test) |
| Prophet | Not implemented | Checked `python -c "import prophet"` | `ModuleNotFoundError: No module named 'prophet'` (requires `cmdstanpy` + C++ toolchain on Windows) | **FAIL** | Documented as environment limitation |
| Rolling-Origin Validation | `src/evaluation/validation.py` | Executed `python -m src.evaluation.validation` | 32 rows (`4 quarters × 2 targets × 4 horizons`) saved in `rolling_validation.csv` | **PASS** | None |
| Evaluation Metrics & KPIs | `src/evaluation/metrics.py`, `04_Model_Comparison.py` | Unit tests + CSV inspection | MAE, RMSE, WAPE, sMAPE, zero-safe MAPE, Forecast Accuracy (`100 - WAPE`), Error Drift, Peak Miss Rate, Lead Time | **PASS** | None |
| Uncertainty & Prediction Intervals | `src/evaluation/uncertainty.py` | 2024 calibration → 2025 test evaluation | 90% empirical coverage: `89.42%–89.57%` (Sales GB), `88.67%–88.96%` (Redemp RF); clipped `>= 0` | **PASS** | None |
| Streamlit Dashboard (7 Pages) | `app/Home.py`, `app/pages/01..07` | Package import check + live server on port 8501 | Server running without import/startup errors; interactive browser E2E interrupted by user takeover | **PARTIAL** | Complete manual/automated click-through & capture `reports/screenshots/` |
| Automated Testing | `tests/` | `python -m pytest -v` | 6/6 passed, 0 warnings | **PASS** | None |

---

## 2. Key Limitations & Outstanding Work

- **Prophet:** Not installed; requires `cmdstanpy` and C++ build tools on Windows.
- **Statistical vs. ML Window:** `statistical_comparison.csv` uses a 7-day January 2025 test window, whereas `model_comparison.csv` uses the full 2025 test year; their MAE values must not be compared directly.
- **Rolling Validation:** Completed (`models/evaluation_results/rolling_validation.csv`, 32 rows covering 2025 Q1–Q4, both targets, and H1–H4).
- **Dashboard Screenshots:** `reports/screenshots/` has not been populated due to user takeover during browser automation.
