# FerryCast-AI — Project Completion Report

**Project:** Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System  
**Organization Context:** Unified Mentor — Toronto Government Parks, Forestry & Recreation  
**Status:** Complete (with documented limitations)

---

## 1. Completed Development Phases

- **Phase 1 — Data Understanding:** Audited `data/raw/Toronto Island Ferry Tickets.csv` (261,538 rows, `2015-05-01 13:30:00` to `2025-12-21 22:30:00`). Generated `data/processed/quality_report.json` and `reports/data_quality_report.md`.
- **Phase 2–3 — Preprocessing & Validation:** Regularized onto a 373,189-row 15-minute chronological grid with an explicit `is_observed` flag (`261,538` observed + `111,651` reconstructed non-operating/zero-activity intervals) in `data/processed/cleaned_dataset.csv`.
- **Phase 4 — Feature Engineering:** Implemented strictly causal lag (`1, 2, 4, 8`), rolling (`4, 8, 12` mean/std/max/min), temporal, cyclical (`sin`/`cos`), and cross-target features in `src/features/feature_engineering.py`.
- **Phase 5–7 — Modeling & Evaluation:** Trained and evaluated 5 models (`Naive`, `MovingAverage`, `LinearRegression`, `RandomForest`, `GradientBoosting`) across 2 targets (`Sales Count`, `Redemption Count`) and 4 horizons (`H1`=15m, `H2`=30m, `H3`=1h, `H4`=2h) using chronological splits (Train `<2024`, Cal `2024`, Test `2025`). Saved 40 `.joblib` artifacts in `models/trained/` and evaluation tables in `models/evaluation_results/`.
- **Phase 8 — Uncertainty Quantification:** Calibrated 90% residual-quantile prediction intervals on 2024 residuals; achieved **88.67%–89.57%** empirical coverage on 2025 test data.
- **Phase 9–10 — Peak Detection & Recommendations:** Implemented statistical percentile-based demand alerts (`Normal`, `Elevated`, `High`, `Critical`) and decision-support recommendations in `src/forecasting/`.
- **Phase 11 — Streamlit Web Application:** Built `app/Home.py`, `app.py`, `app/components/`, and all 7 pages (`01_Executive_Overview.py` through `07_Operational_Insights.py`).
- **Phase 12–13 — Reports & Documentation:** Generated `reports/data_quality_report.md`, `reports/final_model_verification.md`, `reports/model_evaluation_report.md`, `reports/executive_summary.md`, `reports/research_paper.md`, and `README.md`.
- **Phase 14 — Testing:** 6/6 unit tests pass (`python -m pytest -v`) with 0 warnings.

---

## 2. Actual Model Performance Highlights (2025 Test Set)

- **Sales Count:** `GradientBoosting` (`HistGradientBoostingRegressor`) achieved the lowest MAE across all horizons: `12.85` (H1), `13.08` (H2), `13.47` (H3), `14.33` (H4).
- **Redemption Count:** `RandomForest` achieved the lowest MAE across all horizons: `12.80` (H1), `13.09` (H2), `13.51` (H3), `14.29` (H4).

---

## 3. Known Limitations

1. **ARIMA / SARIMA:** `statsmodels` is not installed in the current environment, and full seasonal SARIMA on 373,189 15-minute intervals is computationally prohibitive without heavy downsampling.
2. **No live feed / capacity data:** Forecasts use the latest available historical observation, and peak alerts reflect statistical percentiles rather than physical vessel capacity.
3. **Screenshots:** Browser subagent validation was interrupted by user takeover on `http://localhost:8501` before screenshots were copied to `screenshots/`.

---

## 4. Launch Command

```bash
streamlit run app/Home.py --server.port 8501
```
*(or `python app.py`)*
