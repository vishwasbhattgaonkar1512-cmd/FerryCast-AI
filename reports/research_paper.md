# FerryCast-AI: Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System

## Abstract

FerryCast-AI is an end-to-end machine learning and predictive decision-support system designed for Toronto Island Park ferry operations. Using 261,538 historical 15-minute ticket records (`2015–2025`) regularized onto a 373,189-interval chronological grid, the system forecasts both **Sales Count** and **Redemption Count** across four short-term horizons: 15 minutes (`H1`), 30 minutes (`H2`), 1 hour (`H3`), and 2 hours (`H4`). Evaluated strictly out-of-sample on 2025 data, `HistGradientBoostingRegressor` achieves the lowest MAE for Sales Count (`12.85` at `H1`, `14.33` at `H4`), while `RandomForestRegressor` achieves the lowest MAE for Redemption Count (`12.80` at `H1`, `14.29` at `H4`), substantially outperforming Naive, Moving Average, and Linear Regression baselines. Residual-quantile 90% prediction intervals calibrated on 2024 data achieve 88.67%–89.57% empirical coverage on 2025 test data.

---

## 1. Introduction & Problem Statement

Anticipatory management of ferry terminals requires short-term visibility into both ticket purchases and redemptions. Historical reporting alone cannot warn operators of approaching surges. FerryCast-AI addresses this gap by combining leakage-free time-series feature engineering, multi-horizon machine learning, empirical uncertainty quantification, and a 7-page Streamlit decision-support interface.

## 2. Project Objectives

1. Audit and preprocess 10+ years of 15-minute ferry ticket data without distorting non-operating periods.
2. Engineer strictly causal lag, rolling, and cyclical temporal features.
3. Train and compare Baseline (`Naive`, `MovingAverage`, `LinearRegression`) and ML (`RandomForest`, `GradientBoosting`) models across 2 targets × 4 horizons.
4. Quantify forecast uncertainty via 90% residual-quantile prediction intervals.
5. Deliver statistical peak-demand alerts and operational recommendations in a reproducible Streamlit application.

## 3. Dataset Description & Preprocessing

- **Source:** `data/raw/Toronto Island Ferry Tickets.csv` (261,538 rows, `2015-05-01 13:30:00` to `2025-12-21 22:30:00`).
- **Quality Findings:** Zero nulls, zero duplicate timestamps, zero negative values, and **0** rows where both `Sales Count == 0` and `Redemption Count == 0`. Missing 15-minute intervals (111,651 intervals, 29.92%) correspond to unrecorded zero-activity / non-operating periods.
- **Preprocessing:** Reindexed onto a complete 15-minute grid (373,189 rows) with an explicit `is_observed` flag (`1` for recorded, `0` for reconstructed). Extreme summer spikes (max 7,229 sales / 7,216 redemptions on `2023-08-15 20:15:00`) were retained.

## 4. Feature Engineering

All features at forecast origin `t` use only information available at or before `t`:
- **Lags:** `1, 2, 4, 8` intervals for both targets.
- **Rolling Statistics:** `mean, std, max, min` over windows of `4, 8, 12` intervals.
- **Temporal & Cyclical:** `hour`, `minute`, `dayofweek`, `day`, `month`, `quarter`, `is_weekend`, `dayofyear`, plus `sin`/`cos` encodings of hour and day of week.
- **Cross-Target:** `sales_minus_redemp` and `sales_redemp_ratio` at origin `t`.

## 5. Forecasting Methodology & Validation

- **Chronological Split:** Train (`< 2024-01-01`), Calibration (`2024-01-01` to `2024-12-31`), Test (`>= 2025-01-01`).
- **Direct Multi-Horizon Strategy:** Separate models trained for `H1` (15m), `H2` (30m), `H3` (60m), and `H4` (120m).
- **Metrics:** MAE, RMSE, WAPE, sMAPE, zero-safe MAPE, Forecast Accuracy (`100 - WAPE`), and Peak Miss Rate (95th training percentile).

## 6. Results & Uncertainty Analysis

- **Sales Count:** `GradientBoosting` achieved `MAE = 12.85` (`H1`), `13.08` (`H2`), `13.47` (`H3`), and `14.33` (`H4`), reducing 2-hour MAE by 45.1% vs. `Naive` (`26.12`).
- **Redemption Count:** `RandomForest` achieved `MAE = 12.80` (`H1`), `13.09` (`H2`), `13.51` (`H3`), and `14.29` (`H4`), reducing 2-hour MAE by 48.1% vs. `Naive` (`27.54`).
- **Uncertainty:** 90% residual-quantile intervals achieved **89.42%–89.57%** coverage for `Sales Count` (`GradientBoosting`) and **88.67%–88.96%** coverage for `Redemption Count` (`RandomForest`).

## 7. Operational Implications & Limitations

- Statistical peak alerts (`Normal`, `Elevated`, `High`, `Critical`) support terminal staffing and queue readiness.
- **Limitations:** `statsmodels` (ARIMA/SARIMA) is not installed and full seasonal SARIMA on 373,189 intervals is computationally prohibitive without downsampling; no live telemetry feed or vessel capacity data is available.

## 8. Conclusion

FerryCast-AI demonstrates that causal lag/rolling features paired with tree-based ensembles provide accurate, well-calibrated short-term ferry demand forecasts up to 2 hours ahead.

## 9. References

1. City of Toronto Open Data — *Toronto Island Ferry Ticket Counts* (`Toronto Island Ferry Tickets.csv`).
2. Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, pp. 2825–2830.
