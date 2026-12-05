# FerryCast-AI: A Multi-Horizon Time-Series Forecasting and Uncertainty-Aware Decision Support Framework for Ferry Ticket Demand

**Author:** Vishwas Bhattgaonkar  
**Project Context:** Unified Mentor — Toronto Government Parks, Forestry & Recreation  
**Repository:** https://github.com/vishwasbhattgaonkar1512-cmd/FerryCast-AI  
**Date:** December 2025  

---

## Abstract

Short-term passenger demand forecasting is essential for anticipatory terminal operations, queue management, and safety preparedness in urban ferry networks. Traditional ticket reporting systems provide retrospective summaries of ridership but lack forward-looking visibility into near-term demand surges and quantitative estimates of forecast uncertainty. This paper presents **FerryCast-AI**, an end-to-end, uncertainty-aware multi-horizon forecasting and decision-support framework developed for Toronto Island Park ferry operations. Using 261,538 observed 15-minute ticket records spanning May 1, 2015 to December 21, 2025—regularized onto a 373,189-interval chronological grid—the framework independently forecasts two operational targets (**Sales Count** and **Redemption Count**) across four short-term horizons: 15 minutes ($H_1$), 30 minutes ($H_2$), 1 hour ($H_3$), and 2 hours ($H_4$). Strictly causal lag, rolling-window, cyclical temporal, and cross-target features are engineered to prevent future-data leakage. Five model families—Naïve, Moving Average, Ridge Linear Regression, Random Forest, and Histogram-based Gradient Boosting—are trained chronologically on pre-2024 data, calibrated on 2024 residuals, and evaluated out-of-sample on full-year 2025 data. Experimental results demonstrate that `HistGradientBoostingRegressor` achieves the lowest Mean Absolute Error (MAE) for Sales Count across all horizons (`12.85` at $H_1$ to `14.33` at $H_4$), reducing 2-hour MAE by 45.1% relative to the Naïve baseline (`26.12`), while `RandomForestRegressor` achieves the lowest MAE for Redemption Count (`12.80` at $H_1$ to `14.29` at $H_4$). Residual-quantile 90% prediction intervals achieve `89.42%–89.57%` empirical coverage for Sales Count and `88.67%–88.96%` for Redemption Count on 2025 test data. Additionally, `ARIMA(2,0,2)` and `SARIMA(1,0,1)(1,0,0,96)` are evaluated on a separate 14-day training / 7-day January 2025 test window, and expanding-window rolling-origin validation across all four 2025 quarters confirms seasonal robustness. Key limitations include the absence of a live telemetry feed, external weather/event covariates, physical vessel capacity limits, and `Prophet` (unimplemented due to Windows `cmdstanpy`/C++ toolchain constraints).

**Keywords:** Time-Series Forecasting, Ferry Ticket Demand, Multi-Horizon Prediction, Gradient Boosting, Random Forest, Prediction Intervals, Decision Support Systems.

---

## Table of Contents

1. Introduction  
2. Problem Statement and Objectives  
3. Related Work  
4. Dataset Description  
5. Data Preprocessing  
6. Exploratory Data Analysis  
7. Feature Engineering  
8. Proposed System Architecture  
9. Forecasting Methodology  
10. Experimental Design  
11. Evaluation Metrics  
12. Results and Discussion  
13. Uncertainty Quantification  
14. Peak-Demand Detection and Operational Decision Support  
15. Streamlit Dashboard Implementation  
16. Limitations  
17. Future Scope  
18. Conclusion  
19. References  
20. Appendix  

---

## 1. Introduction

Public ferry services connecting urban centers to recreational islands experience pronounced temporal variability driven by commuting schedules, weekend leisure travel, and seasonal tourism. For Toronto Island Park ferry operations, terminal staff and operational supervisors must manage ticket sales, boarding queues, and crowd safety under rapidly changing demand conditions. Retrospective analytics—such as daily or monthly ridership summaries—explain what has already occurred but cannot alert operators to an impending surge 15 to 120 minutes in advance.

Multi-horizon short-term forecasting addresses this operational gap by translating recent ticketing telemetry into actionable near-term projections. However, point forecasts alone are insufficient for operational decision-making: a predicted count of 50 tickets carries very different operational implications if the 90% prediction interval is $[40, 60]$ versus $[0, 120]$. Uncertainty-aware forecasting pairs point estimates with calibrated prediction intervals, enabling operators to distinguish routine demand from high-variance regimes.

**FerryCast-AI** integrates data validation, leakage-free feature engineering, multi-horizon machine learning and statistical models, empirical uncertainty quantification, statistical peak-demand detection, and a seven-page interactive Streamlit decision-support dashboard.

---

## 2. Problem Statement and Objectives

Let $y_t^{(s)} \in \mathbb{Z}_{\ge 0}$ denote **Sales Count** and $y_t^{(r)} \in \mathbb{Z}_{\ge 0}$ denote **Redemption Count** at 15-minute interval $t$. Given historical observations $\mathcal{H}_t = \{y_{\tau}^{(s)}, y_{\tau}^{(r)}, \mathbf{x}_{\tau}\}_{\tau \le t}$ available at forecast origin $t$, the forecasting task is to estimate:

$$\hat{y}_{t+h \mid t}^{(m)} = f_{m, h}(\mathbf{z}_t), \quad m \in \{s, r\}, \quad h \in \{1, 2, 4, 8\}$$

where $h \in \{1, 2, 4, 8\}$ corresponds to horizons $H_1$ (15 min), $H_2$ (30 min), $H_3$ (1 hour), and $H_4$ (2 hours).

The primary objectives are:
1. Audit and regularize 10+ years of 15-minute ferry ticket data while preserving the distinction between observed and non-operating intervals.
2. Engineer strictly causal lag, rolling, and cyclical temporal features without target or future-data leakage.
3. Train, calibrate, and evaluate baseline, machine learning, and statistical models under chronological validation.
4. Quantify prediction uncertainty via 90% residual-quantile prediction intervals and validate empirical coverage.
5. Deliver statistical peak-demand alerts and conditional decision-support recommendations in a reproducible Streamlit application.

---

## 3. Related Work

Short-term transit demand forecasting has been extensively studied using both classical statistical models and machine learning ensembles. Box et al. [2] formalized autoregressive integrated moving average (ARIMA) and seasonal ARIMA (SARIMA) models for capturing autocorrelation and periodic seasonality in univariate time series. Hyndman and Athanasopoulos [7] provide a comprehensive treatment of forecast evaluation, emphasizing scale-independent and percentage-error pitfalls when series contain zeros.

For tabular time-series regression with nonlinear interactions, ensemble tree methods—specifically Random Forests [3] and Gradient Boosting Machines [4]—have demonstrated strong accuracy and robustness to heavy-tailed distributions, implemented efficiently in Scikit-learn [5]. For uncertainty quantification, Vovk et al. [8] established conformal and residual-based prediction intervals, which construct distribution-free empirical bounds from out-of-sample calibration residuals without assuming Gaussianity. **FerryCast-AI** builds on these foundations by combining causal lag/rolling feature engineering with histogram-based gradient boosting, random forests, and split-conformal/residual-quantile intervals tailored to zero-inflated 15-minute ferry ticket counts.

---

## 4. Dataset Description

The source dataset is `Toronto Island Ferry Tickets.csv` [1], containing 15-minute interval ticket counts for Toronto Island Park ferries.

| Metric | Value |
|---|---|
| Raw Observed Records | 261,538 |
| Regularized 15-Min Intervals | 373,189 |
| Missing / Reconstructed Intervals | 111,651 (29.92%) |
| Date Range | `2015-05-01 13:30:00` to `2025-12-21 22:30:00` |
| Missing Values (Nulls) | 0 |
| Duplicate Timestamps | 0 |
| Negative Values | 0 |
| Sales Count Mean / Std / Max | 49.60 / 99.86 / 7,229 |
| Redemption Count Mean / Std / Max | 48.89 / 104.55 / 7,216 |

*Table 1: Dataset summary and data quality statistics from `data/processed/quality_report.json`.*

---

## 5. Data Preprocessing

In the raw dataset, **0 records (0.00%)** have both `Sales Count == 0` and `Redemption Count == 0`. Whenever an interval had zero sales and zero redemptions (e.g., overnight non-operating hours or off-season closures), no row was emitted.

To enable valid lag and rolling-window operations, `src/data/data_cleaning.py` performs:
1. Datetime parsing and chronological sorting.
2. Defensive duplicate-timestamp aggregation (summing counts if duplicates occur).
3. Non-negativity clamping ($\max(0, y)$).
4. Reindexing onto a complete 15-minute grid (`373,189` rows) with an explicit `is_observed` indicator (`1` for originally recorded intervals, `0` for reconstructed zero-activity/non-operating intervals).

---

## 6. Exploratory Data Analysis

- **Zero-Inflation:** Within the 261,538 observed rows, `Sales Count == 0` occurs in 20,548 rows (7.86%) and `Redemption Count == 0` occurs in 27,830 rows (10.64%).
- **Heavy-Tailed Peaks:** The 99th percentiles are 458 (Sales) and 508 (Redemption), while the maximums reach 7,229 (Sales) and 7,216 (Redemption) at `2023-08-15 20:15:00`. These extreme spikes were retained as genuine high-volume stress events.

---

## 7. Feature Engineering

All features at forecast origin $t$ in `src/features/feature_engineering.py` use only information available at or before $t$:
- **Lag Features:** $y_{t-k}$ for $k \in \{1, 2, 4, 8\}$ (15m, 30m, 1h, 2h prior) for both targets.
- **Rolling Statistics:** Rolling `mean`, `std`, `max`, and `min` over windows $w \in \{4, 8, 12\}$ (1h, 2h, 3h).
- **Temporal & Cyclical Features:** `hour`, `minute`, `day_of_week`, `day`, `month`, `quarter`, `is_weekend`, `day_of_year`, plus $\sin/\cos$ encodings of fractional hour and day of week.
- **Cross-Target Features:** `sales_minus_redemp` and `(Sales + 1) / (Redemption + 1)` at origin $t$.

---

## 8. Proposed System Architecture

```mermaid
flowchart LR
    A["Raw CSV (261,538 rows)"] --> B["Data Validation & Cleaning (373,189 15-min rows)"]
    B --> C["Causal Feature Engineering (49 features)"]
    C --> D["Chronological Split: Train (<2024) | Cal (2024) | Test (2025)"]
    D --> E["Model Training (5 Families x 2 Targets x 4 Horizons)"]
    E --> F["2024 Residual Calibration (90% Intervals)"]
    F --> G["Out-of-Sample Evaluation & Rolling Validation"]
    G --> H["7-Page Streamlit Decision Support Dashboard"]
```
*Figure 1: End-to-end FerryCast-AI forecasting and decision-support pipeline.*

---

## 9. Forecasting Methodology

Five model families are trained independently for each target and horizon (40 `.joblib` artifacts):
1. **Naïve (`NaiveForecaster`):** $\hat{y}_{t+h \mid t} = y_t$.
2. **Moving Average (`MovingAverageForecaster`):** 4-interval rolling mean at origin $t$.
3. **Linear Regression:** `StandardScaler` + `Ridge(alpha=1.0)`.
4. **Random Forest:** `RandomForestRegressor(n_estimators=80, max_depth=14, min_samples_leaf=5)`.
5. **Gradient Boosting:** `HistGradientBoostingRegressor(max_iter=150, max_depth=8, learning_rate=0.08, min_samples_leaf=20)`.

Additionally, `ARIMA(2,0,2)` and `SARIMA(1,0,1)(1,0,0,96)` are implemented in `src/models/statistical_models.py` using `statsmodels` [6]. `Prophet` and `XGBoost` are **not** implemented in the codebase.

---

## 10. Experimental Design

- **Holdout Split:** Train (`2015-05-01` to `2023-12-31`), Calibration (`2024-01-01` to `2024-12-31`), Test (`2025-01-01` to `2025-12-21`). No random shuffling is used.
- **Rolling-Origin Validation:** Expanding-window validation across `2025-Q1`, `2025-Q2`, `2025-Q3`, and `2025-Q4` using `HistGradientBoostingRegressor` (`models/evaluation_results/rolling_validation.csv`).
- **Statistical Model Window:** `ARIMA` and `SARIMA` were evaluated on a separate 14-day training / 7-day January 2025 test window (`models/evaluation_results/statistical_comparison.csv`) and are **not** directly compared against full-year 2025 ML results.

---

## 11. Evaluation Metrics

- **MAE:** $\frac{1}{N}\sum_{i=1}^N |y_i - \hat{y}_i|$
- **RMSE:** $\sqrt{\frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2}$
- **WAPE (%):** $\frac{\sum |y_i - \hat{y}_i|}{\sum |y_i|} \times 100$
- **Forecast Accuracy (%):** $\max(0, 100 - \text{WAPE})$ (project-defined WAPE-derived indicator).
- **Error Drift:** $\text{MAE}_{H_4} - \text{MAE}_{H_1}$.
- **Peak Miss Rate (%):** Fraction of actual peaks ($\ge$ 95th training percentile) where $\hat{y}_i < \text{threshold}$.
- **Prediction Interval Width:** $\text{Upper Bound} - \text{Lower Bound}$.

---

## 12. Results and Discussion

### 12.1 Sales Count (2025 Full-Year Out-of-Sample Test)

| Horizon | Model | MAE | RMSE | WAPE (%) | Forecast Accuracy (%) | Peak Miss Rate (%) |
|---|---|---:|---:|---:|---:|---:|
| H1 (15m) | Naive | 16.32 | 67.56 | 36.89 | 63.11 | 19.05 |
| H1 (15m) | **GradientBoosting** | **12.85** | **49.21** | **29.04** | **70.96** | **16.42** |
| H2 (30m) | **GradientBoosting** | **13.08** | **49.46** | **29.57** | **70.43** | **17.91** |
| H3 (60m) | **GradientBoosting** | **13.47** | **49.93** | **30.45** | **69.55** | **19.13** |
| H4 (120m) | Naive | 26.12 | 78.46 | 59.04 | 40.96 | 34.57 |
| H4 (120m) | **GradientBoosting** | **14.33** | **50.86** | **32.38** | **67.62** | 22.89 |

*Table 2: Sales Count out-of-sample performance (`models/evaluation_results/model_comparison.csv`).*

### 12.2 Redemption Count (2025 Full-Year Out-of-Sample Test)

| Horizon | Model | MAE | RMSE | WAPE (%) | Forecast Accuracy (%) | Peak Miss Rate (%) |
|---|---|---:|---:|---:|---:|---:|
| H1 (15m) | Naive | 17.38 | 68.94 | 38.99 | 61.01 | 18.24 |
| H1 (15m) | **RandomForest** | **12.80** | 49.98 | **28.70** | **71.30** | 15.81 |
| H2 (30m) | **RandomForest** | **13.09** | 50.48 | **29.35** | **70.65** | **16.93** |
| H3 (60m) | **RandomForest** | **13.51** | 50.96 | **30.30** | **69.70** | 18.92 |
| H4 (120m) | Naive | 27.54 | 83.42 | 61.78 | 38.22 | 34.13 |
| H4 (120m) | **RandomForest** | **14.29** | 52.01 | **32.05** | **67.95** | **20.40** |

*Table 3: Redemption Count out-of-sample performance (`models/evaluation_results/model_comparison.csv`).*

### 12.3 Statistical Models (Separate 7-Day Jan 2025 Window)

On the 14-day train / 7-day January 2025 test window, `SARIMA(1,0,1)(1,0,0,96)` outperformed `ARIMA(2,0,2)` across all horizons (`Sales H1 MAE`: `4.36` vs. `4.82`; `Redemption H1 MAE`: `4.03` vs. `5.14`).

### 12.4 Rolling-Origin Validation (2025 Q1–Q4, GradientBoosting)

Across 32 quarterly folds, `Sales Count` H1 `MAE` ranged from `5.15` (Q1 winter) to `23.26` (Q3 peak summer), with `WAPE` improving to `22.37%` in Q3 due to higher ridership volume.

---

## 13. Uncertainty Quantification

Using 2024 calibration residuals $e_i = y_i - \hat{y}_i$, empirical 5th and 95th quantiles $(q_{\text{low}}, q_{\text{high}})$ form 90% prediction intervals $[\max(0, \hat{y} + q_{\text{low}}), \max(0, \hat{y} + q_{\text{high}})]$. On 2025 test data, `GradientBoosting` achieved **89.42%–89.57%** empirical coverage for Sales Count, and `RandomForest` achieved **88.67%–88.96%** coverage for Redemption Count.

---

## 14. Peak-Demand Detection and Operational Decision Support

Historical 75th, 90th, and 95th percentiles classify forecasts into `Normal`, `Elevated`, `High`, and `Critical` statistical demand. These thresholds are **statistical indicators**, not verified vessel capacity or safety limits.

---

## 15. Streamlit Dashboard Implementation

The seven-page Streamlit application (`app/Home.py`) provides: (1) Executive Overview, (2) Historical Analytics, (3) Demand Forecasting, (4) Model Comparison, (5) Peak Demand Alerts, (6) Uncertainty Analysis, and (7) Operational Insights.

---

## 16. Limitations

1. Historical data ends December 21, 2025; no live operational feed is connected.
2. No physical vessel capacity, weather, or event covariates are available.
3. `Prophet` is not implemented due to Windows `cmdstanpy`/C++ toolchain requirements.
4. Statistical models were evaluated on a shorter 7-day window than full-year ML models.
5. Automated browser E2E screenshot capture remains incomplete.

---

## 17. Future Scope

Future work includes integrating live ticketing telemetry, weather/event APIs, physical vessel capacity thresholds, `Prophet` benchmarking, and automated drift monitoring.

---

## 18. Conclusion

FerryCast-AI demonstrates that strictly causal lag, rolling, and cyclical features paired with `HistGradientBoostingRegressor` and `RandomForestRegressor` deliver accurate, well-calibrated short-term ferry demand forecasts up to 2 hours ahead.

---

## 19. References

[1] City of Toronto Open Data, "Toronto Island Ferry Ticket Counts," Dataset (`Toronto Island Ferry Tickets.csv`), 2015–2025.  
[2] G. E. P. Box, G. M. Jenkins, G. C. Reinsel, and G. M. Ljung, *Time Series Analysis: Forecasting and Control*, 5th ed. Hoboken, NJ, USA: John Wiley & Sons, 2015.  
[3] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, Oct. 2001.  
[4] J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *Annals of Statistics*, vol. 29, no. 5, pp. 1189–1232, Oct. 2001.  
[5] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.  
[6] S. Seabold and J. Perktold, "Statsmodels: Econometric and statistical modeling with Python," in *Proc. 9th Python in Science Conf.*, 2010, pp. 92–96.  
[7] R. J. Hyndman and G. Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed. Melbourne, Australia: OTexts, 2021.  
[8] V. Vovk, A. Gammerman, and G. Shafer, *Algorithmic Learning in a Random World*. New York, NY, USA: Springer, 2005.  

---

## 20. Appendix

- **Reproducibility:** `python -m src.data.data_cleaning`, `python -m src.models.model_trainer`, `python -m pytest -q`, `python -m streamlit run app/Home.py`.
- **Environment:** Python `3.11.9`, `pandas 3.1.2`, `scikit-learn 1.9.1`, `statsmodels 0.15.0`, `streamlit 1.68.0`.
