# FerryCast-AI: Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System

**Prepared by:** Vishwas Bhattgaonkar  
**Academic Background:** B.E. Computer Science and Engineering – Artificial Intelligence and Machine Learning  
**Project Organization:** Unified Mentor  
**Domain:** Artificial Intelligence, Machine Learning, Time-Series Forecasting, Data Analytics, and Predictive Decision Support  

---

## Abstract

Short-term passenger demand forecasting is essential for efficient ferry terminal operations, staffing, and queue management. Ferry ticket demand exhibits strong intraday seasonality, day-of-week variations, and sudden seasonal surges that make static scheduling insufficient. This paper presents **FerryCast-AI**, an end-to-end machine learning and statistical forecasting system designed to predict short-term ferry ticket demand at 15-minute intervals. Using historical transaction data spanning May 1, 2015, to December 21, 2025 (`261,538` observed records regularized into `373,189` uniform 15-minute intervals), the system forecasts two operational targets—**Sales Count** and **Redemption Count**—across four short-term horizons: **15 minutes (H1)**, **30 minutes (H2)**, **1 hour (H3)**, and **2 hours (H4)**.

To prevent data leakage, the dataset is split strictly chronologically: training data prior to January 1, 2024; calibration data for calendar year 2024; and held-out testing data for calendar year 2025. Leakage-free lag features (`1, 2, 4, 8`), rolling window statistics (`4, 8, 12` intervals), and cyclical temporal features are engineered for supervised learning. Seven models are evaluated: Naïve Forecasting, Moving Average, Linear Regression, Random Forest, Gradient Boosting, ARIMA(2,0,2), and SARIMA(1,0,1)(1,0,0,96). On the full 2025 test set, **Gradient Boosting** achieves the lowest Mean Absolute Error (MAE) for **Sales Count** (`12.85` at H1 to `14.33` at H4), while **Random Forest** achieves the lowest MAE for **Redemption Count** (`12.80` at H1 to `14.29` at H4). Empirical 90% prediction intervals calibrated on 2024 residuals achieve **89.42%–89.57%** test-period coverage for Sales Count and **88.67%–88.96%** for Redemption Count. Finally, an interactive 7-page Streamlit dashboard translates forecasts, uncertainty bounds, and percentile-based peak alerts into actionable operational insights.

**Keywords:** Time-Series Forecasting, Machine Learning, Ferry Demand Prediction, Random Forest, Gradient Boosting, SARIMA, Predictive Analytics, Demand Forecasting, Streamlit, Decision Support System.

---

## 1. Introduction

Public waterborne transit and ferry services experience highly dynamic passenger demand. Unlike fixed-capacity commuter rail with steady weekday peaks, island and recreational ferry services are influenced by tourism, weekend leisure travel, seasonal weather, and intraday departure schedules. When ticket sales or boarding redemptions surge unexpectedly, terminals face ticket-booth congestion, long boarding queues, and strained staff allocation. Conversely, over-staffing during quiet off-peak periods wastes operational resources.

Historical ticket transaction logs provide a rich empirical record of past demand behavior. By analyzing patterns across 15-minute intervals, machine learning models can learn how recent sales momentum, time of day, and day of week relate to near-term future demand. Short-term forecasts—spanning 15 minutes to 2 hours ahead—are particularly valuable because they align directly with real-time operational decisions such as opening additional ticket counters, deploying boarding staff, or preparing overflow queue lanes.

**FerryCast-AI** was developed under the **Unified Mentor** internship program to provide a complete, reproducible, and interpretable short-term forecasting pipeline and interactive decision-support dashboard.

---

## 2. Problem Statement

Ferry terminal operators face three interconnected operational challenges:

1. **Unpredictable Ticket Sales:** Sudden spikes in ticket purchases can overwhelm point-of-sale counters within a single 15-to-30-minute window.
2. **Variations in Ticket Redemption:** Ticket redemptions (actual boarding) often lag behind sales or cluster around specific departure times, creating distinct gate-congestion patterns.
3. **Lack of Short-Term Foresight:** Without quantitative forecasts across **15-minute (H1)**, **30-minute (H2)**, **1-hour (H3)**, and **2-hour (H4)** horizons, operational planning remains reactive rather than proactive.

FerryCast-AI addresses this gap by forecasting both **Sales Count** and **Redemption Count** across all four horizons, accompanied by calibrated uncertainty intervals and peak-demand alerts.

---

## 3. Project Objectives

1. **Analyze Historical Data:** Inspect over 10 years of ferry ticket transaction records for completeness, seasonality, and anomalies.
2. **Regularize Time Series:** Construct a uniform 15-minute time-series dataset without gaps or duplicate timestamps.
3. **Perform Exploratory Data Analysis (EDA):** Quantify distributions, hourly/daily patterns, zero-demand intervals, and missing-interval behavior.
4. **Engineer Leakage-Free Features:** Create lag, rolling, and temporal features strictly from past and current observations.
5. **Implement & Benchmark Models:** Train and evaluate baseline heuristics, linear models, tree ensembles, and statistical time-series models.
6. **Quantify Forecast Uncertainty:** Construct empirical 90% prediction intervals using out-of-sample calibration residuals.
7. **Build an Interactive Dashboard:** Deliver a 7-page Streamlit application for forecasting, model comparison, peak alerts, and operational insights.

---

## 4. Literature Review and Background

Time-series forecasting has evolved from classical statistical methods to modern machine learning ensembles [2], [7].

- **Naïve & Moving Average Baselines:** Simple persistence and rolling-mean baselines establish minimum performance benchmarks for short-term demand [7].
- **Linear Regression:** Models linear relationships between lagged/temporal features and future demand, offering fast training and interpretability.
- **Random Forest:** Proposed by Breiman [3], Random Forest aggregates an ensemble of decorrelated decision trees trained on bootstrapped samples, reducing variance and capturing non-linear interactions.
- **Gradient Boosting:** Introduced by Friedman [4], Gradient Boosting builds trees sequentially, where each new tree fits the negative gradient (residual errors) of the loss function, often achieving strong accuracy on tabular time-series features.
- **ARIMA & SARIMA:** Box-Jenkins Autoregressive Integrated Moving Average (ARIMA) and Seasonal ARIMA (SARIMA) models [2] explicitly model autocorrelation and periodic seasonality in univariate series.
- **Prediction Intervals:** Conformal and residual-quantile methods [8] provide distribution-free, empirical uncertainty bounds around point predictions.

In FerryCast-AI, these established concepts are implemented using Scikit-learn [5] and Statsmodels [6] on a unified 15-minute ferry dataset.

---

## 5. Dataset Description

The dataset (`data/raw/Toronto Island Ferry Tickets.csv`) originates from City of Toronto Open Data [1] and covers **May 1, 2015, 13:30:00** to **December 21, 2025, 22:30:00**.

- **Original Observed Records:** `261,538` rows, `4` columns (`_id`, `Timestamp`, `Redemption Count`, `Sales Count`), `0` missing values, `0` duplicate timestamps.
- **Regularized Time-Series Dataset:** `373,189` uniform 15-minute intervals. The `111,651` unobserved intervals (`29.92%`)—occurring predominantly during overnight non-operating hours—were filled with `0`.

| Metric / Field | Description | Observed Value |
| :--- | :--- | :--- |
| **Time Span** | Start to end timestamp | `2015-05-01 13:30` to `2025-12-21 22:30` |
| **Observed Rows** | Raw transaction intervals | `261,538` |
| **Regularized Rows** | Continuous 15-min grid | `373,189` |
| **Sales Count (Observed)** | Mean / Median / Max | `49.60` / `13.0` / `7,229.0` |
| **Redemption Count (Observed)** | Mean / Median / Max | `48.89` / `11.0` / `7,216.0` |

*Table 1: Dataset Summary & Data Quality (`data/processed/quality_report.json`).*

---

## 6. Exploratory Data Analysis (EDA)

Exploratory analysis was conducted on `data/processed/cleaned_dataset.csv` and `data/processed/quality_report.json`.

![Figure 1: Historical Sales Count Trend](figures/fig01_historical_sales_trend.png)
*Figure 1: Monthly mean Sales Count from 2015 to 2025, showing strong annual summer peaks and winter troughs, as well as the 2020–2021 pandemic dip.*

![Figure 2: Historical Redemption Count Trend](figures/fig02_historical_redemption_trend.png)
*Figure 2: Monthly mean Redemption Count from 2015 to 2025, closely mirroring Sales Count seasonality.*

![Figure 3: Target Variable Distributions](figures/fig03_demand_distributions.png)
*Figure 3: Log10-transformed distributions of non-zero Sales Count and Redemption Count across 15-minute intervals, illustrating right-skewed demand with occasional high-volume surges.*

![Figure 4: Hourly and Day-of-Week Patterns](figures/fig04_hourly_daily_patterns.png)
*Figure 4: Average demand by hour of day (left) peaking between 10:00 and 17:00, and by day of week (right) showing elevated weekend leisure demand.*

![Figure 5: Observed vs Missing Intervals by Hour](figures/fig05_missing_intervals_by_hour.png)
*Figure 5: Distribution of observed versus missing 15-minute intervals by hour of day, confirming that missing intervals occur overwhelmingly during overnight hours (00:00–05:00).*

---

## 7. Data Preprocessing

The preprocessing pipeline (`src/data/data_loader.py`, `src/data/data_cleaning.py`, `src/data/data_validation.py`) executes the following steps:

1. **Data Loading & Schema Validation:** Reads the raw CSV and verifies required columns (`_id`, `Timestamp`, `Sales Count`, `Redemption Count`).
2. **Timestamp Conversion & Sorting:** Parses `Timestamp` to `datetime64` and sorts chronologically.
3. **15-Minute Regularization:** Reindexes onto a continuous `15min` grid and fills missing intervals with `0`.
4. **Chronological Data Splitting:**
   - **Training Set:** `Timestamp < 2024-01-01`
   - **Calibration Set:** `2024-01-01 <= Timestamp < 2025-01-01` (used for residual-based prediction intervals)
   - **Testing Set:** `Timestamp >= 2025-01-01` (held-out out-of-sample evaluation)

Chronological splitting is essential in time-series forecasting because random shuffling leaks future demand patterns into training, artificially inflating accuracy.

---

## 8. Feature Engineering

Implemented in `src/features/feature_engineering.py`, all features are computed strictly from past and current observations ($t, t-1, \dots$) to prevent future data leakage:

- **Lag Features:** $y_{t-1}$ (15 min), $y_{t-2}$ (30 min), $y_{t-4}$ (1 hr), and $y_{t-8}$ (2 hr) for both Sales Count and Redemption Count.
- **Rolling Window Statistics:** Rolling mean and rolling standard deviation over windows $w \in \{4, 8, 12\}$ intervals (1 hr, 2 hr, 3 hr):
  $$\mu_{t,w} = \frac{1}{w}\sum_{k=0}^{w-1} y_{t-k}, \quad \sigma_{t,w} = \sqrt{\frac{1}{w}\sum_{k=0}^{w-1}(y_{t-k} - \mu_{t,w})^2}$$
- **Temporal Features:** Hour of day, day of week, month, weekend indicator, and cyclical sine/cosine encodings of hour and day.

---

## 9. System Architecture and Methodology

```mermaid
flowchart LR
    A["Historical Dataset<br/>(2015–2025)"] --> B["Data Inspection &<br/>15-min Regularization"]
    B --> C["Feature Engineering<br/>(Lags, Rolling, Time)"]
    C --> D["Chronological Split<br/>(Train / Calibrate 2024 / Test 2025)"]
    D --> E["Model Training<br/>(7 Models × 2 Targets × 4 Horizons)"]
    E --> F["Model Evaluation &<br/>Best Model Selection"]
    F --> G["Forecasting Engine<br/>(src/forecasting/)"]
    D --> H["Residual Calibration<br/>(90% Prediction Intervals)"]
    H --> G
    G --> I["Streamlit Dashboard<br/>(7 Interactive Pages)"]
    I --> J["Peak Alerts &<br/>Operational Insights"]
```
*Figure 11 (Architecture): End-to-end FerryCast-AI pipeline from raw data ingestion to interactive decision support.*

---

## 10. Forecasting Models

FerryCast-AI implements seven models across two families:

- **Naïve Forecasting (`Naive`):** Predicts $\hat{y}_{t+h} = y_t$.
- **Moving Average (`MovingAverage`):** Predicts $\hat{y}_{t+h} = \frac{1}{w}\sum_{k=0}^{w-1} y_{t-k}$.
- **Linear Regression (`LinearRegression`):** Ordinary least squares regression on engineered lag, rolling, and temporal features.
- **Random Forest (`RandomForest`):** Ensemble of decision trees trained on bootstrapped samples [3].
- **Gradient Boosting (`GradientBoosting`):** Sequential additive tree ensemble minimizing squared error [4].
- **ARIMA(2,0,2):** Autoregressive Integrated Moving Average model [2], [6].
- **SARIMA(1,0,1)(1,0,0,96):** Seasonal ARIMA with daily 15-minute period $s = 96$ ($24 \times 4$).

*(Note: Prophet and XGBoost are not implemented in this project.)*

---

## 11. Multi-Horizon Forecasting

| Horizon Code | Lead Time | Steps Ahead ($15\text{ min/step}$) | Operational Use Case |
| :---: | :---: | :---: | :--- |
| **H1** | 15 minutes | 1 step | Immediate booth & gate staffing |
| **H2** | 30 minutes | 2 steps | Short-term queue lane opening |
| **H3** | 1 hour | 4 steps | Shift break & counter scheduling |
| **H4** | 2 hours | 8 steps | Near-term terminal capacity planning |

Forecasting error generally increases from H1 to H4 because uncertainty compounds over longer lead times.

---

## 12. Model Training and Experimental Setup

Each ML/baseline model is trained separately for each `(Target, Horizon)` pair (5 models $\times$ 2 targets $\times$ 4 horizons = 40 serialized `.joblib` artifacts in `models/trained/`). Models are trained on `< 2024-01-01`, calibrated on `2024`, and evaluated on `2025`.

---

## 13. Evaluation Metrics

Implemented in `src/evaluation/metrics.py`:

- **Mean Absolute Error (MAE):**
  $$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$
- **Root Mean Squared Error (RMSE):**
  $$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$
- **Weighted Absolute Percentage Error (WAPE):**
  $$\text{WAPE (\%)} = \frac{\sum_{i=1}^{n}|y_i - \hat{y}_i|}{\sum_{i=1}^{n}|y_i|} \times 100$$
- **Symmetric Mean Absolute Percentage Error (sMAPE):**
  $$\text{sMAPE (\%)} = \frac{100}{n}\sum_{i=1}^{n}\frac{2|y_i - \hat{y}_i|}{|y_i| + |\hat{y}_i| + \epsilon}$$
- **MAPE (Non-Zero):** Computed only on intervals where $y_i > 0$ to avoid division by zero.

Lower MAE, RMSE, WAPE, and sMAPE indicate better forecasting accuracy.

---

## 14. Experimental Results and Model Comparison

### Sales Count Out-of-Sample Performance (2025 Test Set)

| Horizon | Best Model | MAE | RMSE | WAPE (%) | Forecast Accuracy (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **H1 (15 min)** | Gradient Boosting | **12.85** | 49.21 | 29.04% | 70.96% |
| **H2 (30 min)** | Gradient Boosting | **13.08** | 49.46 | 29.57% | 70.43% |
| **H3 (1 hour)** | Gradient Boosting | **13.47** | 49.93 | 30.45% | 69.55% |
| **H4 (2 hours)** | Gradient Boosting | **14.33** | 50.86 | 32.38% | 67.62% |

*Table 2: Sales Count Out-of-Sample Performance (`models/evaluation_results/model_comparison.csv`).*

### Redemption Count Out-of-Sample Performance (2025 Test Set)

| Horizon | Best Model | MAE | RMSE | WAPE (%) | Forecast Accuracy (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **H1 (15 min)** | Random Forest | **12.80** | 49.98 | 28.70% | 71.30% |
| **H2 (30 min)** | Random Forest | **13.09** | 50.48 | 29.35% | 70.65% |
| **H3 (1 hour)** | Random Forest | **13.51** | 50.96 | 30.30% | 69.70% |
| **H4 (2 hours)** | Random Forest | **14.29** | 52.01 | 32.05% | 67.95% |

*Table 3: Redemption Count Out-of-Sample Performance (`models/evaluation_results/model_comparison.csv`).*

![Figure 6: Out-of-Sample MAE Comparison](figures/fig06_ml_mae_comparison.png)
*Figure 6: MAE comparison across all five models and four horizons on the 2025 test set. Tree ensembles (Gradient Boosting and Random Forest) consistently outperform Naive, Moving Average, and Linear Regression.*

![Figure 7: RMSE and WAPE Comparison](figures/fig07_ml_rmse_wape_comparison.png)
*Figure 7: RMSE and WAPE (%) across horizons for Sales Count, demonstrating graceful error growth from H1 to H4 for tree ensembles compared to sharp degradation in Naive and Linear Regression.*

---

## 15. Statistical Model Comparison

`ARIMA(2,0,2)` and `SARIMA(1,0,1)(1,0,0,96)` were evaluated on a controlled **14-day training / 7-day January 2025 testing window** (`models/evaluation_results/statistical_comparison.csv`).

| Target | Model | H1 MAE | H2 MAE | H3 MAE | H4 MAE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Sales Count** | ARIMA(2,0,2) | 4.82 | 5.09 | 5.28 | 5.74 |
| **Sales Count** | SARIMA(1,0,1)(1,0,0,96) | **4.36** | **4.71** | **4.93** | **5.29** |
| **Redemption Count** | ARIMA(2,0,2) | 5.14 | 5.82 | 5.89 | 6.22 |
| **Redemption Count** | SARIMA(1,0,1)(1,0,0,96) | **4.03** | **5.22** | **5.41** | **5.75** |

*Table 4: Statistical Models Performance on 7-Day January 2025 Window.*

![Figure 8: Statistical Model Comparison](figures/fig08_statistical_comparison.png)
*Figure 8: ARIMA vs. SARIMA MAE across horizons on the 7-day January 2025 window. SARIMA's daily seasonal component ($s=96$) consistently reduces error.*

> **Important Limitation:** Because statistical models were evaluated on a 7-day winter window (January 2025) rather than the full 2025 year, their MAE values cannot be directly compared to the full-year ML MAE values.

---

## 16. Prediction Intervals and Uncertainty Analysis

Using `src/evaluation/uncertainty.py`, calibration residuals $e_i = y_i - \hat{y}_i$ on the 2024 calibration set are used to compute empirical quantiles $q_{\text{low}}$ ($\alpha/2 = 0.05$) and $q_{\text{high}}$ ($1 - \alpha/2 = 0.95$) for a **90% intended coverage** level. Prediction bounds are $\text{clip}(\hat{y} + q_{\text{low}}, 0, \infty)$ and $\text{clip}(\hat{y} + q_{\text{high}}, 0, \infty)$.

| Target (Best Model) | H1 Coverage / Width | H2 Coverage / Width | H3 Coverage / Width | H4 Coverage / Width |
| :--- | :---: | :---: | :---: | :---: |
| **Sales (GradientBoosting)** | 89.57% / 44.70 | 89.54% / 45.90 | 89.56% / 46.93 | 89.42% / 51.94 |
| **Redemption (RandomForest)** | 88.91% / 43.80 | 88.96% / 44.50 | 88.67% / 45.94 | 88.81% / 50.26 |

*Table 5: 90% Prediction Interval Empirical Coverage and Mean Width (`models/evaluation_results/uncertainty_summary.csv`).*

![Figure 9: Uncertainty Coverage and Width](figures/fig09_uncertainty_coverage_width.png)
*Figure 9: Empirical coverage (%) remains close to the 90% target across all horizons, while mean interval width widens appropriately from H1 to H4.*

> **Note:** Empirical coverage is a measured historical test-period result, not a guarantee of future coverage.

---

## 17. Rolling-Origin Validation

To assess seasonal stability across 2025, `GradientBoosting` was evaluated using rolling-origin quarterly folds (`2025-Q1` through `2025-Q4`) in `models/evaluation_results/rolling_validation.csv`.

![Figure 10: Rolling-Origin Quarterly Validation](figures/fig10_rolling_validation_2025.png)
*Figure 10: Quarterly MAE across 2025-Q1 to 2025-Q4. Error is lowest in winter (Q1/Q4) when demand volume is low and highest in summer (Q3) during peak tourist season.*

---

## 18. Streamlit Dashboard and Implementation

The interactive dashboard (`app/Home.py` and `app/pages/`) provides seven specialized pages:

1. **Executive Overview (`01_Executive_Overview.py`):** KPIs, dataset summary, and best-model highlights.
2. **Historical Analytics (`02_Historical_Analytics.py`):** Interactive time-series plots and hourly/daily heatmaps.
3. **Demand Forecasting (`03_Demand_Forecasting.py`):** Multi-horizon forecasts with 90% prediction intervals.
4. **Model Comparison (`04_Model_Comparison.py`):** Side-by-side MAE, RMSE, WAPE, and sMAPE comparisons.
5. **Peak Demand Alerts (`05_Peak_Demand_Alerts.py`):** Percentile-based alert levels (Normal, Elevated, High, Critical).
6. **Uncertainty Analysis (`06_Uncertainty_Analysis.py`):** Coverage and interval width diagnostics.
7. **Operational Insights (`07_Operational_Insights.py`):** Staffing and queue-management recommendations.

| Home | Executive Overview | Historical Analytics | Demand Forecasting |
| :---: | :---: | :---: | :---: |
| ![Home](screenshots/01_home.png) | ![Executive Overview](screenshots/02_executive_overview.png) | ![Historical Analytics](screenshots/03_historical_analytics.png) | ![Demand Forecasting](screenshots/04_demand_forecasting.png) |

| Model Comparison | Peak Demand Alerts | Uncertainty Analysis | Operational Insights |
| :---: | :---: | :---: | :---: |
| ![Model Comparison](screenshots/05_model_comparison.png) | ![Peak Demand Alerts](screenshots/06_peak_demand_alerts.png) | ![Uncertainty Analysis](screenshots/07_uncertainty_analysis.png) | ![Operational Insights](screenshots/08_operational_insights.png) |

---

## 19. Technology Stack

Python 3.11+, Pandas, NumPy, Scikit-learn, Statsmodels, Streamlit, Plotly, Joblib, and Pytest (verified against `requirements.txt`).

---

## 20. Testing and Validation

Automated unit tests (`tests/`) verify data processing, feature engineering, forecasting, and metrics:
```powershell
python -m pytest -q
```
**Latest Result:** `6 passed in 4.45s` with `0` warnings.

---

## 21. Discussion

Tree-based ensembles (`GradientBoosting` for Sales Count, `RandomForest` for Redemption Count) consistently outperformed linear and heuristic baselines across all four horizons. Error increased gradually from H1 to H4, reflecting growing uncertainty over longer lead times. Residual-calibrated 90% prediction intervals provided well-calibrated uncertainty bounds (~88.7%–89.6% empirical coverage).

---

## 22. Limitations

- Historical dataset ends on **December 21, 2025**; no live transaction feed is integrated.
- No real-time vessel capacity or crew schedule integration; peak alerts use historical statistical percentiles.
- Prediction intervals are empirical historical estimates, not guaranteed bounds.
- `Prophet` and `XGBoost` are not implemented.

---

## 23. Future Scope

- Live ticketing API integration for continuous 15-minute inference.
- Automated retraining pipelines and drift monitoring.
- Integration of weather forecasts, holidays, and vessel capacity limits.

---

## 24. Conclusion

FerryCast-AI demonstrates a complete, leakage-free machine learning and statistical forecasting pipeline for short-term ferry ticket demand. By combining 15-minute regularization, lag/rolling/temporal features, multi-model benchmarking, empirical 90% prediction intervals, and a 7-page Streamlit dashboard, the system provides transparent and actionable operational foresight.

---

## 25. References

[1] City of Toronto Open Data, "Toronto Island Ferry Ticket Counts," Dataset (`Toronto Island Ferry Tickets.csv`), 2015–2025.  
[2] G. E. P. Box, G. M. Jenkins, G. C. Reinsel, and G. M. Ljung, *Time Series Analysis: Forecasting and Control*, 5th ed. Hoboken, NJ, USA: John Wiley & Sons, 2015.  
[3] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, Oct. 2001, doi: 10.1023/A:1010933404324.  
[4] J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *Annals of Statistics*, vol. 29, no. 5, pp. 1189–1232, Oct. 2001, doi: 10.1214/aos/1013203451.  
[5] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.  
[6] S. Seabold and J. Perktold, "Statsmodels: Econometric and statistical modeling with Python," in *Proc. 9th Python in Science Conf. (SciPy)*, 2010, pp. 92–96.  
[7] R. J. Hyndman and G. Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed. Melbourne, Australia: OTexts, 2021. [Online]. Available: https://otexts.com/fpp3/  
[8] V. Vovk, A. Gammerman, and G. Shafer, *Algorithmic Learning in a Random World*. New York, NY, USA: Springer, 2005.  

---

## 26. Appendices — Glossary of Technical Terms

- **MAE (Mean Absolute Error):** Average absolute difference between predicted and actual ticket counts.
- **RMSE (Root Mean Squared Error):** Square root of average squared errors; penalizes large errors more heavily than MAE.
- **WAPE (Weighted Absolute Percentage Error):** Total absolute error divided by total actual demand, expressed as a percentage.
- **Lag Feature:** A past observation from $k$ intervals earlier used as an input feature.
- **Rolling Average:** Mean of the most recent $w$ intervals, capturing short-term demand momentum.
- **Calibration:** Using held-out validation residuals (2024) to estimate prediction interval bounds.
- **Forecast Horizon:** How far into the future a prediction is made (H1 = 15 min, H2 = 30 min, H3 = 1 hr, H4 = 2 hr).
- **Prediction Interval:** A range (lower to upper bound) expected to contain the true future value with a specified probability (90%).
