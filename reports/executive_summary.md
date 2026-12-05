# Executive Summary
## FerryCast-AI: Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System

**Prepared for:** Toronto Government Parks, Forestry & Recreation  
**Project:** Unified Mentor Internship  
**Domain:** Artificial Intelligence, Machine Learning & Predictive Analytics

---

### 1. Project Overview

FerryCast-AI is a short-term ferry ticket demand forecasting and predictive decision support system developed to help ferry operations teams anticipate passenger demand and make better-informed operational decisions.

The system analyzes historical Toronto Island Ferry ticket records and forecasts both **Sales Count** and **Redemption Count** across four short-term forecasting horizons: 15 minutes, 30 minutes, 1 hour, and 2 hours.

Its purpose is to provide earlier visibility into potential demand fluctuations, helping operational teams prepare for changing passenger volumes, coordinate staff readiness, and monitor periods of elevated demand.

---

### 2. Business Problem

Ferry operations must respond to changing passenger demand while maintaining efficient service and safe terminal operations.

Without reliable short-term demand estimates, operational teams may face challenges such as:

- Limited advance visibility into passenger demand.
- Difficulty anticipating sudden increases in ticket activity.
- Challenges in coordinating staff and operational readiness.
- Limited quantitative support for short-term planning decisions.

FerryCast-AI addresses this problem by converting historical ticket activity into short-term forecasts and interpretable operational insights.

---

### 3. Proposed Solution

The project implements an end-to-end forecasting workflow consisting of:

1. **Data Preparation:** Cleaning, chronological sorting, timestamp processing, and regularization of historical 15-minute ticket records.
2. **Feature Engineering:** Generating lag features, rolling statistics, and time-based variables to capture temporal demand patterns.
3. **Predictive Modelling:** Evaluating baseline and machine learning models for both ticket sales and redemptions.
4. **Forecast Generation:** Producing predictions across four short-term horizons.
5. **Uncertainty Estimation:** Providing empirical 90% prediction intervals based on historical model errors.
6. **Decision Support:** Translating predicted demand levels into statistical alerts and operational recommendations.

---

### 4. Key Technical Results

The developed system includes:

| Project Component | Implementation |
|---|---|
| Historical observations | 261,538 observed 15-minute intervals |
| Data coverage | May 1, 2015 – December 21, 2025 |
| Forecast targets | Sales Count and Redemption Count |
| Forecast horizons | 15 minutes, 30 minutes, 1 hour, 2 hours |
| ML and baseline models | Naïve, Moving Average, Linear Regression, Random Forest, Gradient Boosting |
| Statistical models | ARIMA and SARIMA |
| Model artifacts | 40 trained ML and baseline model artifacts |
| Prediction uncertainty | Empirically calibrated 90% prediction intervals |
| Dashboard | Seven interactive analytical and decision-support pages |

The model evaluation identifies Gradient Boosting as the best-performing model by MAE for Sales Count and Random Forest for Redemption Count across the evaluated horizons.

On the full-year 2025 machine learning evaluation, the selected models achieved the following MAE ranges:

- **Sales Count:** 12.85–14.33 tickets.
- **Redemption Count:** 12.80–14.29 tickets.

The empirical coverage of the selected models' nominal 90% prediction intervals was approximately 89% on the 2025 evaluation data.

ARIMA and SARIMA were also evaluated separately on a shorter January 2025 test window. Their results are reported independently because their evaluation period differs from the machine learning comparison.

---

### 5. Dashboard & Decision-Support Capabilities

FerryCast-AI provides an interactive Streamlit dashboard with seven functional sections:

- **Executive Overview:** Historical KPIs and forecast summary.
- **Historical Analytics:** Temporal, daily, monthly, and seasonal demand patterns.
- **Demand Forecasting:** Interactive predictions for both targets and all four horizons.
- **Model Comparison:** Performance comparison using MAE, RMSE, WAPE, and other metrics.
- **Peak Demand Alerts:** Identification of statistically elevated demand.
- **Uncertainty Analysis:** Prediction interval coverage, width, and residual behaviour.
- **Operational Insights:** Forecast-based recommendations for operational preparedness.

---

### 6. Operational Value

The system is designed to support operational teams through:

- Improved short-term visibility into ticket demand.
- Earlier identification of potential demand increases.
- Better-informed staff and terminal readiness discussions.
- Quantitative support for short-term operational planning.
- Greater transparency through model comparison and uncertainty estimates.

These outputs are decision-support recommendations. They do not automatically control ferry scheduling or replace operational judgement.

---

### 7. Limitations & Future Scope

The current implementation uses historical ticket records available through **December 21, 2025**. It does not currently consume a live operational data feed.

Other limitations include:

- No direct integration with real-time vessel capacity or terminal occupancy.
- No external weather, holiday, event, or disruption data integration.
- Prediction intervals represent empirical historical error ranges and are not guaranteed confidence bounds.
- Forecast quality may vary during unusual events or significant changes in demand patterns.
- Prophet was not included in the final implemented model evaluation.

Future development can focus on real-time data integration, weather and event-based features, vessel capacity integration, broader rolling validation, and automated model monitoring.

---

### 8. Conclusion

FerryCast-AI demonstrates how historical transportation ticket data can be transformed into a practical short-term forecasting and decision-support application.

By combining time-series feature engineering, machine learning, statistical forecasting, uncertainty estimation, and an interactive dashboard, the project provides a structured approach to anticipating ferry ticket demand.

The system establishes a reproducible, transparent foundation for short-term operational decision support in Toronto Island Park ferry services.
