# FerryCast-AI — Executive Summary

**Prepared for:** Toronto Government Parks, Forestry & Recreation (Unified Mentor Project)  
**System:** Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System  

---

## 1. Business Problem

Toronto Island Park ferry operations rely on historical ticket reporting, which explains past ridership but lacks forward-looking visibility into:
1. Short-term ticket sales and redemptions (15 minutes to 2 hours ahead).
2. Upcoming demand spikes and terminal congestion.
3. Quantitative forecast uncertainty.
4. Data-driven decision support for staffing and departure readiness.

## 2. Proposed Solution

**FerryCast-AI** is an end-to-end machine learning forecasting and decision-support application built on 10+ years of 15-minute Toronto Island ferry ticket data (`2015–2025`, 261,538 observed intervals regularized onto 373,189 chronological intervals). It predicts both **Sales Count** and **Redemption Count** across four horizons (**15m, 30m, 1h, 2h**), provides **90% prediction intervals**, and classifies statistical **Peak Demand Alerts** (`Normal`, `Elevated`, `High`, `Critical`).

## 3. Key Forecasting Results (2025 Out-of-Sample Test)

- **Best Sales Model:** `GradientBoosting` — MAE of **12.85** tickets at 15 minutes (WAPE **29.04%**) and **14.33** tickets at 2 hours (WAPE **32.38%**), compared to `Naive` baseline MAE of `16.32` (15m) and `26.12` (2h).
- **Best Redemption Model:** `RandomForest` — MAE of **12.80** tickets at 15 minutes (WAPE **28.70%**) and **14.29** tickets at 2 hours (WAPE **32.05%**).
- **Uncertainty Calibration:** 90% residual-quantile prediction intervals achieved **88.67%–89.57%** empirical coverage on 2025 test data.

## 4. Operational Value & Limitations

- **Value:** Enables proactive terminal staffing, queue management, and departure readiness 15–120 minutes ahead.
- **Limitations:** Uses the latest available historical observation rather than a live ticketing feed; alerts represent statistical demand percentiles rather than physical vessel capacity limits; weather and event schedules are not yet included.
- **Recommendation:** Integrate live 15-minute ticket telemetry and vessel capacity thresholds in a future operational phase.
