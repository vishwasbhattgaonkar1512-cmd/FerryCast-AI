# FerryCast-AI — Figure and Table Sources

| Item | Description | Source File / Script |
| :--- | :--- | :--- |
| **Figure 1** | Historical Sales Count Trend (Monthly Mean, 2015–2025) | `data/processed/cleaned_dataset.csv` (`reports/figures/fig01_historical_sales_trend.png`) |
| **Figure 2** | Historical Redemption Count Trend (Monthly Mean, 2015–2025) | `data/processed/cleaned_dataset.csv` (`reports/figures/fig02_historical_redemption_trend.png`) |
| **Figure 3** | Target Variable Distributions Across Non-Zero 15-Min Intervals | `data/processed/cleaned_dataset.csv` (`reports/figures/fig03_demand_distributions.png`) |
| **Figure 4** | Temporal Demand Patterns (Hourly and Day-of-Week Profiles) | `data/processed/cleaned_dataset.csv` (`reports/figures/fig04_hourly_daily_patterns.png`) |
| **Figure 5** | Observed vs. Missing 15-Minute Intervals by Hour of Day | `data/processed/quality_report.json` (`reports/figures/fig05_missing_intervals_by_hour.png`) |
| **Figure 6** | Out-of-Sample MAE Comparison Across Models and Horizons (2025 Test Set) | `models/evaluation_results/model_comparison.csv` (`reports/figures/fig06_ml_mae_comparison.png`) |
| **Figure 7** | RMSE and WAPE (%) Comparison Across Horizons (Sales Count, 2025 Test Set) | `models/evaluation_results/model_comparison.csv` (`reports/figures/fig07_ml_rmse_wape_comparison.png`) |
| **Figure 8** | Statistical Model Comparison (ARIMA vs. SARIMA, 14d Train / 7d Jan 2025 Test) | `models/evaluation_results/statistical_comparison.csv` (`reports/figures/fig08_statistical_comparison.png`) |
| **Figure 9** | 90% Prediction Interval Coverage and Width Across Horizons (2025 Test Set) | `models/evaluation_results/uncertainty_summary.csv` (`reports/figures/fig09_uncertainty_coverage_width.png`) |
| **Figure 10** | Rolling-Origin Quarterly Validation Across 2025 (Q1–Q4) | `models/evaluation_results/rolling_validation.csv` (`reports/figures/fig10_rolling_validation_2025.png`) |
| **Figures 11–18** | Interactive Streamlit Dashboard Screenshots (Home + 7 Pages) | `reports/screenshots/01_home.png` – `08_operational_insights.png` |
| **Table 1** | Dataset Summary & Data Quality | `data/processed/quality_report.json` |
| **Table 2** | Sales Count Out-of-Sample Performance (2025 Test Set) | `models/evaluation_results/model_comparison.csv` |
| **Table 3** | Redemption Count Out-of-Sample Performance (2025 Test Set) | `models/evaluation_results/model_comparison.csv` |
| **Table 4** | Statistical Models (ARIMA/SARIMA, 7-Day Jan 2025 Window) | `models/evaluation_results/statistical_comparison.csv` |
| **Table 5** | 90% Prediction Interval Empirical Coverage (2025 Test Set) | `models/evaluation_results/uncertainty_summary.csv` |
| **Table 6** | Rolling-Origin Quarterly Validation (2025 Q1–Q4, GradientBoosting) | `models/evaluation_results/rolling_validation.csv` |
