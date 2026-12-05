# FerryCast-AI

**Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System**

Developed for **Unified Mentor — Toronto Government Parks, Forestry & Recreation**.

- **Live Application:** https://ferrycast-ai-d9ukrbr6mdwwcem8apvch6.streamlit.app/
- **GitHub Repository:** https://github.com/vishwasbhattgaonkar1512-cmd/FerryCast-AI

---

## Overview

FerryCast-AI transforms historical Toronto Island ferry ticket data (`2015–2025`, 261,538 observed 15-minute intervals regularized onto 373,189 chronological intervals) into short-term operational forecasts across four horizons:
- **H1:** 15 minutes
- **H2:** 30 minutes
- **H3:** 1 hour
- **H4:** 2 hours

It forecasts both **Sales Count** and **Redemption Count** independently, quantifies prediction uncertainty using **90% residual-based prediction intervals**, detects statistical **peak-demand levels**, and provides **decision-support recommendations** via an interactive 7-page Streamlit dashboard.

---

## Project Structure

```text
FerryCast-AI/
├── app/
│   ├── Home.py
│   ├── components/
│   └── pages/
│       ├── 01_Executive_Overview.py
│       ├── 02_Historical_Analytics.py
│       ├── 03_Demand_Forecasting.py
│       ├── 04_Model_Comparison.py
│       ├── 05_Peak_Demand_Alerts.py
│       ├── 06_Uncertainty_Analysis.py
│       └── 07_Operational_Insights.py
├── config/config.yaml
├── data/
│   ├── raw/Toronto Island Ferry Tickets.csv
│   └── processed/
│       ├── cleaned_dataset.csv
│       └── quality_report.json
├── models/
│   ├── trained/
│   └── evaluation_results/
├── reports/
│   ├── data_quality_report.md
│   ├── model_evaluation_report.md
│   ├── executive_summary.md
│   └── research_paper.md
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── features/
│   ├── forecasting/
│   └── models/
├── tests/
├── app.py
├── requirements.txt
└── README.md
```

---

## Installation & Execution

1. **Create and activate a virtual environment (Windows):**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run preprocessing & validation:**
   ```bash
   python -m src.data.data_cleaning
   ```

4. **Train and evaluate models:**
   ```bash
   python -m src.models.model_trainer
   ```

5. **Run unit tests:**
   ```bash
   python -m pytest -q
   ```

6. **Launch the Streamlit dashboard:**
   ```bash
   python -m streamlit run app/Home.py
   ```
   *(or `python run_dashboard.py`)*

---

## Limitations

- **No real-time operational feed:** Forecasts use the latest available historical observation (through December 21, 2025) as the forecast origin.
- **No vessel capacity data:** Peak-demand alerts represent statistical percentiles from historical demand, not physical vessel capacity or safety limits.
- **No external covariates:** Weather, holidays, and special events are not included in the source CSV.

---

## Application Screenshots

### Application Home
![Home](reports/screenshots/01_home.png)

### Dashboard & Analytics
![Executive Overview](reports/screenshots/02_executive_overview.png)
![Historical Analytics](reports/screenshots/03_historical_analytics.png)

### Forecasting & Model Evaluation
![Demand Forecasting](reports/screenshots/04_demand_forecasting.png)
![Model Comparison](reports/screenshots/05_model_comparison.png)

### Decision Support & Uncertainty
![Peak Demand Alerts](reports/screenshots/06_peak_demand_alerts.png)
![Uncertainty Analysis](reports/screenshots/07_uncertainty_analysis.png)
![Operational Insights](reports/screenshots/08_operational_insights.png)
