<div align="center">

# ⛴️ FerryCast-AI

### Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System

**Data-driven 15-minute to 2-hour ticket sales and redemption forecasting for ferry operations.**

*Internship Project — Unified Mentor | Domain: Artificial Intelligence, Machine Learning & Time-Series Forecasting*

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Statsmodels](https://img.shields.io/badge/Statsmodels-0.14+-1f77b4?style=for-the-badge)](https://www.statsmodels.org/)

---

[![Launch Live App](https://img.shields.io/badge/🚀_Launch_Live_Application-Streamlit_Cloud-FF4B4B?style=for-the-badge)](https://ferrycast-ai-d9ukrbr6mdwwcem8apvch6.streamlit.app/)
[![Read Research Paper](https://img.shields.io/badge/📄_Read_Research_Paper-PDF-0A66C2?style=for-the-badge)](https://github.com/vishwasbhattgaonkar1512-cmd/FerryCast-AI/blob/main/reports/research_paper.pdf)
[![GitHub Repository](https://img.shields.io/badge/💻_GitHub_Repository-Source_Code-181717?style=for-the-badge&logo=github)](https://github.com/vishwasbhattgaonkar1512-cmd/FerryCast-AI)

</div>

---

## 📋 Table of Contents

- [Unified Mentor – Project Submission & Deliverables](#-unified-mentor--project-submission--deliverables)
- [Project Overview](#-project-overview)
- [Problem Statement](#-problem-statement)
- [Proposed Solution](#-proposed-solution)
- [Dataset Description](#-dataset-description)
- [Data Analysis and Preprocessing](#-data-analysis-and-preprocessing)
- [Feature Engineering](#-feature-engineering)
- [Machine Learning and Statistical Models](#-machine-learning-and-statistical-models)
- [Model Evaluation and Performance](#-model-evaluation-and-performance)
- [Forecast Uncertainty and Prediction Intervals](#-forecast-uncertainty-and-prediction-intervals)
- [Project Architecture](#-project-architecture)
- [Dashboard Features](#-dashboard-features)
- [Technology Stack](#-technology-stack)
- [Repository Structure](#-repository-structure)
- [Installation and Execution](#-installation-and-execution)
- [Testing and Validation](#-testing-and-validation)
- [Research Paper and Documentation](#-research-paper-and-documentation)
- [Limitations](#-limitations)
- [Future Enhancements](#-future-enhancements)
- [Author and Project Credits](#-author-and-project-credits)

---

## 🎓 Unified Mentor – Project Submission & Deliverables

| Submission Deliverable | Link |
| :--- | :--- |
| **GitHub Repository** | [View Source Code](https://github.com/vishwasbhattgaonkar1512-cmd/FerryCast-AI) |
| **Research Paper** | [View Research Paper](https://github.com/vishwasbhattgaonkar1512-cmd/FerryCast-AI/blob/main/reports/research_paper.pdf) |
| **Deployed Project** | [Launch Live Application](https://ferrycast-ai-d9ukrbr6mdwwcem8apvch6.streamlit.app/) |
| **Project Explanation Video** | `PENDING — Add actual video URL after uploading` |
| **Internship Experience & Feedback Video** | `PENDING — Add actual video URL after uploading` |

> **Official Project Links:**
> - **Live Streamlit Application:** https://ferrycast-ai-d9ukrbr6mdwwcem8apvch6.streamlit.app/
> - **GitHub Repository:** https://github.com/vishwasbhattgaonkar1512-cmd/FerryCast-AI
> - **Research Paper (PDF):** https://github.com/vishwasbhattgaonkar1512-cmd/FerryCast-AI/blob/main/reports/research_paper.pdf
> - **Executive Summary:** https://github.com/vishwasbhattgaonkar1512-cmd/FerryCast-AI/blob/main/reports/executive_summary.md

---

## 🌟 Project Overview

**FerryCast-AI** is an end-to-end machine learning forecasting and decision-support system built to predict short-term ferry ticket demand at 15-minute intervals. Using over a decade of historical ticket transaction records, the system forecasts two key operational metrics—**Sales Count** and **Redemption Count**—across four short-term horizons: **15 minutes (H1)**, **30 minutes (H2)**, **1 hour (H3)**, and **2 hours (H4)**.

Developed as part of the **Unified Mentor** internship program, FerryCast-AI combines rigorous time-series preprocessing, leakage-free feature engineering, multi-model benchmarking, empirical prediction intervals, and an interactive **7-page Streamlit dashboard** to help analysts and operations planners anticipate demand spikes and make data-driven staffing and scheduling decisions.

---

## ❓ Problem Statement

Ferry ticket demand fluctuates sharply by time of day, day of week, season, and weather-sensitive travel patterns. Without short-term visibility into upcoming ticket sales and boarding redemptions:

- **Unanticipated Demand Surges:** Sudden passenger spikes can cause long queues at ticket booths and boarding gates.
- **Resource Misallocation:** Over-staffing during quiet off-peak intervals wastes operational capacity, while under-staffing during peak windows degrades passenger experience.
- **Reactive Decision-Making:** Relying solely on static schedules or intuition makes it difficult to prepare for near-term load changes within the next 15 to 120 minutes.

Short-term, data-driven demand forecasting provides quantitative foresight so planners can proactively anticipate busy periods rather than reacting after congestion occurs.

---

## 💡 Proposed Solution

FerryCast-AI addresses short-term demand uncertainty through a structured machine learning pipeline and interactive decision-support interface:

- **Dual-Target Forecasting:** Models **Sales Count** (ticket purchasing load) and **Redemption Count** (boarding/gate load) independently.
- **Multi-Horizon Predictions:** Generates forecasts for **H1 (15 min)**, **H2 (30 min)**, **H3 (1 hr)**, and **H4 (2 hr)**.
- **Systematic Model Benchmarking:** Compares baseline heuristics (`Naive`, `MovingAverage`), linear models (`LinearRegression`), tree ensembles (`RandomForest`, `GradientBoosting`), and statistical time-series models (`ARIMA`, `SARIMA`).
- **Empirical Prediction Intervals:** Quantifies forecast uncertainty with calibrated 90% prediction intervals (lower and upper bounds) derived from out-of-sample calibration residuals.
- **Peak Demand Indicators & Operational Insights:** Classifies forecasted demand against historical percentile thresholds (75th, 90th, 95th, 99th) to surface actionable alerts and staffing/queue-management recommendations.

---

## 📊 Dataset Description

The project uses historical ferry ticket transaction data (`data/raw/Toronto Island Ferry Tickets.csv`) covering **May 1, 2015, to December 21, 2025**:

- **Original Observed Records:** `261,538` rows across `4` columns (`_id`, `Timestamp`, `Redemption Count`, `Sales Count`), with `0` missing values and `0` duplicate timestamps.
- **Regularized Time-Series Dataset:** `373,189` uniform 15-minute intervals after reindexing onto a continuous 15-minute grid (`111,651` missing intervals, or `29.92%`, primarily during overnight non-operating hours, filled with `0`).

| Column | Role | Description |
| :--- | :--- | :--- |
| `_id` | Identifier | Original record identifier from the raw transaction log |
| `Timestamp` | Temporal Index | Date and time of the 15-minute observation window |
| `Sales Count` | Target Variable 1 | Number of ferry tickets sold in the 15-minute interval (mean: `49.60`, max: `7,229`) |
| `Redemption Count` | Target Variable 2 | Number of ferry tickets redeemed/boarded in the 15-minute interval (mean: `48.89`, max: `7,216`) |

---

## 🔧 Data Analysis and Preprocessing

The preprocessing pipeline (`src/data/data_loader.py`, `src/data/data_cleaning.py`, `src/data/data_validation.py`) prepares the raw data for time-series modeling:

1. **Inspection & Quality Checks:** Validates schema, checks for null values, duplicate rows, and duplicate timestamps, and outputs `data/processed/quality_report.json` and `reports/data_quality_report.md`.
2. **Timestamp Conversion & Sorting:** Parses `Timestamp` to datetime and sorts chronologically.
3. **15-Minute Regularization:** Reindexes the series onto a continuous 15-minute grid from `2015-05-01 13:30:00` to `2025-12-21 22:30:00`, filling unobserved intervals with `0`.
4. **Chronological Data Splitting:**
   - **Training Set:** Before `January 1, 2024`
   - **Calibration Set:** Calendar year `2024` (used for empirical residual-based prediction intervals)
   - **Testing Set:** Calendar year `2025` (held-out out-of-sample evaluation)

> **Why Chronological Splitting?** Random shuffling leaks future demand patterns into training. Strict chronological splitting preserves temporal order and reflects real-world forecasting conditions.

---

## ⚙️ Feature Engineering

Implemented in `src/features/feature_engineering.py`, all features are computed strictly from past and current observations—without using future information—to prevent data leakage:

- **Lag Features:** Past values at lags `1` (15 min), `2` (30 min), `4` (1 hr), and `8` (2 hr) for both `Sales Count` and `Redemption Count`.
- **Rolling Window Statistics:** Rolling mean and rolling standard deviation over windows of `4` (1 hr), `8` (2 hr), and `12` (3 hr) intervals.
- **Temporal & Calendar Features:** Hour of day, day of week, month, weekend indicator, and cyclical encodings (`sin`/`cos` of hour and day) to capture daily and weekly seasonality.

---

## 🤖 Machine Learning and Statistical Models

FerryCast-AI evaluates seven implemented models separately for **Sales Count** and **Redemption Count** across all four forecasting horizons (`H1`–`H4`):

| Model | Category | Simple Explanation |
| :--- | :--- | :--- |
| **Naïve Forecasting** | Baseline | Uses the most recent observed value as the forecast |
| **Moving Average** | Baseline | Averages recent observations to estimate near-term demand |
| **Linear Regression** | Linear ML | Models linear relationships between engineered features and demand |
| **Random Forest** | Ensemble ML | Combines multiple decision trees to capture non-linear patterns |
| **Gradient Boosting** | Ensemble ML | Builds sequential decision trees that iteratively correct prior errors |
| **ARIMA** | Statistical | Autoregressive Integrated Moving Average time-series model |
| **SARIMA** | Statistical | ARIMA extended with seasonal autoregressive and moving-average components |

---

## 📈 Model Evaluation and Performance

Models are evaluated on the held-out **2025 test set** using **MAE** (Mean Absolute Error—the average absolute difference between predicted and actual ticket counts), **RMSE**, **WAPE (%)**, **sMAPE (%)**, and **MAPE** (computed on non-zero actuals to avoid division by zero).

### Best Model Selection (`models/evaluation_results/best_models.json`)

- **Sales Count (H1–H4):** **Gradient Boosting** (`MAE`: `12.85` at H1 to `14.33` at H4)
- **Redemption Count (H1–H4):** **Random Forest** (`MAE`: `12.80` at H1 to `14.29` at H4)

### Full Test-Set Performance Across Horizons (`models/evaluation_results/model_comparison.csv`)

#### Sales Count

| Horizon | Best Model | MAE | RMSE | WAPE (%) | Forecast Accuracy (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **H1 (15 min)** | Gradient Boosting | **12.85** | 49.21 | 29.04% | 70.96% |
| **H2 (30 min)** | Gradient Boosting | **13.08** | 49.46 | 29.57% | 70.43% |
| **H3 (1 hour)** | Gradient Boosting | **13.47** | 49.93 | 30.45% | 69.55% |
| **H4 (2 hours)** | Gradient Boosting | **14.33** | 50.86 | 32.38% | 67.62% |

#### Redemption Count

| Horizon | Best Model | MAE | RMSE | WAPE (%) | Forecast Accuracy (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **H1 (15 min)** | Random Forest | **12.80** | 49.98 | 28.70% | 71.30% |
| **H2 (30 min)** | Random Forest | **13.09** | 50.48 | 29.35% | 70.65% |
| **H3 (1 hour)** | Random Forest | **13.51** | 50.96 | 30.30% | 69.70% |
| **H4 (2 hours)** | Random Forest | **14.29** | 52.01 | 32.05% | 67.95% |

> **Statistical Models Note:** `ARIMA` and `SARIMA` were benchmarked on a 14-day training / 7-day test window (`models/evaluation_results/statistical_comparison.csv`) due to computational cost on 373k+ intervals, where `SARIMA` outperformed `ARIMA` on short-window MAE (`4.36` vs `4.82` at H1 for Sales Count).

---

## 🎯 Forecast Uncertainty and Prediction Intervals

Point forecasts alone do not convey operational risk. FerryCast-AI implements **historical residual-based calibration** (`src/evaluation/uncertainty.py`) using the **2024 calibration set** to construct **90% intended empirical prediction intervals** (lower and upper bounds):

- **Sales Count (Gradient Boosting):** Observed 2025 test-period empirical coverage of **89.42%–89.57%** across H1–H4.
- **Redemption Count (Random Forest):** Observed 2025 test-period empirical coverage of **88.67%–88.96%** across H1–H4.

> **Important:** These values represent observed historical test-period coverage, not a mathematical guarantee of future coverage under unseen demand regimes.

---

## 🏗️ Project Architecture

```mermaid
flowchart LR
    A["Historical Dataset<br/>(2015–2025)"] --> B["Data Preprocessing<br/>(15-min Regularization)"]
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

---

## 🖥️ Dashboard Features

The Streamlit application (`app/Home.py` and `app/pages/`) provides **7 interactive pages** for exploration, forecasting, and decision support:

1. **Executive Overview (`01_Executive_Overview.py`):** High-level KPIs, dataset summary, best-performing models, and quick operational status.
2. **Historical Analytics (`02_Historical_Analytics.py`):** Interactive time-series exploration, hourly/daily/monthly demand heatmaps, and long-term trends.
3. **Demand Forecasting (`03_Demand_Forecasting.py`):** Interactive 15-min to 2-hour forecasts for Sales and Redemption Counts with 90% prediction intervals.
4. **Model Comparison (`04_Model_Comparison.py`):** Side-by-side comparison of all models across horizons using MAE, RMSE, WAPE, and sMAPE.
5. **Peak Demand Alerts (`05_Peak_Demand_Alerts.py`):** Threshold-based alert classification (Normal, Elevated, High, Critical) using historical demand percentiles.
6. **Uncertainty Analysis (`06_Uncertainty_Analysis.py`):** Empirical coverage analysis, interval widths, and residual distributions across horizons.
7. **Operational Insights (`07_Operational_Insights.py`):** Actionable staffing, ticket-booth, and boarding-gate recommendations aligned with forecasted demand levels.

### Dashboard Screenshot Gallery

| Home Page | Executive Overview |
| :---: | :---: |
| <img src="reports/screenshots/01_home.png" width="420" alt="Home Page"/> | <img src="reports/screenshots/02_executive_overview.png" width="420" alt="Executive Overview"/> |

| Historical Analytics | Demand Forecasting |
| :---: | :---: |
| <img src="reports/screenshots/03_historical_analytics.png" width="420" alt="Historical Analytics"/> | <img src="reports/screenshots/04_demand_forecasting.png" width="420" alt="Demand Forecasting"/> |

| Model Comparison | Peak Demand Alerts |
| :---: | :---: |
| <img src="reports/screenshots/05_model_comparison.png" width="420" alt="Model Comparison"/> | <img src="reports/screenshots/06_peak_demand_alerts.png" width="420" alt="Peak Demand Alerts"/> |

| Uncertainty Analysis | Operational Insights |
| :---: | :---: |
| <img src="reports/screenshots/07_uncertainty_analysis.png" width="420" alt="Uncertainty Analysis"/> | <img src="reports/screenshots/08_operational_insights.png" width="420" alt="Operational Insights"/> |

---

## 🛠️ Technology Stack

| Technology | Purpose |
| :--- | :--- |
| **Python 3.11+** | Core programming language |
| **Pandas & NumPy** | Data manipulation, 15-minute regularization, and numerical computing |
| **Scikit-learn** | Machine learning models (`LinearRegression`, `RandomForest`, `GradientBoosting`) |
| **Statsmodels** | Statistical time-series modeling (`ARIMA`, `SARIMA`) |
| **Streamlit** | Interactive 7-page web dashboard |
| **Plotly** | Interactive charts, heatmaps, and forecast visualizations |
| **Joblib** | Serialization and loading of trained model artifacts |
| **Pytest** | Automated unit testing |

---

## 📁 Repository Structure

```text
FerryCast-AI/
├── app/                          # Streamlit web application
│   ├── Home.py                   # Main dashboard entry point
│   ├── components/               # Reusable UI components (charts, metric cards, sidebar)
│   └── pages/                    # 7 interactive dashboard pages
├── config/
│   └── config.yaml               # Project paths, horizons, lag/rolling settings, alert thresholds
├── data/
│   ├── raw/                      # Original ferry ticket transaction CSV
│   └── processed/                # Cleaned 15-min dataset & quality_report.json
├── models/
│   ├── trained/                  # Serialized .joblib models (5 models × 2 targets × 4 horizons)
│   └── evaluation_results/       # model_comparison.csv, best_models.json, uncertainty_summary.csv, etc.
├── notebooks/                    # Exploratory and experimental notebooks
├── reports/
│   ├── research_paper.pdf        # Complete research paper (PDF)
│   ├── research_paper.md         # Research paper Markdown source
│   ├── executive_summary.md      # Executive summary
│   ├── references.md             # Bibliography and references
│   ├── figure_sources.md         # Figure source documentation
│   └── screenshots/              # Dashboard screenshots (01_home.png – 08_operational_insights.png)
├── src/
│   ├── data/                     # Data loading, cleaning, and validation
│   ├── features/                 # Lag, rolling, and temporal feature engineering
│   ├── models/                   # Baseline, ML, statistical models, trainer, predictor
│   ├── evaluation/               # Metrics, uncertainty intervals, rolling validation
│   └── forecasting/              # Forecast engine, peak detection, recommendations
├── tests/                        # Unit tests (data processing, features, forecasting, metrics)
├── requirements.txt              # Python dependencies
└── run_dashboard.py              # Convenience launcher script
```

---

## 🚀 Installation and Execution

### Windows Setup Instructions

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/vishwasbhattgaonkar1512-cmd/FerryCast-AI.git
   cd FerryCast-AI
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit dashboard:**
   ```powershell
   streamlit run app/Home.py
   ```
   *(Alternatively, run `python run_dashboard.py`.)*

---

## 🧪 Testing and Validation

Unit tests cover data processing, feature engineering, forecasting, and evaluation metrics (`tests/`):

```powershell
python -m pytest -q
```

**Verified Result:** `6 passed in 4.45s` with `0` warnings.

In addition to unit tests, model generalization was validated using:
- **Chronological Holdout Testing (2025):** Out-of-sample evaluation across all 4 horizons.
- **Rolling-Origin Quarterly Validation (`models/evaluation_results/rolling_validation.csv`):** Evaluated across `2025-Q1`, `2025-Q2`, `2025-Q3`, and `2025-Q4` to assess seasonal stability.

---

## 📄 Research Paper & Technical Documentation

The complete **FerryCast-AI** research paper documents the full methodology, exploratory data analysis with 10 analytical figures, leakage-free feature engineering, 7-model benchmarking, 90% empirical prediction intervals, rolling-origin quarterly validation, and 7-page Streamlit dashboard:

- 📘 **[Read the Complete Research Paper (PDF)](https://github.com/vishwasbhattgaonkar1512-cmd/FerryCast-AI/blob/main/reports/research_paper.pdf)**
- 📄 **[Read the Research Paper Source (Markdown)](https://github.com/vishwasbhattgaonkar1512-cmd/FerryCast-AI/blob/main/reports/research_paper.md)**
- 📝 **[Read the Executive Summary](https://github.com/vishwasbhattgaonkar1512-cmd/FerryCast-AI/blob/main/reports/executive_summary.md)**
- 📚 [References](reports/references.md) • 🖼️ [Figure Sources](reports/figure_sources.md)

---

## ⚠️ Limitations

- **Historical Cutoff:** The dataset ends on **December 21, 2025**; the system does not currently ingest live, real-time ferry transaction streams.
- **No Vessel Capacity Integration:** Peak demand alerts are based on historical statistical percentiles, not real-time vessel capacity or crew schedules.
- **Empirical Uncertainty:** Prediction intervals reflect historical 2024–2025 residual distributions and are estimates rather than guaranteed bounds.
- **Model Scope:** `Prophet` and `XGBoost` are not implemented in the current codebase.

---

## 🔮 Future Enhancements

- **Live Data Integration:** Connect to real-time ticketing APIs for continuous 15-minute inference.
- **Automated Retraining Pipelines:** Scheduled model retraining and drift monitoring.
- **Vessel Capacity & Weather Integration:** Incorporate vessel capacity limits, holidays, and weather forecasts as exogenous features.
- **Additional Models:** Benchmark `XGBoost`, `LightGBM`, and deep learning sequence models.

---

## 👨‍💻 Author and Project Credits

- **Developed by:** Vishwas Bhattgaonkar
- **Academic Background:** B.E. Computer Science and Engineering – Artificial Intelligence and Machine Learning
- **Internship Organization:** Unified Mentor
- **Project:** FerryCast-AI
- **GitHub:** [@vishwasbhattgaonkar1512-cmd](https://github.com/vishwasbhattgaonkar1512-cmd)

---

<div align="center">

**FerryCast-AI** — *Turning historical ferry ticket data into actionable short-term operational foresight.*

[🚀 Live Dashboard](https://ferrycast-ai-d9ukrbr6mdwwcem8apvch6.streamlit.app/) • [💻 GitHub Repository](https://github.com/vishwasbhattgaonkar1512-cmd/FerryCast-AI) • [📄 Research Paper (PDF)](https://github.com/vishwasbhattgaonkar1512-cmd/FerryCast-AI/blob/main/reports/research_paper.pdf)

</div>
