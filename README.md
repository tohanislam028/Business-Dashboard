# Python in Business Analytics — Retail Analytics Dashboard

**Team:** Group Rupkotha  
**Department:** Dept. of Accounting, Daffodil International University  

An end-to-end, reproducible Python business analytics pipeline (`analytics_pipeline.py`) and interactive executive dashboard (`app.py`) modeled on an IEEE business analytics retail case study. All stochastic steps use `random_state=42` for full reproducibility.

---

## Project Overview

The project demonstrates a 5-stage CRISP-DM workflow (**Load → Clean → Model → Visualise → Business Decision**) applied to a 24-month synthetic retail transaction dataset (January 2023 – December 2024) covering 3,000 customer IDs (`0`–`2999`) and five product categories (`Electronics`, `Fashion`, `Grocery`, `Home`, `Beauty`).

The pipeline generates `data/simulated_transactions.csv` (17,061 transactions, \$2,046,928.41 total revenue, \$119.98 mean order value, and 45.39% Electronics revenue share) and feeds four analytical modules into a 5-tab Streamlit & Plotly web application.

---

## Research Questions

1. **Descriptive & Category Analytics:** How do seasonal cycles (November–December uplifts and June–July dips) and product category mix (high-ticket Electronics vs. high-volume Grocery) drive overall revenue and order volume?
2. **Short-Horizon Sales Forecasting:** On an 18-month training history (Jan 2023 – Jun 2024), how accurately do Seasonal Naïve ($\hat{y}_t = y_{t-12}$), Training Period Mean, Linear Trend, and Linear Trend + 11 Monthly Dummies forecast the July–December 2024 holdout window?
3. **RFM Customer Segmentation:** How effectively do log-transformed and standardized Recency, Frequency, and Monetary features separate active customers into actionable segments (`Champions`, `At-risk (high value)`, `Occasional`, `Lapsed (low value)`) via K-Means clustering ($K=4$)?
4. **Customer Churn Prediction:** Using pre-July 2024 behavioral features (`recency`, `tenure`, `frequency`, `total_spend`, `aov`, `num_categories`), how well do Logistic Regression and Random Forest classifiers predict H2 2024 churn, and how does threshold tuning trade off precision against recall?

---

## Project Structure

```text
business-analytics-dashboard/
├── .streamlit/
│   └── config.toml                # Light executive theme configuration
├── data/
│   └── simulated_transactions.csv # Generated 24-month transaction dataset
├── analytics_pipeline.py          # Core data simulation & ML/forecasting pipeline
├── app.py                         # Interactive 5-tab Streamlit & Plotly dashboard
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

---

## Installation

1. Create and activate a Python virtual environment (Python 3.10+ recommended):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Install required packages:

```powershell
pip install -r requirements.txt
```

---

## Running the Pipeline & Dashboard

### 1. Run the Standalone Analytics Pipeline (Optional)
Generates `data/simulated_transactions.csv` and prints summary metrics for forecasting, RFM segmentation, and churn modeling:

```powershell
python analytics_pipeline.py
```

### 2. Launch the Interactive Web Dashboard
```powershell
streamlit run app.py
```

Once started, open the local URL displayed in the terminal (typically `http://localhost:8501`) to explore all 5 dashboard tabs or upload your own transaction CSV (`customer_id, date, category, qty, revenue`).
