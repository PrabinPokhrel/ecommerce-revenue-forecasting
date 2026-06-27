# E-commerce Revenue Forecasting and Anomaly Detection

**End-to-end revenue forecasting and anomaly detection pipeline using Prophet, ARIMA, Isolation Forest, and Power BI**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-yellow)](https://powerbi.microsoft.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status: Complete](https://img.shields.io/badge/Status-Complete-brightgreen)]()

> **Portfolio project for data analyst applications in Stockholm. Demonstrates end-to-end analytics pipeline from raw transactional data through time-series forecasting, anomaly detection, and interactive Power BI dashboard delivery. Built on the UCI Online Retail II dataset (805,549 transactions, UK e-commerce, 2009-2011).**

---

## Business Problem

An e-commerce company needs to predict the next 30 days of revenue and get automatically alerted when daily sales deviate significantly from expected patterns. The solution must handle seasonal patterns, weekly cycles, and sudden demand shocks without manual intervention.

---

## Key Results

| Metric | Value |
|---|---|
| Total transactions analysed | 805,549 |
| Daily revenue data points | 604 days |
| Average daily revenue | £29,376 |
| Peak daily revenue | £184,367 (Christmas peak, Dec 2011) |
| ARIMA forecast MAPE | 31.79% |
| Prophet forecast MAPE | 39.51% |
| Anomalies detected | 31 days (5.1% of trading days) |
| Revenue spikes flagged | 20 days |
| Revenue dips flagged | 11 days |
| Lowest dip | £4,886 (22 Dec 2010 - Christmas Eve half-day) |
| Avg spike revenue | £83,655 (3x normal daily revenue) |

---

## Power BI Dashboard

Three-page interactive dashboard built in Power BI Desktop, connected to processed CSV outputs from the Python pipeline.

### Page 1 - Revenue Overview

*Four KPI cards showing average daily revenue (£29.38K), peak daily revenue (£184.37K), total revenue (£17.74M), and anomalies detected (31). Below: daily revenue trend line (2009-2011) showing the Christmas 2011 peak, monthly revenue bar chart showing the seasonal pattern, and anomaly type donut chart (20 spikes at 64.52%, 11 dips at 35.48%).*

![Page 1 - Revenue Overview](dashboard/screenshots/page1_revenue_overview.png)

---

### Page 2 - 30-Day Forecast

*Two KPI cards showing average forecast revenue (£48.33K) and maximum upper bound (£74.21K). Main visual: 30-day revenue forecast line chart with 95% confidence interval bands showing forecast uncertainty. Annual summary table showing total forecast, upper 95%, and lower 95% by year. The wide confidence interval reflects genuine uncertainty in short-term retail revenue forecasting.*

![Page 2 - 30-Day Forecast](dashboard/screenshots/page2_forecast.png)

---

### Page 3 - Anomaly Log

*Three KPI cards: 31 total anomalies, £184.37K highest spike, £4.89K lowest dip. Full anomaly log table showing date, revenue, anomaly type, deviation from mean, and day-over-day change for each flagged day. Scatter plot showing anomaly distribution by date and revenue magnitude. Bar chart comparing average revenue for spike vs dip anomaly types.*

![Page 3 - Anomaly Log](dashboard/screenshots/page3_anomaly.png)

---

## Analytical Findings

**ARIMA outperformed Prophet (MAPE 31.79% vs 39.51%)** on this dataset - an honest and realistic outcome. The test window captured the truncated Christmas 2011 peak, which Prophet's additive seasonality overestimated. This result demonstrates the importance of model comparison rather than defaulting to newer methods.

**Sunday trading is consistently zero** throughout the dataset, confirmed by EDA. This retail closure pattern is correctly captured by both models as a weekly seasonal component.

**Spike revenue averages 3x normal daily revenue** (£83,655 vs £27,720). The 20 spike days are concentrated around November-December, consistent with Black Friday and Christmas shopping patterns in UK retail.

**The lowest dip (£4,886 on 22 Dec 2010)** reflects a Christmas Eve half-day trading pattern - a known retail anomaly that the Isolation Forest correctly flagged as a significant deviation from the seasonal mean.

**Isolation Forest with contamination=0.05** matched the visual inspection of the time series closely, detecting 31 anomaly days (5.1%) which aligns with the expected 5% contamination parameter.

---

## Pipeline Architecture

```
UCI Online Retail II Dataset (Excel, 1M+ rows)
           |
           v
    01_eda.ipynb
    - Data cleaning (remove cancellations, nulls, negative quantities)
    - Aggregate to daily revenue time series (604 data points)
    - Exploratory analysis (seasonality, weekly patterns, outliers)
           |
           v
    02_forecasting.ipynb
    - Prophet: additive seasonality, weekly and yearly components
    - ARIMA: auto-parameter selection via AIC minimisation
    - 30-day forecast with 95% confidence intervals
    - Model comparison (MAPE, MAE, RMSE)
           |
           v
    03_anomaly.ipynb
    - Isolation Forest (contamination=0.05, n_estimators=100)
    - Feature engineering: rolling mean, day-over-day change, day of week
    - Anomaly classification: spike vs dip
    - Output: anomaly log CSV
           |
           v
    Power BI Dashboard
    - Revenue Overview (KPIs, trend, seasonality, anomaly type)
    - 30-Day Forecast (forecast line, confidence interval, annual table)
    - Anomaly Log (full table, scatter plot, type comparison)
```

---

## Project Structure

```
ecommerce-revenue-forecasting/
├── data/
│   ├── daily_revenue.csv           # Aggregated daily revenue (604 days)
│   ├── forecast_output.csv         # Prophet and ARIMA forecasts with CI
│   └── anomaly_log.csv             # 31 detected anomaly days with metadata
├── notebooks/
│   ├── 01_eda.ipynb                # Data cleaning and exploratory analysis
│   ├── 02_forecasting.ipynb        # Prophet and ARIMA forecasting
│   └── 03_anomaly.ipynb            # Isolation Forest anomaly detection
├── src/
│   └── pipeline.py                 # Automated daily pipeline script
├── dashboard/
│   ├── revenue_forecast.pbix       # Power BI dashboard file
│   └── screenshots/
│       ├── page1_revenue_overview.png
│       ├── page2_forecast.png
│       └── page3_anomaly.png
├── requirements.txt
└── README.md
```

---

## How to Run

```bash
git clone https://github.com/PrabinPokhrel/ecommerce-revenue-forecasting.git
cd ecommerce-revenue-forecasting

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Download the UCI Online Retail II dataset from:
https://archive.ics.uci.edu/dataset/502/online+retail+ii

Place `online_retail_II.xlsx` in the `data/` folder, then run the notebooks in order:

```bash
jupyter notebook notebooks/01_eda.ipynb
jupyter notebook notebooks/02_forecasting.ipynb
jupyter notebook notebooks/03_anomaly.ipynb
```

Open `dashboard/revenue_forecast.pbix` in Power BI Desktop to view the dashboard.

---

## Tech Stack

- **Python:** pandas, numpy, Prophet, statsmodels, scikit-learn, matplotlib, seaborn, plotly
- **Forecasting:** Facebook Prophet, ARIMA (statsmodels)
- **Anomaly detection:** Isolation Forest (scikit-learn)
- **BI:** Power BI Desktop (3-page dashboard)
- **Dataset:** UCI Online Retail II (805,549 transactions, 2009-2011)

---

## Dataset

UCI Online Retail II Dataset - publicly available at:
https://archive.ics.uci.edu/dataset/502/online+retail+ii

Chen, D. (2019). Online Retail II. UCI Machine Learning Repository.

---

## Author

**Prabin Pokhrel**
MSc Microdata Analysis (Business Intelligence, EQF Level 7), Dalarna University, Sweden
BSc Statistics, Tribhuvan University, Nepal

[GitHub: PrabinPokhrel](https://github.com/PrabinPokhrel) | [LinkedIn](https://linkedin.com/in/prabinpokhrel) | prabinpokhrel261@gmail.com
