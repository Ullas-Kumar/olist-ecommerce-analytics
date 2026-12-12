# Olist E-Commerce Analytics

**▶ Live app:** _add your Streamlit Cloud link here after deploying_

End-to-end analysis of ~100,000 orders from Olist, a Brazilian online marketplace: SQL data modelling,
exploratory analysis, customer segmentation, a **leakage-free late-delivery prediction model** with SHAP
explanations, weekly demand forecasting, and a 3-page Streamlit app.

**Stack:** Python · SQL (SQLite) · pandas · scikit-learn · XGBoost · SHAP · statsmodels · Prophet · Streamlit · Plotly

---

## The business problem

Olist connects small sellers with customers across Brazil. Two numbers frame the whole project:

- **97% of customers order only once.** The first order is usually the only chance to win a customer.
- **Late deliveries destroy that chance:** 54% of late orders get a 1-star review, vs 7% of on-time orders.

So the questions are: where and when do deliveries go wrong, which customers matter most, can we **flag risky
orders at checkout**, and how much demand should operations plan for?

## Key findings

| # | Finding |
|---|---|
| 1 | **Joining raw tables inflates revenue by 27%** (R$20.3M vs R$16.0M). Items and payments are both 1-to-many per order; the fix is an order-level view (`sql/00_views.sql`) that every analysis reads from. |
| 2 | **Lateness spikes after demand peaks:** 6.8% of orders are late overall, but 12% in Nov 2017 (Black Friday), 14% in Feb 2018 and 19% in Mar 2018. |
| 3 | **Lateness wrecks reviews:** 54% of late orders get 1 star (vs 7% on time); only 17% get 5 stars (vs 62%). |
| 4 | **The promise matters as much as the distance.** Far-north states wait ~29 days but are rarely late (promises padded to 45+ days); north-eastern AL (21% late) and MA (17%) get promises too tight for their real delivery times. |
| 5 | **Big one-time spenders carry the business:** 29% of customers bring in 57% of revenue. Loyal repeat buyers are only 3% of customers. |

<p>
<img src="images/03_late_rate_by_month.png" width="49%" alt="Late rate by month">
<img src="images/04_reviews_late_vs_ontime.png" width="49%" alt="Reviews: late vs on time">
<img src="images/05_delivery_vs_promise_by_state.png" width="49%" alt="Delivery vs promise by state">
<img src="images/11_segments_customers_vs_revenue.png" width="49%" alt="Segments: customers vs revenue">
</p>

## Late-delivery model (the core ML piece)

**Target:** an order is late when it's delivered on a later date than the estimated date (6.8% of delivered orders).

**No leakage:** the model uses only what is known when the order is placed: seller–customer distance, promised
window, *promise slack* (promised days minus the typical delivery time to that state), price, freight,
weight, volume, category, states, and the **seller's late rate on orders delivered before this purchase**
(computed with `pd.merge_asof`, verified in the notebook). Approval, carrier and delivery dates are never used.

**Split by time:** train on Feb–Dec 2017, tune on a validation period inside 2017, test **once** on Jan–Aug 2018.

| Model (test: 2018) | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Always "on time" | 0.077 | 0.500 | – | 0.00 | 0.00 |
| Logistic regression (baseline) | 0.133 | 0.663 | 0.095 | 0.873 | 0.171 |
| **XGBoost** | **0.138** | **0.679** | 0.104 | 0.816 | **0.184** |

- **Operating point:** flagging the riskiest **20%** of orders catches **41% of late deliveries**, at 2x the base precision.
- **Top 5 drivers (SHAP):** typical delivery time to the customer's state, promise slack, the seller's past late
  rate, the customer's state, and freight cost.
- **Honest limits:** the gain over the baseline is modest, and it does not hold on calmer test periods
  (Apr/Jun 2018 onward), because lateness is driven mostly by external events (strikes, capacity crunches).
  A feature that SHAP showed was learned backwards was removed after review; that decision came after seeing
  test results, so the scores are slightly optimistic. Both are documented in notebook 04.

<p>
<img src="images/14_shap_summary.png" width="49%" alt="SHAP summary">
<img src="images/13_precision_recall.png" width="49%" alt="Precision-recall curves">
</p>

## Forecasting weekly orders

Incomplete weeks at both ends are trimmed (the 2016 launch period and the extract cut-off after mid-August 2018), leaving 85
full weeks. The last 12 weeks are held out.

| Model | MAPE |
|---|---|
| **ARIMA(1,1,1)** | **16.7%** |
| 4-week average (best baseline) | 21.4% |
| Prophet | 34.3% |
| Same week last year | 40.5% |

ARIMA beats the baseline. Prophet extends 2017's launch-phase growth into a flat 2018. The holdout starts during a
sharp drop in mid-May 2018 (around Brazil's truckers' strike), which no model could anticipate.

![forecast](images/17_forecast_holdout.png)

## The app

| Page | What it does |
|---|---|
| 📊 KPI overview | Orders, revenue, late rate and reviews over a chosen period; late rate by state |
| 👥 Customer segments | Look up any customer's RFM segment and recommended action, or try a what-if customer |
| 🚚 Late-delivery risk | Enter an order's details → risk score, percentile vs 2018 orders, flag/no-flag, and the SHAP reasons |

The app loads saved models (`models/*.joblib`) and small aggregated files (`app/data/`). It never retrains.

## Architecture

```mermaid
flowchart LR
    A[9 Olist CSVs<br>data/] -->|src/db.py| B[(SQLite<br>olist.db)]
    B -->|sql/00_views.sql| C[orders_clean<br>1 row per order]
    C -->|sql/01-10| N1[01 SQL]
    C --> N2[02 EDA]
    C --> N3[03 RFM + cohorts]
    C -->|src/features.py<br>src/train.py| N4[04 Late-delivery model]
    C --> N5[05 Forecasting]
    N3 --> M[models/*.joblib]
    N4 --> M
    M --> APP[Streamlit app]
    B -->|scripts/build_app_data.py| D[app/data/] --> APP
```

```
├── app/            streamlit_app.py, app requirements, small data files for the app
├── data/           raw CSVs + olist.db (not committed)
├── images/         charts used in this README
├── models/         rfm_kmeans.joblib, late_delivery_xgb.joblib
├── notebooks/      01 SQL · 02 EDA · 03 RFM · 04 late-delivery model · 05 forecasting
├── scripts/        download_data.py, build_app_data.py
├── sql/            00_views.sql + one file per business question
└── src/            db.py (database), features.py (leakage-free features), train.py (models + metrics)
```

## How to run it

```powershell
git clone https://github.com/<your-username>/olist-ecommerce-analytics.git
cd olist-ecommerce-analytics
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 1. get the data: download the zip from Kaggle into data/ (or use a Kaggle API token)
python scripts/download_data.py

# 2. build the database, then run notebooks 01 → 05 in order
python -m src.db

# 3. refresh the app's data files and start the app
python scripts/build_app_data.py
streamlit run app/streamlit_app.py
```

## What I'd do next

- Add external signals to the late-delivery model (carrier capacity, holiday and strike calendars) and retrain monthly on a rolling window.
- Choose the flagging threshold from the cost of a late order vs the cost of an intervention.
- Evaluate the forecast with rolling-origin backtests instead of a single holdout.
- Test a "second-order" campaign for big one-time spenders and measure the uplift.

## Data and credit

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce),
published by Olist on Kaggle under **CC BY-NC-SA 4.0**. The raw data is not included in this repository;
download it from Kaggle. The aggregated files in `app/data/` are derived from it under the same licence.
