"""Export the small files the Streamlit app reads (app/data/).

The raw Olist CSVs are not committed (licence + size), so the deployed app runs on
these aggregated tables plus the saved models in models/.

Run after notebooks 01-04:  python scripts/build_app_data.py
"""
from pathlib import Path
import json
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd

from src import features as F
from src.db import query

OUT = ROOT / "app" / "data"
OUT.mkdir(parents=True, exist_ok=True)

# ---- page 1: KPIs --------------------------------------------------------------
monthly = query("""
    SELECT purchase_month AS month,
           COUNT(*)                                                    AS orders,
           SUM(CASE WHEN order_status NOT IN ('canceled','unavailable')
                    THEN items_value + freight_value END)              AS revenue,
           AVG(CASE WHEN order_status = 'delivered' THEN is_late END)  AS late_rate,
           AVG(review_score)                                           AS avg_review
    FROM orders_clean
    WHERE purchase_month BETWEEN '2017-01' AND '2018-08'
    GROUP BY purchase_month ORDER BY purchase_month
""")
monthly.to_csv(OUT / "kpi_monthly.csv", index=False)

states = query("""
    SELECT customer_state AS state,
           COUNT(*)                                                    AS orders,
           SUM(CASE WHEN order_status NOT IN ('canceled','unavailable')
                    THEN items_value + freight_value END)              AS revenue,
           AVG(CASE WHEN order_status = 'delivered' THEN is_late END)  AS late_rate,
           AVG(CASE WHEN order_status = 'delivered' THEN delivery_days END) AS avg_delivery_days,
           AVG(review_score)                                           AS avg_review
    FROM orders_clean
    WHERE purchase_month BETWEEN '2017-01' AND '2018-08'
    GROUP BY customer_state ORDER BY orders DESC
""")
states.to_csv(OUT / "kpi_state.csv", index=False)

# ---- page 2: customer segments -------------------------------------------------
seg = pd.read_csv(ROOT / "data" / "customer_segments.csv")
seg[["customer_unique_id", "recency", "frequency", "monetary", "segment"]].to_csv(
    OUT / "customer_segments.csv.gz", index=False, compression="gzip")

# ---- page 3: reference values for the late-delivery risk ----------------------
bundle = joblib.load(ROOT / "models" / "late_delivery_xgb.joblib")
raw = F.load_orders()
raw = raw[(raw["purchase_ts"] >= "2017-01-01") & (raw["purchase_ts"] < "2018-09-01")]
df = F.add_recent_context(F.add_seller_history(raw, bundle["prior"]))
df = df[df["purchase_ts"] >= "2017-02-01"]

scores_2018 = bundle["model"].predict_proba(df.loc[df["purchase_ts"] >= "2018-01-01", F.FEATURES])[:, 1]
same_state_km = df[df["same_state"] == 1].groupby("customer_state")["distance_km"].median()

reference = {
    "score_quantiles": np.quantile(scores_2018, np.linspace(0, 1, 101)).round(5).tolist(),
    "top20_threshold": float(np.quantile(scores_2018, 0.80)),
    "same_state_km": same_state_km.round(1).to_dict(),
    "median_slack_days": float(df["promise_slack_days"].median()),
}
(OUT / "risk_reference.json").write_text(json.dumps(reference, indent=1))

for f in sorted(OUT.iterdir()):
    print(f"{f.name:<28} {f.stat().st_size / 1024:8.0f} KB")
