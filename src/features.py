"""Order-level features for the late-delivery model.

Every feature here is known **at the moment the order is placed**. Columns that
only exist after purchase (approval time, carrier hand-over date, actual delivery
date, review) are never used as inputs: that would be leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.db import query

# Calendar month and raw weekly order volume are computed (load_orders / add_recent_context)
# but NOT used as model inputs: with under two years of data, their level drifts over time
# (busy weeks meant "late" in 2017, but not in mid-2018), and tree models over-learn them.
NUMERIC = [
    "distance_km", "same_state", "promised_days", "promise_slack_days", "state_typical_days",
    "n_items", "n_sellers", "price_total", "freight_total", "freight_ratio",
    "weight_kg", "volume_l",
    "seller_past_orders", "seller_past_late_rate",
    "purchase_weekday", "purchase_hour",
]
# recent_late_rate_14d is also computed but dropped: SHAP showed the model had learned a
# backwards relationship (busy, late periods -> "on time") from 2017's short history.
CATEGORICAL = ["category", "customer_state", "seller_state"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "is_late"

# Smoothing for the seller's past late rate: a seller with few past orders is
# pulled towards the overall rate instead of showing 0% or 100%.
PRIOR_WEIGHT = 10


def haversine_km(lat1, lng1, lat2, lng2):
    """Straight-line distance between two points on Earth, in km."""
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def load_orders() -> pd.DataFrame:
    """One row per delivered order, with everything known at purchase time."""
    orders = query("""
        SELECT o.order_id,
               o.order_purchase_timestamp       AS purchase_ts,
               o.order_estimated_delivery_date  AS estimated_ts,
               o.order_delivered_customer_date  AS delivered_ts,
               c.customer_state,
               c.customer_zip_code_prefix       AS customer_zip
        FROM orders o
        JOIN customers c USING (customer_id)
        WHERE o.order_status = 'delivered'
          AND o.order_delivered_customer_date IS NOT NULL
    """)
    for col in ("purchase_ts", "estimated_ts", "delivered_ts"):
        orders[col] = pd.to_datetime(orders[col])

    # Items: totals per order, plus the "main" seller and category (most expensive item).
    items = query("""
        SELECT i.order_id, i.seller_id, i.price, i.freight_value,
               COALESCE(t.product_category_name_english, p.product_category_name, 'unknown') AS category,
               p.product_weight_g, p.product_length_cm * p.product_height_cm * p.product_width_cm AS volume_cm3,
               s.seller_state, s.seller_zip_code_prefix AS seller_zip
        FROM order_items i
        JOIN sellers s              USING (seller_id)
        LEFT JOIN products p        USING (product_id)
        LEFT JOIN category_translation t USING (product_category_name)
    """)
    totals = items.groupby("order_id").agg(
        n_items=("price", "size"),
        n_sellers=("seller_id", "nunique"),
        price_total=("price", "sum"),
        freight_total=("freight_value", "sum"),
        weight_kg=("product_weight_g", lambda s: s.sum(min_count=1) / 1000),
        volume_l=("volume_cm3", lambda s: s.sum(min_count=1) / 1000),
    )
    main = (items.sort_values("price", ascending=False)
                 .drop_duplicates("order_id")
                 .set_index("order_id")[["seller_id", "category", "seller_state", "seller_zip"]])
    df = orders.join(totals, on="order_id", how="inner").join(main, on="order_id")

    # Distance between seller and customer, from zip-prefix centroids.
    geo = query("SELECT zip_prefix, lat, lng FROM geo_zip").set_index("zip_prefix")
    c = geo.reindex(df["customer_zip"]).to_numpy()
    s = geo.reindex(df["seller_zip"]).to_numpy()
    df["distance_km"] = haversine_km(c[:, 0], c[:, 1], s[:, 0], s[:, 1])

    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)
    df["promised_days"] = (df["estimated_ts"] - df["purchase_ts"]).dt.total_seconds() / 86400
    df["freight_ratio"] = df["freight_total"] / df["price_total"]
    df["purchase_month"] = df["purchase_ts"].dt.month
    df["purchase_weekday"] = df["purchase_ts"].dt.weekday
    df["purchase_hour"] = df["purchase_ts"].dt.hour
    df[TARGET] = (df["delivered_ts"].dt.normalize() > df["estimated_ts"].dt.normalize()).astype(int)
    return df.sort_values("purchase_ts").reset_index(drop=True)


def add_seller_history(df: pd.DataFrame, prior: float) -> pd.DataFrame:
    """Seller's late rate using ONLY orders already delivered before this order was placed.

    For each order we look back at the same seller's earlier deliveries whose outcome
    (late or not) was already known at purchase time. This is the leakage-safe version
    of "seller's past late rate".
    """
    outcomes = (df[["seller_id", "delivered_ts", TARGET]]
                .sort_values("delivered_ts")
                .assign(one=1))
    outcomes["past_orders"] = outcomes.groupby("seller_id")["one"].cumsum()
    outcomes["past_late"] = outcomes.groupby("seller_id")[TARGET].cumsum()

    left = df[["seller_id", "purchase_ts"]].reset_index().sort_values("purchase_ts")
    merged = pd.merge_asof(
        left, outcomes[["seller_id", "delivered_ts", "past_orders", "past_late"]],
        left_on="purchase_ts", right_on="delivered_ts", by="seller_id",
        direction="backward", allow_exact_matches=False,
    ).set_index("index").sort_index()

    out = df.copy()
    out["seller_past_orders"] = merged["past_orders"].fillna(0).to_numpy()
    past_late = merged["past_late"].fillna(0).to_numpy()
    out["seller_past_late_rate"] = ((past_late + prior * PRIOR_WEIGHT)
                                    / (out["seller_past_orders"] + PRIOR_WEIGHT))
    return out


def add_recent_context(df: pd.DataFrame) -> pd.DataFrame:
    """Platform-wide and per-state context, using only days BEFORE the purchase date.

    - recent_late_rate_14d: share of deliveries completed in the previous 14 days that were late
      (captures crunch periods such as Black Friday or the Feb-Mar 2018 spike)
    - recent_orders_7d: orders placed in the previous 7 days (demand pressure)
    - state_typical_days: average delivery time to the customer's state, from deliveries
      completed before the purchase
    - promise_slack_days: promised_days minus state_typical_days (how generous the promise is)
    """
    out = df.copy()
    day = out["purchase_ts"].dt.normalize()

    # daily delivery outcomes, then a 14-day window that ends the day before purchase
    deliv = (out.assign(d=out["delivered_ts"].dt.normalize())
                .groupby("d")[TARGET].agg(["sum", "size"]).asfreq("D", fill_value=0))
    late14 = deliv["sum"].rolling(14, min_periods=1).sum().shift(1)
    n14 = deliv["size"].rolling(14, min_periods=1).sum().shift(1)
    rate14 = (late14 / n14).rename("rate")
    out["recent_late_rate_14d"] = rate14.reindex(day).to_numpy()

    placed = out.groupby(day).size().asfreq("D", fill_value=0)
    out["recent_orders_7d"] = placed.rolling(7, min_periods=1).sum().shift(1).reindex(day).to_numpy()

    # per-state running mean of delivery days, from deliveries completed before purchase
    hist = out[["customer_state", "delivered_ts", "purchase_ts"]].copy()
    hist["days"] = (hist["delivered_ts"] - hist["purchase_ts"]).dt.total_seconds() / 86400
    hist = hist.sort_values("delivered_ts")
    hist["cum_days"] = hist.groupby("customer_state")["days"].cumsum()
    hist["cum_n"] = hist.groupby("customer_state").cumcount() + 1
    left = out[["customer_state", "purchase_ts"]].reset_index().sort_values("purchase_ts")
    m = pd.merge_asof(left, hist[["customer_state", "delivered_ts", "cum_days", "cum_n"]],
                      left_on="purchase_ts", right_on="delivered_ts", by="customer_state",
                      direction="backward", allow_exact_matches=False).set_index("index").sort_index()
    out["state_typical_days"] = (m["cum_days"] / m["cum_n"]).to_numpy()
    out["promise_slack_days"] = out["promised_days"] - out["state_typical_days"]
    return out


def single_order_frame(**values) -> pd.DataFrame:
    """Build a one-row DataFrame in the model's column order (used by the app)."""
    row = {f: values.get(f, np.nan) for f in FEATURES}
    return pd.DataFrame([row])[FEATURES]
