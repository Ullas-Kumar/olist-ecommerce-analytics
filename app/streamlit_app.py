"""Olist e-commerce analytics: KPI overview, customer segment lookup, late-delivery risk.

Run locally:  streamlit run app/streamlit_app.py
"""
from pathlib import Path
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.features import single_order_frame, haversine_km  # noqa: E402

DATA = APP_DIR / "data"
MODELS = ROOT / "models"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b3b3b3"

st.set_page_config(page_title="Olist E-Commerce Analytics", page_icon="📦", layout="wide")


# ---------------------------------------------------------------- loading (cached)
@st.cache_data
def load_kpis():
    monthly = pd.read_csv(DATA / "kpi_monthly.csv")
    monthly["month"] = pd.to_datetime(monthly["month"])
    return monthly, pd.read_csv(DATA / "kpi_state.csv")


@st.cache_data
def load_segments():
    return pd.read_csv(DATA / "customer_segments.csv.gz").set_index("customer_unique_id")


@st.cache_resource
def load_rfm_model():
    return joblib.load(MODELS / "rfm_kmeans.joblib")


@st.cache_resource
def load_late_model():
    import shap
    bundle = joblib.load(MODELS / "late_delivery_xgb.joblib")
    bundle["explainer"] = shap.TreeExplainer(bundle["model"].named_steps["model"])
    bundle["reference"] = json.loads((DATA / "risk_reference.json").read_text())
    return bundle


def clean_layout(fig, height=320):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                      title_x=0, title_font_size=15, showlegend=False)
    fig.update_xaxes(showgrid=False, title=None)
    fig.update_yaxes(gridcolor="#eeeeee", title=None)
    return fig


# ---------------------------------------------------------------- page 1
def page_kpis():
    st.title("📊 KPI overview")
    st.caption("Olist marketplace, Brazil · orders placed Jan 2017 – Aug 2018")
    monthly, states = load_kpis()

    months = monthly["month"].dt.strftime("%Y-%m").tolist()
    start, end = st.select_slider("Period", options=months, value=(months[0], months[-1]))
    m = monthly[(monthly["month"] >= start) & (monthly["month"] <= end)]

    w = m["orders"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Orders", f"{m['orders'].sum():,.0f}")
    c2.metric("Revenue", f"R${m['revenue'].sum() / 1e6:,.1f}M")
    c3.metric("Late deliveries", f"{np.average(m['late_rate'], weights=w):.1%}")
    c4.metric("Avg review", f"{np.average(m['avg_review'], weights=w):.2f} ★")

    left, right = st.columns(2)
    fig = px.line(m, x="month", y="orders", title="Orders per month", markers=True)
    fig.update_traces(line_color=BLUE)
    left.plotly_chart(clean_layout(fig), use_container_width=True)

    fig = px.line(m.assign(rev=m["revenue"] / 1e6), x="month", y="rev",
                  title="Revenue per month (R$ millions)", markers=True)
    fig.update_traces(line_color=BLUE)
    right.plotly_chart(clean_layout(fig), use_container_width=True)

    fig = px.line(m.assign(pct=m["late_rate"] * 100), x="month", y="pct", markers=True,
                  title="Late deliveries (% of delivered orders): spikes after demand peaks")
    fig.update_traces(line_color=ORANGE)
    st.plotly_chart(clean_layout(fig), use_container_width=True)

    st.subheader("By customer state (whole period)")
    s = states.sort_values("late_rate", ascending=True)
    fig = px.bar(s, x=s["late_rate"] * 100, y="state", orientation="h",
                 title="Late deliveries by state (%)",
                 hover_data={"orders": ":,", "avg_delivery_days": ":.1f"})
    fig.update_traces(marker_color=BLUE)
    fig.update_xaxes(title=None)
    fig.update_yaxes(title=None)
    st.plotly_chart(clean_layout(fig, height=620), use_container_width=True)


# ---------------------------------------------------------------- page 2
def page_segments():
    st.title("👥 Customer segment lookup")
    st.caption("RFM segmentation (K-Means, k = 4) of 94,703 customers · notebook 03")
    seg = load_segments()
    rfm = load_rfm_model()

    summary = seg.groupby("segment").agg(customers=("recency", "size"),
                                         avg_recency_days=("recency", "mean"),
                                         avg_orders=("frequency", "mean"),
                                         avg_spend=("monetary", "mean"),
                                         revenue=("monetary", "sum"))
    summary["share of customers"] = summary["customers"] / summary["customers"].sum()
    summary["share of revenue"] = summary["revenue"] / summary["revenue"].sum()
    summary["recommended action"] = summary.index.map(rfm["actions"])
    summary = summary.sort_values("avg_spend", ascending=False).drop(columns="revenue")

    st.info("97% of Olist customers buy only once, so most segments are one-time buyers who differ by "
            "how recently they bought and how much they spent.")

    tab_lookup, tab_whatif, tab_all = st.tabs(["Look up a customer", "What-if", "All segments"])

    with tab_lookup:
        if "cust" not in st.session_state:
            st.session_state.cust = seg.index[0]
        col_a, col_b = st.columns([3, 1])
        if col_b.button("🎲 Random customer"):
            st.session_state.cust = seg.sample(1).index[0]
        cid = col_a.text_input("Customer ID (customer_unique_id)", key="cust").strip()
        if cid in seg.index:
            r = seg.loc[cid]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Segment", r["segment"])
            c2.metric("Days since last order", f"{r['recency']:.0f}")
            c3.metric("Orders", f"{r['frequency']:.0f}")
            c4.metric("Total spent", f"R$ {r['monetary']:,.2f}")
            st.success(f"**Recommended action:** {rfm['actions'][r['segment']]}")
        elif cid:
            st.warning("Customer not found. Try the random button to get a valid ID.")

    with tab_whatif:
        st.write("Describe a customer and see which segment the saved K-Means model puts them in.")
        c1, c2, c3 = st.columns(3)
        recency = c1.number_input("Days since last order", 0, 700, 60)
        frequency = c2.number_input("Number of orders", 1, 20, 1)
        monetary = c3.number_input("Total spent (R$)", 1.0, 15000.0, 250.0, step=10.0)
        x = pd.DataFrame({"recency": [recency], "log_frequency": [np.log1p(frequency)],
                          "log_monetary": [np.log1p(monetary)]})
        cluster = int(rfm["kmeans"].predict(rfm["scaler"].transform(x))[0])
        name = rfm["names"][cluster]
        st.metric("Predicted segment", name)
        st.success(f"**Recommended action:** {rfm['actions'][name]}")

    with tab_all:
        st.dataframe(summary.style.format({
            "customers": "{:,.0f}", "avg_recency_days": "{:.0f}", "avg_orders": "{:.2f}",
            "avg_spend": "R$ {:,.0f}", "share of customers": "{:.0%}", "share of revenue": "{:.0%}"}),
            use_container_width=True)


# ---------------------------------------------------------------- page 3
LABELS = {
    "distance_km": "Seller–customer distance", "same_state": "Same state", "promised_days": "Promised days",
    "promise_slack_days": "Promise slack (days)", "state_typical_days": "Typical days to this state",
    "n_items": "Items", "n_sellers": "Sellers", "price_total": "Price", "freight_total": "Freight",
    "freight_ratio": "Freight / price", "weight_kg": "Weight (kg)", "volume_l": "Volume (L)",
    "seller_past_orders": "Seller's past orders", "seller_past_late_rate": "Seller's past late rate",
    "purchase_weekday": "Weekday", "purchase_hour": "Hour", "category": "Category",
    "customer_state": "Customer state", "seller_state": "Seller state",
}


def page_risk():
    st.title("🚚 Late-delivery risk")
    st.caption("XGBoost trained on 2017–2018 orders, using only what is known when the order is placed · notebook 04")
    b = load_late_model()
    ref = b["reference"]
    states = sorted(b["state_centroids"].index)
    typical = b["state_typical_days"]

    with st.form("order"):
        st.subheader("Order details")
        c1, c2, c3 = st.columns(3)
        customer_state = c1.selectbox("Customer state", states, index=states.index("MA"))
        seller_state = c2.selectbox("Seller state", states, index=states.index("SP"))
        category = c3.selectbox("Product category", b["categories"],
                                index=b["categories"].index("furniture_decor"))

        c1, c2, c3, c4 = st.columns(4)
        price = c1.number_input("Price (R$)", 1.0, 10000.0, 120.0, step=10.0)
        freight = c2.number_input("Freight (R$)", 0.0, 500.0, 30.0, step=1.0)
        weight = c3.number_input("Weight (kg)", 0.0, 40.0, 2.0, step=0.5)
        volume = c4.number_input("Volume (litres)", 0.0, 300.0, 15.0, step=1.0)

        c1, c2, c3 = st.columns(3)
        n_items = c1.number_input("Items", 1, 20, 1)
        default_promise = int(round(typical.get(customer_state, 24) + ref["median_slack_days"]))
        promised = c2.number_input("Promised delivery (days)", 1, 90, default_promise,
                                   help="Defaults to the typical time for this state plus Olist's usual margin.")
        weekday = c3.selectbox("Purchase day", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])

        st.subheader("Seller")
        seller_id = st.text_input("Seller ID (optional; leave empty to describe the seller below)").strip()
        c1, c2 = st.columns(2)
        past_rate = c1.slider("Seller's past late rate", 0.0, 0.5, round(float(b["prior"]), 3), 0.005)
        past_orders = c2.number_input("Seller's past delivered orders", 0, 2000, 50)
        submitted = st.form_submit_button("Estimate risk", type="primary")

    if not submitted:
        st.info("Fill in the order and press **Estimate risk**. The defaults describe a long-distance order "
                "(SP → MA), a common late-delivery pattern.")
        return

    if seller_id:
        if seller_id in b["seller_stats"].index:
            s = b["seller_stats"].loc[seller_id]
            past_rate, past_orders, seller_state = float(s["late_rate"]), int(s["orders"]), s["seller_state"]
            st.caption(f"Using this seller's history: {past_orders} past orders, "
                       f"{past_rate:.1%} late (smoothed), based in {seller_state}.")
        else:
            st.warning("Seller ID not found; using the values from the sliders.")

    same_state = int(customer_state == seller_state)
    if same_state:
        distance = ref["same_state_km"].get(customer_state, 50.0)
    else:
        c, s = b["state_centroids"].loc[customer_state], b["state_centroids"].loc[seller_state]
        distance = float(haversine_km(c["lat"], c["lng"], s["lat"], s["lng"]))
    state_days = float(typical.get(customer_state, typical.mean()))

    row = single_order_frame(
        distance_km=distance, same_state=same_state, promised_days=promised,
        promise_slack_days=promised - state_days, state_typical_days=state_days,
        n_items=n_items, n_sellers=1, price_total=price, freight_total=freight,
        freight_ratio=freight / price, weight_kg=weight, volume_l=volume,
        seller_past_orders=past_orders, seller_past_late_rate=past_rate,
        purchase_weekday=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].index(weekday),
        purchase_hour=14, category=category, customer_state=customer_state, seller_state=seller_state,
    )
    score = float(b["model"].predict_proba(row)[:, 1][0])
    pct = int(np.searchsorted(ref["score_quantiles"], score))
    flagged = score >= ref["top20_threshold"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Risk score", f"{score:.2f}")
    c2.metric("Riskier than", f"{min(pct, 100)}% of 2018 orders")
    c3.metric("Action", "⚠️ Flag for follow-up" if flagged else "✅ No action")
    st.caption("The score ranks orders by risk; it is not a calibrated probability (the model up-weights late "
               "orders during training). Policy from notebook 04: flagging the riskiest 20% of orders catches "
               "about 41% of late deliveries.")

    # SHAP: why this score?
    pre = b["model"].named_steps["pre"]
    x = pd.DataFrame(pre.transform(row), columns=pre.get_feature_names_out())
    sv = b["explainer"](x)
    contrib = pd.DataFrame({"feature": x.columns, "shap": sv.values[0], "value": row[x.columns].iloc[0].values})
    contrib = contrib.reindex(contrib["shap"].abs().sort_values(ascending=False).index).head(8)

    def fmt(v):
        return f"{v:,.2f}" if isinstance(v, (int, float, np.floating)) else str(v)

    contrib["label"] = [f"{LABELS.get(f, f)} = {fmt(v)}" for f, v in zip(contrib["feature"], contrib["value"])]
    contrib = contrib.iloc[::-1]
    fig = go.Figure(go.Bar(x=contrib["shap"], y=contrib["label"], orientation="h",
                           marker_color=[ORANGE if v > 0 else BLUE for v in contrib["shap"]]))
    fig.update_layout(title="Why? Orange pushes towards late, blue towards on time (SHAP)")
    st.plotly_chart(clean_layout(fig, height=380), use_container_width=True)

    up = contrib[contrib["shap"] > 0].iloc[::-1]["feature"].map(LABELS).head(3).tolist()
    if up:
        st.write("**Main reasons for the risk:** " + ", ".join(up) + ".")


# ---------------------------------------------------------------- navigation
PAGES = {"📊 KPI overview": page_kpis, "👥 Customer segments": page_segments, "🚚 Late-delivery risk": page_risk}
with st.sidebar:
    st.header("Olist E-Commerce Analytics")
    choice = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Data: Brazilian E-Commerce Public Dataset by Olist (Kaggle, CC BY-NC-SA 4.0). "
               "Code and notebooks on GitHub.")
PAGES[choice]()
