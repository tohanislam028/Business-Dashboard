"""Interactive Streamlit & Plotly Business Analytics Dashboard.

Executive light-theme dashboard wrapping `analytics_pipeline.py` across 5 tabs:
1. Executive Overview & Descriptive Analytics
2. Monthly Sales Forecasting
3. RFM Customer Segmentation
4. Customer Churn Prediction
5. Methodology & CRISP-DM Workflow
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from analytics_pipeline import (
    RANDOM_STATE,
    generate_data,
    run_churn_prediction,
    run_forecasting,
    run_rfm_segmentation,
)

DATA_PATH = Path("data/simulated_transactions.csv")
REQUIRED_COLUMNS = {"customer_id", "date", "category", "qty", "revenue"}

EXECUTIVE_FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

PALETTE = {
    "navy": "#1E3A8A",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "emerald": "#059669",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "slate": "#64748B",
    "ink": "#0F172A",
    "grid": "#E2E8F0",
}

SEGMENT_COLORS: dict[str, str] = {
    "Champions": PALETTE["emerald"],
    "At-risk (high value)": PALETTE["amber"],
    "Occasional": PALETTE["blue"],
    "Lapsed (low value)": PALETTE["crimson"],
}

CATEGORY_PALETTE = [
    PALETTE["navy"],
    PALETTE["blue"],
    PALETTE["teal"],
    PALETTE["amber"],
    PALETTE["slate"],
]

SEGMENT_ACTIONS: dict[str, str] = {
    "Champions": "VIP loyalty rewards, early product access, referral incentives, and bundle cross-sells.",
    "At-risk (high value)": "Urgent win-back outreach: personalized high-value vouchers, concierge support, and replenishment reminders.",
    "Occasional": "Targeted category recommendations, seasonal promo nudges, and free-shipping thresholds to lift frequency.",
    "Lapsed (low value)": "Low-cost automated re-engagement emails or sunset/suppression after final discount test.",
}

st.set_page_config(
    page_title="Python in Business Analytics | Group Rupkotha",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #FFFFFF;
        color: #0F172A;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.25rem;
        max-width: 1380px;
    }
    section[data-testid="stSidebar"] {
        background-color: #F8FAFC;
        border-right: 1px solid #E2E8F0;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #1E3A8A;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] {
        color: #475569;
        font-weight: 600;
        font-size: 0.82rem;
        letter-spacing: 0.01em;
    }
    div[data-testid="stMetricValue"] {
        color: #0F172A;
        font-weight: 700;
    }
    button[data-baseweb="tab"] {
        font-weight: 600;
        color: #475569;
        padding-top: 0.6rem;
        padding-bottom: 0.6rem;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #1E3A8A;
    }
    .pipeline-stage {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #1E3A8A;
        border-radius: 8px;
        padding: 1rem 0.8rem;
        text-align: center;
        height: 100%;
    }
    .pipeline-stage h4 {
        margin: 0 0 0.35rem 0;
        font-size: 0.98rem;
        color: #1E3A8A;
        font-weight: 700;
    }
    .pipeline-stage .crisp-tag {
        margin: 0;
        font-size: 0.78rem;
        font-weight: 600;
        color: #0F172A;
    }
    .pipeline-stage .stage-desc {
        margin: 0.45rem 0 0 0;
        font-size: 0.8rem;
        color: #475569;
        line-height: 1.4;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _apply_executive_layout(
    fig: go.Figure,
    *,
    title: str | None = None,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    """Apply consistent plotly_white styling, crisp typography, and subtle gridlines."""
    layout_kwargs: dict[str, Any] = {
        "template": "plotly_white",
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "font": dict(family=EXECUTIVE_FONT, size=12, color=PALETTE["ink"]),
        "title_font": dict(family=EXECUTIVE_FONT, size=15, color=PALETTE["ink"]),
        "xaxis": dict(
            gridcolor=PALETTE["grid"],
            linecolor="#CBD5E1",
            title_font=dict(size=12, color="#334155"),
            tickfont=dict(size=11, color="#475569"),
        ),
        "yaxis": dict(
            gridcolor=PALETTE["grid"],
            linecolor="#CBD5E1",
            title_font=dict(size=12, color="#334155"),
            tickfont=dict(size=11, color="#475569"),
        ),
        "margin": margin or dict(t=52, b=28, l=16, r=16),
    }
    if title is not None:
        layout_kwargs["title"] = dict(text=title, x=0.0, xanchor="left")
    if xaxis_title is not None:
        layout_kwargs["xaxis"]["title_text"] = xaxis_title
    if yaxis_title is not None:
        layout_kwargs["yaxis"]["title_text"] = yaxis_title

    fig.update_layout(**layout_kwargs)
    return fig


@st.cache_data(show_spinner="Loading simulated retail dataset...")
def load_default_dataset() -> pd.DataFrame:
    """Load default dataset from CSV, generating it if missing."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        df = generate_data(output_path=DATA_PATH, random_state=RANDOM_STATE)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(show_spinner="Parsing uploaded CSV...")
def load_uploaded_dataset(file_bytes: bytes) -> pd.DataFrame:
    """Parse and validate a user-uploaded CSV transaction file."""
    df = pd.read_csv(io.BytesIO(file_bytes))
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce")
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")
    df = df.dropna(subset=["customer_id", "date", "category", "qty", "revenue"])
    if df.empty:
        raise ValueError("Uploaded CSV contains no valid rows after parsing.")
    return df


@st.cache_data(show_spinner="Running monthly sales forecasting...")
def get_forecast_results(df: pd.DataFrame) -> dict[str, Any]:
    return run_forecasting(df)


@st.cache_data(show_spinner="Running RFM K-Means segmentation...")
def get_rfm_results(df: pd.DataFrame, snapshot_date: str) -> dict[str, Any]:
    return run_rfm_segmentation(df, snapshot_date=snapshot_date, random_state=RANDOM_STATE)


@st.cache_data(show_spinner="Training churn prediction models...")
def get_churn_results(df: pd.DataFrame) -> dict[str, Any]:
    return run_churn_prediction(df, random_state=RANDOM_STATE)


def _compute_yoy_delta(
    filtered_df: pd.DataFrame,
    metric: str,
) -> tuple[str | None, str]:
    """Compute 2024 vs 2023 YoY growth string when both years are present."""
    years = set(filtered_df["date"].dt.year.unique())
    if not ({2023, 2024}.issubset(years)):
        return None, "off"

    df_23 = filtered_df[filtered_df["date"].dt.year == 2023]
    df_24 = filtered_df[filtered_df["date"].dt.year == 2024]

    if metric == "revenue":
        v23, v24 = df_23["revenue"].sum(), df_24["revenue"].sum()
    elif metric == "transactions":
        v23, v24 = len(df_23), len(df_24)
    elif metric == "customers":
        v23, v24 = df_23["customer_id"].nunique(), df_24["customer_id"].nunique()
    else:
        v23, v24 = df_23["revenue"].mean(), df_24["revenue"].mean()

    if not v23 or np.isnan(v23) or np.isnan(v24):
        return None, "off"

    pct = ((v24 - v23) / v23) * 100.0
    return f"{pct:+.1f}% YoY (2024 vs 2023)", "normal"


def render_sidebar(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Render sidebar branding, optional CSV upload, and Overview filters."""
    st.sidebar.title("Python in Business Analytics")
    st.sidebar.caption(
        "Group: Rupkotha | Dept. of Accounting, Daffodil International University"
    )
    st.sidebar.divider()

    uploaded_file = st.sidebar.file_uploader(
        "Upload Transaction CSV (Optional)",
        type=["csv"],
        help="Required columns: customer_id, date, category, qty, revenue",
    )

    active_df = raw_df
    data_source_label = "Simulated IEEE Case Study Dataset"
    if uploaded_file is not None:
        try:
            active_df = load_uploaded_dataset(uploaded_file.getvalue())
            data_source_label = f"Uploaded: {uploaded_file.name}"
            st.sidebar.success(f"Loaded {len(active_df):,} rows from `{uploaded_file.name}`.")
        except Exception as exc:
            st.sidebar.error(f"Invalid CSV: {exc}. Falling back to default dataset.")
            active_df = raw_df

    st.sidebar.subheader("Overview Filters")
    min_dt = active_df["date"].min().date()
    max_dt = active_df["date"].max().date()

    date_selection = st.sidebar.date_input(
        "Date Range",
        value=(min_dt, max_dt),
        min_value=min_dt,
        max_value=max_dt,
    )
    if isinstance(date_selection, tuple) and len(date_selection) == 2:
        start_date, end_date = date_selection
    elif isinstance(date_selection, tuple) and len(date_selection) == 1:
        start_date = end_date = date_selection[0]
    else:
        start_date = end_date = date_selection

    all_categories = sorted(active_df["category"].astype(str).unique().tolist())
    selected_categories = st.sidebar.multiselect(
        "Product Categories",
        options=all_categories,
        default=all_categories,
    )

    filtered_df = active_df[
        (active_df["date"].dt.date >= start_date)
        & (active_df["date"].dt.date <= end_date)
        & (active_df["category"].astype(str).isin(selected_categories))
    ].copy()

    st.sidebar.divider()
    st.sidebar.info(
        f"**Active Source:** {data_source_label}\n\n"
        "Date and category filters apply to **Tab 1 (Overview)**. "
        "Tabs 2–4 evaluate full-horizon pipeline models."
    )
    return active_df, filtered_df, data_source_label


def render_overview_tab(filtered_df: pd.DataFrame) -> None:
    """Tab 1: KPI cards, 2023 vs 2024 monthly revenue, and category share visuals."""
    st.subheader("Executive Overview & Descriptive Analytics")

    if filtered_df.empty:
        st.warning("No transactions match the selected date range and category filters.")
        return

    total_rev = float(filtered_df["revenue"].sum())
    total_txns = int(len(filtered_df))
    active_custs = int(filtered_df["customer_id"].nunique())
    mean_aov = float(filtered_df["revenue"].mean())

    rev_delta, rev_color = _compute_yoy_delta(filtered_df, "revenue")
    txn_delta, txn_color = _compute_yoy_delta(filtered_df, "transactions")
    cust_delta, cust_color = _compute_yoy_delta(filtered_df, "customers")
    aov_delta, aov_color = _compute_yoy_delta(filtered_df, "aov")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue", f"${total_rev:,.2f}", delta=rev_delta, delta_color=rev_color)
    c2.metric("Total Transactions", f"{total_txns:,}", delta=txn_delta, delta_color=txn_color)
    c3.metric("Active Customers", f"{active_custs:,}", delta=cust_delta, delta_color=cust_color)
    c4.metric("Mean Order Value", f"${mean_aov:,.2f}", delta=aov_delta, delta_color=aov_color)

    st.markdown("#### Monthly Revenue Comparison (2023 vs. 2024)")
    monthly_df = filtered_df.copy()
    monthly_df["Year"] = monthly_df["date"].dt.year.astype(str)
    monthly_df["MonthNum"] = monthly_df["date"].dt.month
    monthly_df["Month"] = monthly_df["date"].dt.strftime("%b")

    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_agg = (
        monthly_df.groupby(["Year", "MonthNum", "Month"], as_index=False)["revenue"]
        .sum()
        .sort_values(["Year", "MonthNum"])
    )

    chart_style = st.radio(
        "Trend Display Mode",
        options=["Grouped Bar (2023 vs 2024)", "Line Trend (2023 vs 2024)"],
        horizontal=True,
        label_visibility="collapsed",
    )

    color_map = {"2023": "#94A3B8", "2024": PALETTE["navy"]}
    if chart_style.startswith("Grouped"):
        fig_monthly = px.bar(
            monthly_agg,
            x="Month",
            y="revenue",
            color="Year",
            barmode="group",
            category_orders={"Month": month_order},
            color_discrete_map=color_map,
            template="plotly_white",
        )
        chart_title = "Monthly Revenue by Year (Nov–Dec Peak & Jun–Jul Dip)"
    else:
        fig_monthly = px.line(
            monthly_agg,
            x="Month",
            y="revenue",
            color="Year",
            markers=True,
            category_orders={"Month": month_order},
            color_discrete_map=color_map,
            template="plotly_white",
        )
        fig_monthly.update_traces(line=dict(width=3), marker=dict(size=8))
        chart_title = "Monthly Revenue Trend: 2023 vs. 2024"

    _apply_executive_layout(
        fig_monthly,
        title=chart_title,
        xaxis_title="Calendar Month",
        yaxis_title="Monthly Revenue (USD)",
        margin=dict(t=56, b=28, l=16, r=16),
    )
    fig_monthly.update_layout(
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        hovermode="x unified",
        legend=dict(title_text="Year", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_monthly, width="stretch")

    st.markdown("#### Product Category Performance: Revenue Share vs. Order Volume Share")
    cat_agg = (
        filtered_df.groupby("category", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            orders=("revenue", "count"),
        )
    )
    cat_agg["Revenue Share (%)"] = (cat_agg["revenue"] / cat_agg["revenue"].sum()) * 100.0
    cat_agg["Order Volume Share (%)"] = (cat_agg["orders"] / cat_agg["orders"].sum()) * 100.0
    cat_agg = cat_agg.sort_values("Revenue Share (%)", ascending=True)

    col_left, col_right = st.columns((1.25, 1.0))

    with col_left:
        cat_melted = cat_agg.melt(
            id_vars="category",
            value_vars=["Revenue Share (%)", "Order Volume Share (%)"],
            var_name="Metric",
            value_name="Share (%)",
        )
        fig_bar = px.bar(
            cat_melted,
            y="category",
            x="Share (%)",
            color="Metric",
            barmode="group",
            orientation="h",
            text=cat_melted["Share (%)"].map(lambda v: f"{v:.1f}%"),
            color_discrete_map={
                "Revenue Share (%)": PALETTE["navy"],
                "Order Volume Share (%)": PALETTE["teal"],
            },
            template="plotly_white",
        )
        fig_bar.update_traces(textposition="outside", textfont=dict(size=11, color=PALETTE["ink"]))
        _apply_executive_layout(
            fig_bar,
            title="Revenue Share vs. Order Volume Share (%)",
            xaxis_title="Share of Total (%)",
            yaxis_title="Product Category",
            margin=dict(t=64, b=28, l=16, r=32),
        )
        fig_bar.update_layout(
            xaxis_range=[0, max(cat_melted["Share (%)"].max() * 1.20, 10)],
            legend=dict(title_text="", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_bar, width="stretch")

    with col_right:
        fig_donut = px.pie(
            cat_agg.sort_values("Revenue Share (%)", ascending=False),
            names="category",
            values="revenue",
            hole=0.55,
            color_discrete_sequence=CATEGORY_PALETTE,
            template="plotly_white",
        )
        fig_donut.update_traces(
            textposition="inside",
            textinfo="label+percent",
            textfont=dict(size=11),
            marker=dict(line=dict(color="#FFFFFF", width=2)),
            hovertemplate="<b>%{label}</b><br>Revenue: $%{value:,.2f}<br>Share: %{percent}<extra></extra>",
        )
        _apply_executive_layout(
            fig_donut,
            title="Revenue Share by Category",
            margin=dict(t=64, b=28, l=16, r=16),
        )
        fig_donut.update_layout(
            showlegend=True,
            legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_donut, width="stretch")


def render_forecasting_tab(active_df: pd.DataFrame) -> None:
    """Tab 2: 4-model monthly revenue forecast comparison on Jul-Dec 2024 test split."""
    st.subheader("Monthly Sales Forecasting (Jul–Dec 2024 Test Window)")

    try:
        fc = get_forecast_results(active_df)
    except Exception as exc:
        st.error(f"Forecasting requires 24 months (Jan 2023 – Dec 2024) of data: {exc}")
        return

    test_df = fc["test_forecasts"].copy()
    monthly_df = fc["monthly_revenue"].copy()
    mape_scores: dict[str, float] = fc["mape"]
    best_model: str = fc["best_model"]

    show_history = st.checkbox("Include 18-month training history (Jan 2023 – Jun 2024)", value=False)

    fig = go.Figure()
    if show_history:
        train_hist = monthly_df[monthly_df["split"] == "train"]
        fig.add_trace(
            go.Scatter(
                x=train_hist["month"],
                y=train_hist["revenue"],
                mode="lines+markers",
                name="Training Actuals (Jan 23–Jun 24)",
                line=dict(color="#94A3B8", width=2),
                marker=dict(size=5),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=test_df["month"],
            y=test_df["revenue"],
            mode="lines+markers",
            name="Actual Revenue (Test)",
            line=dict(color=PALETTE["ink"], width=3.8),
            marker=dict(size=9, color=PALETTE["ink"]),
        )
    )

    model_styles = {
        "Seasonal Naive": {
            "color": PALETTE["amber"],
            "width": 3.5,
            "dash": "solid",
            "label": "Seasonal Naïve (Benchmark)",
        },
        "Training Mean": {
            "color": PALETTE["slate"],
            "width": 2.0,
            "dash": "dot",
            "label": "Training Period Mean",
        },
        "Linear Trend": {
            "color": PALETTE["blue"],
            "width": 2.2,
            "dash": "dash",
            "label": "Linear Trend",
        },
        "Linear Trend + Monthly Dummies": {
            "color": PALETTE["teal"],
            "width": 2.5,
            "dash": "dashdot",
            "label": "Linear Trend + 11 Monthly Dummies",
        },
    }

    for model_name, style in model_styles.items():
        fig.add_trace(
            go.Scatter(
                x=test_df["month"],
                y=test_df[model_name],
                mode="lines+markers",
                name=style["label"],
                line=dict(color=style["color"], width=style["width"], dash=style["dash"]),
                marker=dict(size=7),
            )
        )

    _apply_executive_layout(
        fig,
        title="Actual vs. Forecasted Monthly Revenue (Jul–Dec 2024)",
        xaxis_title="Month",
        yaxis_title="Monthly Revenue (USD)",
        margin=dict(t=72, b=28, l=16, r=16),
    )
    fig.update_layout(
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig, width="stretch")

    col_tbl, col_note = st.columns((1.15, 1.0))

    with col_tbl:
        st.markdown("#### Model Accuracy Comparison (MAPE)")
        rows = []
        for model_name, mape_val in mape_scores.items():
            mean_pred = float(test_df[model_name].mean())
            rows.append(
                {
                    "Forecast Model": model_name,
                    "Test MAPE (%)": round(mape_val, 2),
                    "Mean Test Forecast ($)": round(mean_pred, 2),
                    "Role": (
                        "Lowest MAPE"
                        if model_name == best_model
                        else ("Benchmark" if model_name == "Seasonal Naive" else "Baseline")
                    ),
                }
            )
        mape_df = pd.DataFrame(rows).sort_values("Test MAPE (%)", ascending=True).reset_index(drop=True)
        st.dataframe(
            mape_df.style.format({"Test MAPE (%)": "{:.2f}%", "Mean Test Forecast ($)": "${:,.2f}"}),
            width="stretch",
            hide_index=True,
        )

    with col_note:
        st.markdown("#### Managerial Takeaway")
        sn_mape = mape_scores["Seasonal Naive"]
        ts_mape = mape_scores["Linear Trend + Monthly Dummies"]
        if best_model == "Seasonal Naive":
            lead_sentence = (
                f"On this dataset, **Seasonal Naïve** achieves the lowest test error "
                f"(**{sn_mape:.2f}% MAPE**), outperforming Linear Trend + 11 Monthly Dummies (**{ts_mape:.2f}%**)."
            )
        else:
            lead_sentence = (
                f"On this simulated trend-regular series, **{best_model}** achieves **{mape_scores[best_model]:.2f}% MAPE** "
                f"versus **{sn_mape:.2f}% MAPE** for **Seasonal Naïve**."
            )
        st.info(
            f"{lead_sentence}\n\n"
            "**Why Seasonal Naïve Matters on Short 18-Month Histories:**\n"
            "Fitting an intercept, linear trend, and 11 monthly dummy variables estimates **13 parameters** "
            "from just **18 training observations** (leaving only 5 residual degrees of freedom). "
            "Crucially, July–December appear **only once** in the 18-month training window, so seasonal dummies "
            "memorize single-year noise and amplify slope extrapolation error. In real-world retail planning "
            "with short histories, **Seasonal Naïve ($\\hat{y}_t = y_{t-12}$)** remains a robust, zero-parameter, "
            "low-variance benchmark against over-parameterized OLS regressions."
        )


def render_rfm_tab(active_df: pd.DataFrame) -> None:
    """Tab 3: Silhouette scores, log-log Frequency vs Monetary scatter, and segment profiles."""
    st.subheader("RFM Customer Segmentation (K-Means Clustering)")

    max_date = active_df["date"].max()
    snapshot_date = (
        "2025-01-01"
        if max_date <= pd.Timestamp("2024-12-31")
        else (max_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    )

    rfm_res = get_rfm_results(active_df, snapshot_date=snapshot_date)
    sil_scores: dict[int, float] = rfm_res["silhouette_scores"]
    rfm_df: pd.DataFrame = rfm_res["rfm_customers"]
    summary_df: pd.DataFrame = rfm_res["segment_summary"].copy()

    col_sil, col_scatter = st.columns((0.85, 1.35))

    with col_sil:
        sil_df = pd.DataFrame(
            {
                "K": [f"K={k}" for k in sil_scores.keys()],
                "Silhouette Score": list(sil_scores.values()),
                "Status": ["Selected (K=4)" if k == 4 else "Candidate" for k in sil_scores.keys()],
            }
        )
        fig_sil = px.bar(
            sil_df,
            x="K",
            y="Silhouette Score",
            color="Status",
            text=sil_df["Silhouette Score"].map(lambda s: f"{s:.3f}"),
            color_discrete_map={"Selected (K=4)": PALETTE["navy"], "Candidate": "#CBD5E1"},
            template="plotly_white",
        )
        fig_sil.update_traces(textposition="outside", textfont=dict(size=11, color=PALETTE["ink"]))
        _apply_executive_layout(
            fig_sil,
            title="Silhouette Score across K = 2 to 6",
            xaxis_title="Number of Clusters (K)",
            yaxis_title="Silhouette Score",
            margin=dict(t=60, b=28, l=16, r=16),
        )
        fig_sil.update_layout(
            yaxis_range=[0, max(sil_df["Silhouette Score"].max() * 1.18, 0.5)],
            legend=dict(title_text="", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_sil, width="stretch")

    with col_scatter:
        fig_scatter = px.scatter(
            rfm_df,
            x="frequency",
            y="monetary",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            log_x=True,
            log_y=True,
            opacity=0.68,
            hover_data={
                "customer_id": True,
                "recency": True,
                "frequency": True,
                "monetary": ":$.2f",
                "segment": True,
            },
            template="plotly_white",
        )
        fig_scatter.update_traces(marker=dict(size=7, line=dict(width=0.4, color="#FFFFFF")))
        _apply_executive_layout(
            fig_scatter,
            title="Customer Segments: Frequency vs. Monetary Value (Log-Log)",
            xaxis_title="Order Frequency (log scale)",
            yaxis_title="Total Monetary Spend (USD, log scale)",
            margin=dict(t=60, b=28, l=16, r=16),
        )
        fig_scatter.update_layout(
            yaxis_tickprefix="$",
            legend=dict(title_text="Segment", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_scatter, width="stretch")

    st.markdown("#### Segment Profile Summary & Recommended Marketing Actions")
    summary_df["Recommended Marketing Action"] = summary_df["segment"].map(SEGMENT_ACTIONS)
    display_summary = summary_df[
        [
            "segment",
            "customer_count",
            "mean_recency",
            "mean_frequency",
            "mean_monetary",
            "revenue_share_pct",
            "Recommended Marketing Action",
        ]
    ].rename(
        columns={
            "segment": "Segment",
            "customer_count": "Customer Count",
            "mean_recency": "Avg Recency (Days)",
            "mean_frequency": "Avg Frequency",
            "mean_monetary": "Avg Spend ($)",
            "revenue_share_pct": "Revenue %",
        }
    )

    st.dataframe(
        display_summary.style.format(
            {
                "Customer Count": "{:,}",
                "Avg Recency (Days)": "{:.1f}",
                "Avg Frequency": "{:.2f}",
                "Avg Spend ($)": "${:,.2f}",
                "Revenue %": "{:.2f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )


def render_churn_tab(active_df: pd.DataFrame) -> None:
    """Tab 4: Churn model benchmarks, interactive threshold slider, ROC & feature importance."""
    st.subheader("Customer Churn Prediction (H2 2024 Holdout)")

    try:
        churn_res = get_churn_results(active_df)
    except Exception as exc:
        st.error(f"Could not run churn prediction on this dataset: {exc}")
        return

    y_test: np.ndarray = churn_res["y_test"]
    models_dict: dict[str, dict[str, Any]] = churn_res["models"]
    feat_imp_df: pd.DataFrame = churn_res["feature_importances"]

    st.caption(
        f"Eligible pre-July 2024 customers: **{churn_res['n_customers']:,}** | "
        f"Observed H2 2024 churn rate: **{churn_res['churn_rate'] * 100:.2f}%** | "
        f"Test split size: **{len(y_test):,}** (30% stratified)"
    )

    st.markdown("#### Baseline Model Comparison (Default Threshold = 0.50)")
    bench_rows = []
    for name, m in models_dict.items():
        bench_rows.append(
            {
                "Model": name,
                "AUC": m["auc"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-Score": m["f1_score"],
            }
        )
    bench_df = pd.DataFrame(bench_rows)
    st.dataframe(
        bench_df.style.format(
            {
                "AUC": "{:.4f}",
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-Score": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.markdown("#### Interactive Decision Threshold Analysis")
    ctrl_col1, ctrl_col2 = st.columns((1.4, 1.0))
    with ctrl_col1:
        threshold = st.slider(
            "Classification Probability Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.01,
            help="Customers with predicted churn probability >= threshold are flagged as High-Risk.",
        )
    with ctrl_col2:
        selected_model = st.selectbox(
            "Model for Threshold Diagnostics",
            options=["RandomForestClassifier", "LogisticRegression"],
            index=0,
        )

    y_prob_sel = np.asarray(models_dict[selected_model]["y_prob"], dtype=float)
    y_pred_thresh = (y_prob_sel >= threshold).astype(int)

    acc_t = accuracy_score(y_test, y_pred_thresh)
    prec_t = precision_score(y_test, y_pred_thresh, zero_division=0)
    rec_t = recall_score(y_test, y_pred_thresh, zero_division=0)
    f1_t = f1_score(y_test, y_pred_thresh, zero_division=0)
    high_risk_count = int(y_pred_thresh.sum())
    high_risk_pct = (high_risk_count / len(y_test)) * 100.0

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Precision", f"{prec_t:.3f}")
    m2.metric("Recall", f"{rec_t:.3f}")
    m3.metric("F1-Score", f"{f1_t:.3f}")
    m4.metric("Accuracy", f"{acc_t:.3f}")
    m5.metric("Flagged High-Risk", f"{high_risk_count:,}", delta=f"{high_risk_pct:.1f}% of test", delta_color="off")

    cm = confusion_matrix(y_test, y_pred_thresh, labels=[0, 1])
    cm_col, roc_col, fi_col = st.columns((0.9, 1.05, 1.05))

    with cm_col:
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred Active (0)", "Pred Churn (1)"],
            y=["Actual Active (0)", "Actual Churn (1)"],
            color_continuous_scale=[[0.0, "#F8FAFC"], [0.5, "#93C5FD"], [1.0, "#1E3A8A"]],
            template="plotly_white",
        )
        _apply_executive_layout(
            fig_cm,
            title=f"Confusion Matrix (t={threshold:.2f})",
            xaxis_title="Predicted Label",
            yaxis_title="Actual Label",
            margin=dict(t=52, b=28, l=16, r=16),
        )
        fig_cm.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_cm, width="stretch")

    with roc_col:
        fig_roc = go.Figure()
        roc_colors = {"LogisticRegression": PALETTE["navy"], "RandomForestClassifier": PALETTE["teal"]}
        for name, m in models_dict.items():
            roc = m["roc_curve"]
            fig_roc.add_trace(
                go.Scatter(
                    x=roc["fpr"],
                    y=roc["tpr"],
                    mode="lines",
                    name=f"{name} (AUC={m['auc']:.3f})",
                    line=dict(color=roc_colors.get(name, PALETTE["amber"]), width=2.8),
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Guess",
                line=dict(color="#94A3B8", width=1.5, dash="dash"),
            )
        )
        _apply_executive_layout(
            fig_roc,
            title="ROC Curves (Test Set)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            margin=dict(t=52, b=64, l=16, r=16),
        )
        fig_roc.update_layout(
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_roc, width="stretch")

    with fi_col:
        fi_sorted = feat_imp_df.sort_values("importance", ascending=True)
        fig_fi = px.bar(
            fi_sorted,
            x="importance",
            y="feature",
            orientation="h",
            text=fi_sorted["importance"].map(lambda x: f"{x:.3f}"),
            color_discrete_sequence=[PALETTE["navy"]],
            template="plotly_white",
        )
        fig_fi.update_traces(textposition="outside", textfont=dict(size=11, color=PALETTE["ink"]))
        _apply_executive_layout(
            fig_fi,
            title="Random Forest Feature Importances",
            xaxis_title="Gini Importance",
            yaxis_title="Feature",
            margin=dict(t=52, b=28, l=16, r=28),
        )
        fig_fi.update_layout(xaxis_range=[0, fi_sorted["importance"].max() * 1.24])
        st.plotly_chart(fig_fi, width="stretch")


def render_methodology_tab(active_df: pd.DataFrame) -> None:
    """Tab 5: 5-stage Python CRISP-DM pipeline, dataset schema, and study limitations."""
    st.subheader("Methodology & CRISP-DM Workflow")

    st.markdown("#### End-to-End 5-Stage Analytics Pipeline")
    stages = [
        ("1. Load", "CRISP-DM: Data Understanding", "Ingest 24-month transaction logs or user CSVs; validate types & date bounds."),
        ("2. Clean", "CRISP-DM: Data Preparation", "Aggregate monthly series, engineer RFM & pre-July churn features, apply log1p scaling."),
        ("3. Model", "CRISP-DM: Modeling & Evaluation", "Forecast revenue (4 baselines), cluster via K-Means (K=4), predict churn (LR & RF)."),
        ("4. Visualise", "CRISP-DM: Interactive Analytics", "Deliver Plotly drill-downs, log-log RFM scatter, ROC curves, & threshold tuning."),
        ("5. Business Decision", "CRISP-DM: Deployment", "Prioritize retention budgets for At-risk VIPs and calibrate seasonal inventory."),
    ]
    cols = st.columns(5)
    for col, (title, crisp_phase, desc) in zip(cols, stages):
        with col:
            st.markdown(
                f"""
                <div class="pipeline-stage">
                    <h4>{title}</h4>
                    <p class="crisp-tag">{crisp_phase}</p>
                    <p class="stage-desc">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Dataset Schema")
    schema_df = pd.DataFrame(
        [
            {
                "Column": "customer_id",
                "Data Type": str(active_df["customer_id"].dtype),
                "Description": "Unique customer identifier (0 to 2,999 in simulated dataset).",
                "Example / Range": f"{active_df['customer_id'].min()} – {active_df['customer_id'].max()}",
            },
            {
                "Column": "date",
                "Data Type": "datetime64[ns]",
                "Description": "Transaction calendar date (YYYY-MM-DD).",
                "Example / Range": f"{active_df['date'].min().strftime('%Y-%m-%d')} to {active_df['date'].max().strftime('%Y-%m-%d')}",
            },
            {
                "Column": "category",
                "Data Type": "object / string",
                "Description": "Product department (Electronics, Fashion, Grocery, Home, Beauty).",
                "Example / Range": ", ".join(sorted(active_df["category"].astype(str).unique().tolist())),
            },
            {
                "Column": "qty",
                "Data Type": str(active_df["qty"].dtype),
                "Description": "Number of units purchased in the transaction.",
                "Example / Range": f"{int(active_df['qty'].min())} – {int(active_df['qty'].max())}",
            },
            {
                "Column": "revenue",
                "Data Type": str(active_df["revenue"].dtype),
                "Description": "Total transaction order value in USD.",
                "Example / Range": f"${active_df['revenue'].min():,.2f} – ${active_df['revenue'].max():,.2f}",
            },
        ]
    )
    st.dataframe(schema_df, width="stretch", hide_index=True)

    st.markdown("#### Key Limitations & Ethical Considerations")
    lim_col, eth_col = st.columns(2)
    with lim_col:
        st.warning(
            "**Methodological Limitations**\n"
            "- **Synthetic Data Assumptions:** Simulated log-normal spends and hazard rates simplify real-world macro shocks, stockouts, and promotions.\n"
            "- **Short Forecasting Horizon:** An 18-month training split leaves only one annual observation for July–December, limiting multi-year seasonality estimation.\n"
            "- **Fixed Churn Cutoff:** Labeling inactivity over a 6-month holdout (`2024-07-01` to `2024-12-31`) may misclassify low-frequency seasonal buyers (e.g., annual Electronics purchasers) as churned."
        )
    with eth_col:
        st.info(
            "**Ethical & Governance Considerations**\n"
            "- **Privacy & Minimization:** Customer analytics should rely on pseudonymized `customer_id` tokens without exposing PII.\n"
            "- **Fairness in Retention Targeting:** Automated churn scores and RFM tiers must be audited so promotional discounts do not unfairly exclude demographic or lower-spend segments.\n"
            "- **Transparent Decision Thresholds:** Human-in-the-loop review (via the Tab 4 threshold slider) ensures retention outreach balances intervention cost against false-positive fatigue."
        )


def main() -> None:
    raw_df = load_default_dataset()
    active_df, filtered_df, _ = render_sidebar(raw_df)

    st.title("Retail Business Analytics Dashboard")
    st.caption(
        "End-to-End Descriptive, Predictive & Customer Segmentation Analytics — "
        "Reproducible Pipeline (`random_state=42`)"
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Executive Overview",
            "2. Sales Forecasting",
            "3. RFM Segmentation",
            "4. Churn Prediction",
            "5. Methodology & CRISP-DM",
        ]
    )

    with tab1:
        render_overview_tab(filtered_df)
    with tab2:
        render_forecasting_tab(active_df)
    with tab3:
        render_rfm_tab(active_df)
    with tab4:
        render_churn_tab(active_df)
    with tab5:
        render_methodology_tab(active_df)


if __name__ == "__main__":
    main()
