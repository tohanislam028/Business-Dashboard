"""Modular retail business analytics pipeline.

Implements an end-to-end IEEE business analytics case study pipeline:
1. Synthetic retail transaction dataset generation (`generate_data`)
2. Monthly revenue forecasting comparison (`run_forecasting`)
3. RFM customer segmentation with K-Means (`run_rfm_segmentation`)
4. Customer churn prediction with Logistic Regression & Random Forest (`run_churn_prediction`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

CATEGORIES = ("Electronics", "Fashion", "Grocery", "Home", "Beauty")

# Monthly seasonality multipliers (Jan=1 .. Dec=12): Nov-Dec uplift, Jun-Jul dip
SEASONAL_MULTIPLIERS: dict[int, float] = {
    1: 0.92,
    2: 0.90,
    3: 0.96,
    4: 0.98,
    5: 1.00,
    6: 0.80,
    7: 0.78,
    8: 0.95,
    9: 1.02,
    10: 1.06,
    11: 1.38,
    12: 1.55,
}

# Category purchase probabilities and log-normal unit price parameters
# Calibrated so Electronics leads revenue share (~45%), overall AOV ~$122
CATEGORY_SPECS: dict[str, dict[str, float]] = {
    "Electronics": {"prob": 0.178, "log_mu": 5.37, "log_sigma": 0.44, "max_qty": 2, "qty_p": 0.10},
    "Home": {"prob": 0.175, "log_mu": 4.25, "log_sigma": 0.40, "max_qty": 3, "qty_p": 0.22},
    "Fashion": {"prob": 0.250, "log_mu": 3.92, "log_sigma": 0.38, "max_qty": 3, "qty_p": 0.26},
    "Beauty": {"prob": 0.145, "log_mu": 3.55, "log_sigma": 0.36, "max_qty": 3, "qty_p": 0.28},
    "Grocery": {"prob": 0.252, "log_mu": 2.90, "log_sigma": 0.34, "max_qty": 5, "qty_p": 0.40},
}


def generate_data(
    output_path: str | Path = "data/simulated_transactions.csv",
    n_customers: int = 3000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate a synthetic 24-month retail transaction dataset and save to CSV.

    Simulates 3,000 customers (IDs 0..2999) from Jan 2023 through Dec 2024 with
    seasonal uplifts (Nov-Dec), summer dips (Jun-Jul), category-specific log-normal
    pricing, and latent customer archetypes exhibiting realistic churn dynamics.
    """
    rng = np.random.default_rng(random_state)

    months = pd.date_range("2023-01-01", "2024-12-01", freq="MS")
    n_months = len(months)

    # Assign latent behavioral segments to create distinct RFM and churn profiles:
    # 0: Champions (high freq, high spend, very low churn)
    # 1: At-risk high value (moderate-high spend, elevated mid/late-period churn)
    # 2: Occasional (moderate freq, moderate spend, moderate churn)
    # 3: Lapsed low value (low freq, low spend, high early churn)
    segment_probs = [0.22, 0.16, 0.34, 0.28]
    customer_segments = rng.choice(4, size=n_customers, p=segment_probs)

    # Base monthly transaction rates and churn probabilities by latent segment
    base_rates = np.array([0.47, 0.33, 0.245, 0.155])
    monthly_churn_hazards = np.array([0.003, 0.042, 0.018, 0.058])
    spend_multipliers = np.array([1.22, 1.32, 0.88, 0.68])

    # Individual heterogeneity in purchase frequency and onboarding month
    cust_rate = base_rates[customer_segments] * rng.lognormal(mean=0.0, sigma=0.28, size=n_customers)
    cust_spend_mult = spend_multipliers[customer_segments] * rng.lognormal(
        mean=0.0, sigma=0.18, size=n_customers
    )

    # Most customers start in early 2023; ~30% onboard steadily across 2023-2024 to offset churn
    start_month = np.where(
        rng.random(n_customers) < 0.70,
        rng.integers(0, 3, size=n_customers),
        rng.integers(3, 22, size=n_customers),
    )

    # Simulate churn month (24 means active through entire 24-month window)
    churn_month = np.full(n_customers, n_months, dtype=int)
    for cid in range(n_customers):
        seg = customer_segments[cid]
        hazard = monthly_churn_hazards[seg]
        # Start churn risk at least 1 month after onboarding
        for m in range(start_month[cid] + 1, n_months):
            # At-risk high value customers experience higher churn pressure in 2024
            effective_hazard = hazard * (1.7 if (seg == 1 and m >= 12) else 1.0)
            if rng.random() < effective_hazard:
                churn_month[cid] = m
                break

    categories = list(CATEGORIES)
    cat_probs_base = np.array([CATEGORY_SPECS[c]["prob"] for c in categories])

    # Segment-specific category affinity adjustments (keeps overall shares balanced)
    seg_cat_weights = np.array(
        [
            [1.15, 1.00, 0.90, 1.05, 0.95],  # Champions
            [1.28, 0.95, 0.78, 1.12, 0.85],  # At-risk high value
            [0.88, 1.05, 1.08, 0.95, 1.06],  # Occasional
            [0.72, 1.00, 1.25, 0.88, 1.12],  # Lapsed low value
        ]
    )

    records: list[dict[str, Any]] = []

    for m_idx, month_start in enumerate(months):
        days_in_month = month_start.days_in_month
        season_mult = SEASONAL_MULTIPLIERS[month_start.month]
        # Steady organic growth (~1.5% per month) offsetting natural customer attrition
        trend_mult = 1.0 + 0.015 * m_idx

        active_mask = (start_month <= m_idx) & (m_idx < churn_month)
        active_cids = np.flatnonzero(active_mask)
        if len(active_cids) == 0:
            continue

        expected_txns = cust_rate[active_cids] * season_mult * trend_mult
        txn_counts = rng.poisson(expected_txns)

        for cid, count in zip(active_cids, txn_counts):
            if count == 0:
                continue
            seg = customer_segments[cid]
            probs = cat_probs_base * seg_cat_weights[seg]
            probs /= probs.sum()

            chosen_cats = rng.choice(categories, size=count, p=probs)
            days = rng.integers(0, days_in_month, size=count)

            for cat, day_offset in zip(chosen_cats, days):
                spec = CATEGORY_SPECS[cat]
                qty = 1 + int(rng.binomial(int(spec["max_qty"]) - 1, spec["qty_p"]))
                unit_price = rng.lognormal(mean=spec["log_mu"], sigma=spec["log_sigma"])
                revenue = round(float(qty * unit_price * cust_spend_mult[cid]), 2)
                revenue = max(revenue, 1.0)
                tx_date = (month_start + pd.Timedelta(days=int(day_offset))).strftime("%Y-%m-%d")

                records.append(
                    {
                        "customer_id": int(cid),
                        "date": tx_date,
                        "category": str(cat),
                        "qty": qty,
                        "revenue": revenue,
                    }
                )

    df = pd.DataFrame.from_records(records)
    df = df.sort_values(["date", "customer_id"], kind="mergesort").reset_index(drop=True)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def _compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Percentage Error (MAPE) in percentage points."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true_arr - y_pred_arr) / y_true_arr)) * 100.0)


def run_forecasting(df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate monthly revenue and compare 4 forecasting models on 6-month test split.

    Training period: first 18 months (Jan 2023 - Jun 2024).
    Test period: last 6 months (Jul 2024 - Dec 2024).
    """
    work_df = df.copy()
    work_df["date"] = pd.to_datetime(work_df["date"])
    work_df["month"] = work_df["date"].dt.to_period("M")

    all_months = pd.period_range("2023-01", "2024-12", freq="M")
    monthly = (
        work_df.groupby("month")["revenue"]
        .sum()
        .reindex(all_months, fill_value=0.0)
        .reset_index()
    )
    monthly.columns = ["month", "revenue"]
    monthly["month_num"] = monthly["month"].dt.month
    monthly["t"] = np.arange(len(monthly), dtype=float)
    monthly["split"] = np.where(monthly["t"] < 18, "train", "test")

    train_df = monthly.iloc[:18]
    test_df = monthly.iloc[18:]

    y_all = monthly["revenue"].to_numpy(dtype=float)
    y_train = train_df["revenue"].to_numpy(dtype=float)
    y_test = test_df["revenue"].to_numpy(dtype=float)
    t_train = train_df["t"].to_numpy(dtype=float)
    t_test = test_df["t"].to_numpy(dtype=float)

    # a) Seasonal Naive: y_hat[t] = y[t - 12]
    pred_seasonal_naive = y_all[18 - 12 : 24 - 12]

    # b) Training Period Mean
    pred_train_mean = np.full(len(y_test), float(np.mean(y_train)))

    # c) Linear Trend: y_hat = beta_0 + beta_1 * t
    x_trend_train = np.column_stack([np.ones_like(t_train), t_train])
    x_trend_test = np.column_stack([np.ones_like(t_test), t_test])
    beta_trend, *_ = np.linalg.lstsq(x_trend_train, y_train, rcond=None)
    pred_linear_trend = x_trend_test @ beta_trend

    # d) Linear Trend + 11 Monthly Dummy Variables (reference month: January / month 1)
    def _build_trend_seasonal_design(frame: pd.DataFrame) -> np.ndarray:
        t_col = frame["t"].to_numpy(dtype=float)
        dummies = np.column_stack(
            [(frame["month_num"].to_numpy() == m).astype(float) for m in range(2, 13)]
        )
        return np.column_stack([np.ones_like(t_col), t_col, dummies])

    x_ts_train = _build_trend_seasonal_design(train_df)
    x_ts_test = _build_trend_seasonal_design(test_df)
    beta_ts, *_ = np.linalg.lstsq(x_ts_train, y_train, rcond=None)
    pred_trend_seasonal = x_ts_test @ beta_ts

    predictions = {
        "Seasonal Naive": pred_seasonal_naive,
        "Training Mean": pred_train_mean,
        "Linear Trend": pred_linear_trend,
        "Linear Trend + Monthly Dummies": pred_trend_seasonal,
    }

    mape_scores = {
        model_name: _compute_mape(y_test, preds) for model_name, preds in predictions.items()
    }
    best_model = min(mape_scores, key=mape_scores.get)

    forecast_table = test_df[["month", "revenue"]].copy()
    forecast_table["month"] = forecast_table["month"].astype(str)
    for model_name, preds in predictions.items():
        forecast_table[model_name] = np.round(preds, 2)

    monthly_out = monthly[["month", "revenue", "split"]].copy()
    monthly_out["month"] = monthly_out["month"].astype(str)

    return {
        "monthly_revenue": monthly_out,
        "test_forecasts": forecast_table.reset_index(drop=True),
        "mape": mape_scores,
        "best_model": best_model,
    }


def _map_rfm_clusters(rfm_scaled: np.ndarray, labels: np.ndarray) -> dict[int, str]:
    """Dynamically map 4 K-Means clusters to semantic RFM segments via centroids.

    rfm_scaled columns are standardized [recency, frequency, monetary].
    """
    centroids = np.vstack([rfm_scaled[labels == k].mean(axis=0) for k in range(4)])

    # Composite engagement score: lower recency (-r), higher frequency (+f), higher monetary (+m)
    engagement_score = -centroids[:, 0] + centroids[:, 1] + centroids[:, 2]

    champions_id = int(np.argmax(engagement_score))
    lapsed_id = int(np.argmin(engagement_score))

    remaining = [k for k in range(4) if k not in (champions_id, lapsed_id)]
    # Between the two middle clusters, the one with higher monetary centroid is At-risk (high value)
    if centroids[remaining[0], 2] >= centroids[remaining[1], 2]:
        at_risk_id, occasional_id = remaining[0], remaining[1]
    else:
        at_risk_id, occasional_id = remaining[1], remaining[0]

    return {
        champions_id: "Champions",
        at_risk_id: "At-risk (high value)",
        occasional_id: "Occasional",
        lapsed_id: "Lapsed (low value)",
    }


def run_rfm_segmentation(
    df: pd.DataFrame,
    snapshot_date: str = "2025-01-01",
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Perform log-transformed, standardized RFM segmentation using K-Means (K=4)."""
    work_df = df.copy()
    work_df["date"] = pd.to_datetime(work_df["date"])
    snapshot_dt = pd.Timestamp(snapshot_date)

    work_df = work_df[work_df["date"] < snapshot_dt]

    rfm = (
        work_df.groupby("customer_id")
        .agg(
            last_purchase=("date", "max"),
            frequency=("date", "count"),
            monetary=("revenue", "sum"),
        )
        .reset_index()
    )
    rfm["recency"] = (snapshot_dt - rfm["last_purchase"]).dt.days
    rfm = rfm[["customer_id", "recency", "frequency", "monetary"]]

    rfm_log = np.log1p(rfm[["recency", "frequency", "monetary"]].to_numpy(dtype=float))
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_log)

    silhouette_scores: dict[int, float] = {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        cluster_labels = km.fit_predict(rfm_scaled)
        silhouette_scores[k] = float(
            silhouette_score(rfm_scaled, cluster_labels, random_state=random_state)
        )

    final_kmeans = KMeans(n_clusters=4, n_init=10, random_state=random_state)
    final_labels = final_kmeans.fit_predict(rfm_scaled)

    cluster_mapping = _map_rfm_clusters(rfm_scaled, final_labels)
    rfm["cluster"] = final_labels
    rfm["segment"] = rfm["cluster"].map(cluster_mapping)

    total_revenue = float(rfm["monetary"].sum())
    total_customers = len(rfm)

    summary = (
        rfm.groupby("segment")
        .agg(
            customer_count=("customer_id", "count"),
            mean_recency=("recency", "mean"),
            mean_frequency=("frequency", "mean"),
            mean_monetary=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
        )
        .reset_index()
    )
    summary["customer_share_pct"] = (summary["customer_count"] / total_customers) * 100.0
    summary["revenue_share_pct"] = (summary["total_revenue"] / total_revenue) * 100.0

    segment_order = ["Champions", "At-risk (high value)", "Occasional", "Lapsed (low value)"]
    summary["segment"] = pd.Categorical(summary["segment"], categories=segment_order, ordered=True)
    summary = summary.sort_values("segment").reset_index(drop=True)
    summary["segment"] = summary["segment"].astype(str)

    return {
        "silhouette_scores": silhouette_scores,
        "cluster_mapping": cluster_mapping,
        "segment_summary": summary,
        "rfm_customers": rfm,
    }


def _evaluate_binary_classifier(
    model_name: str,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Compute ROC coordinates, AUC, and classification metrics for a binary model."""
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    return {
        "model": model_name,
        "roc_curve": {"fpr": fpr, "tpr": tpr, "thresholds": thresholds},
        "auc": float(roc_auc_score(y_test, y_prob)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "y_prob": y_prob,
    }


def run_churn_prediction(
    df: pd.DataFrame,
    cutoff_date: str = "2024-07-01",
    end_date: str = "2024-12-31",
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Predict H2 2024 customer churn from pre-July 2024 behavioral features."""
    work_df = df.copy()
    work_df["date"] = pd.to_datetime(work_df["date"])

    cutoff_dt = pd.Timestamp(cutoff_date)
    end_dt = pd.Timestamp(end_date)

    pre_df = work_df[work_df["date"] < cutoff_dt]
    post_df = work_df[(work_df["date"] >= cutoff_dt) & (work_df["date"] <= end_dt)]

    features_df = (
        pre_df.groupby("customer_id")
        .agg(
            first_purchase=("date", "min"),
            last_purchase=("date", "max"),
            frequency=("date", "count"),
            total_spend=("revenue", "sum"),
            num_categories=("category", "nunique"),
        )
        .reset_index()
    )
    features_df["recency"] = (cutoff_dt - features_df["last_purchase"]).dt.days
    features_df["tenure"] = (cutoff_dt - features_df["first_purchase"]).dt.days
    features_df["aov"] = features_df["total_spend"] / features_df["frequency"]

    active_post_ids = set(post_df["customer_id"].unique())
    features_df["churn"] = (~features_df["customer_id"].isin(active_post_ids)).astype(int)

    feature_cols = ["recency", "tenure", "frequency", "total_spend", "aov", "num_categories"]
    X = features_df[feature_cols]
    y = features_df["churn"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )

    log_reg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    log_reg.fit(X_train, y_train)
    lr_pred = log_reg.predict(X_test)
    lr_prob = log_reg.predict_proba(X_test)[:, 1]

    rf_clf = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        random_state=random_state,
    )
    rf_clf.fit(X_train, y_train)
    rf_pred = rf_clf.predict(X_test)
    rf_prob = rf_clf.predict_proba(X_test)[:, 1]

    feature_importances = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": rf_clf.feature_importances_,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)

    return {
        "n_customers": len(features_df),
        "churn_rate": float(y.mean()),
        "y_test": y_test,
        "models": {
            "LogisticRegression": _evaluate_binary_classifier(
                "LogisticRegression", y_test, lr_pred, lr_prob
            ),
            "RandomForestClassifier": _evaluate_binary_classifier(
                "RandomForestClassifier", y_test, rf_pred, rf_prob
            ),
        },
        "feature_importances": feature_importances,
    }


def main() -> None:
    """Run all 4 pipeline stages and print a concise summary report."""
    df = generate_data(output_path="data/simulated_transactions.csv", random_state=RANDOM_STATE)
    total_rev = df["revenue"].sum()
    aov = df["revenue"].mean()
    elec_share = df.loc[df["category"] == "Electronics", "revenue"].sum() / total_rev * 100.0

    print("=== 1. Synthetic Retail Dataset ===")
    print(f"Transactions: {len(df):,} | Customers: {df['customer_id'].nunique():,}")
    print(f"Total Revenue: ${total_rev:,.2f} | Mean Order Value: ${aov:,.2f}")
    print(f"Electronics Revenue Share: {elec_share:.2f}%")
    print("Category Share (%):")
    cat_shares = (df.groupby("category")["revenue"].sum() / total_rev * 100.0).round(2)
    print(cat_shares.to_string())

    forecast_res = run_forecasting(df)
    print("\n=== 2. Monthly Sales Forecasting (Test MAPE %) ===")
    for model_name, mape in forecast_res["mape"].items():
        print(f"  {model_name}: {mape:.2f}%")
    print(f"Best Model: {forecast_res['best_model']}")

    rfm_res = run_rfm_segmentation(df, snapshot_date="2025-01-01", random_state=RANDOM_STATE)
    print("\n=== 3. RFM Customer Segmentation ===")
    print("Silhouette Scores:")
    for k, score in rfm_res["silhouette_scores"].items():
        print(f"  K={k}: {score:.4f}")
    print("\nCluster Summary (K=4):")
    print(rfm_res["segment_summary"].round(2).to_string(index=False))

    churn_res = run_churn_prediction(df, random_state=RANDOM_STATE)
    print("\n=== 4. Customer Churn Prediction ===")
    print(
        f"Eligible Customers (<2024-07-01): {churn_res['n_customers']:,} | "
        f"Churn Rate: {churn_res['churn_rate'] * 100:.2f}%"
    )
    for model_name, metrics in churn_res["models"].items():
        print(
            f"  {model_name}: AUC={metrics['auc']:.4f}, "
            f"Acc={metrics['accuracy']:.4f}, "
            f"Prec={metrics['precision']:.4f}, "
            f"Rec={metrics['recall']:.4f}, "
            f"F1={metrics['f1_score']:.4f}"
        )
    print("\nRandom Forest Feature Importances:")
    print(churn_res["feature_importances"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
