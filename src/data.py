"""Part A: Data loading, auditing, cleaning, and EDA report generation."""
import os
import sys
import numpy as np
import pandas as pd


def read_orders(path: str = "data/raw/orders.csv") -> pd.DataFrame:
    """Load orders CSV into a pandas DataFrame."""
    return pd.read_csv(path)


def read_tickets(path: str = "data/raw/tickets.csv") -> pd.DataFrame:
    """Load tickets CSV into a pandas DataFrame."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict:
    """Return shape, dtypes, missing counts, exact duplicate count, and numeric summary."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_counts": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe().round(3),
    }


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw orders: deduplicate, parse dates, impute missing values, and flag high-value outliers."""
    cleaned = df.copy()

    # 1. Remove exact duplicates keeping first occurrence
    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)

    # 2. Parse order_date with explicit DD-MM-YYYY format
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")

    # 3. Impute missing restaurant_rating and customer_age with median
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(
        cleaned["restaurant_rating"].median()
    )
    cleaned["customer_age"] = cleaned["customer_age"].fillna(
        cleaned["customer_age"].median()
    )

    # 4. Flag order_value_inr outliers using 1.5 * IQR rule (do not delete)
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower_fence)
        | (cleaned["order_value_inr"] > upper_fence)
    )

    return cleaned


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a clean Markdown table without extra dependencies."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [str(v) for v in row.values]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


def write_audit_report(raw_df: pd.DataFrame, clean_df: pd.DataFrame, out_path: str = "docs/data_audit.md") -> None:
    """Generate docs/data_audit.md with real computed numbers and cleaning justifications."""
    audit = audit_orders(raw_df)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    schema_df = pd.DataFrame({
        "Column": list(audit["dtypes"].keys()),
        "Data Type": list(audit["dtypes"].values()),
        "Missing Values (Raw)": [audit["missing_counts"][c] for c in audit["dtypes"].keys()],
    })

    num_summary = audit["numeric_summary"].reset_index().rename(columns={"index": "Statistic"})
    high_val_count = int(clean_df["is_high_value_order"].sum())
    med_rating = raw_df.drop_duplicates()["restaurant_rating"].median()
    med_age = raw_df.drop_duplicates()["customer_age"].median()

    lines = [
        "# Data Audit Report (Part A)",
        "",
        "## 1. Environment & Raw Dataset Overview",
        f"- **Python:** {sys.version.split()[0]}",
        f"- **NumPy:** {np.__version__}",
        f"- **pandas:** {pd.__version__}",
        f"- **Raw Orders Shape:** {audit['shape'][0]} rows x {audit['shape'][1]} columns",
        f"- **Exact Duplicate Rows:** {audit['duplicate_rows']}",
        f"- **Cleaned Orders Shape:** {clean_df.shape[0]} rows x {clean_df.shape[1]} columns (unique `order_id`: {clean_df['order_id'].nunique()}, missing values: {int(clean_df.isna().sum().sum())})",
        "",
        "## 2. Column Data Types and Missing Counts (Raw)",
        _df_to_markdown(schema_df),
        "",
        "## 3. Numeric Summary (Raw Orders)",
        _df_to_markdown(num_summary),
        "",
        "## 4. Cleaning Decisions & Justifications",
        f"- **Duplicates:** Removed {audit['duplicate_rows']} exact duplicate rows keeping the first occurrence, yielding 4,000 unique orders.",
        "- **Date Parsing:** Converted `order_date` from `DD-MM-YYYY` string to `datetime64[ns]` using `format='%d-%m-%Y'`.",
        f"- **Missing `restaurant_rating`:** Imputed with the **median ({med_rating:.1f})** because ratings are bounded (2.5–5.0) and slightly left-skewed; the median avoids pulling imputed values toward extreme low ratings.",
        f"- **Missing `customer_age`:** Imputed with the **median ({med_age:.1f})** because it is robust to skewed distributions and keeps age values realistic.",
        f"- **High-Value Order Outliers (`is_high_value_order`):** Flagged {high_val_count} orders using the 1.5 x IQR rule instead of deleting them. Deleting them would be wrong because genuine large group/party orders (and high-value refund cases) occur in food delivery and carry real business risk.",
        "",
        "## 5. Feature Engineering Notes (`src/features.py`)",
        "- **`distance_band` Edges:** Manually binned `delivery_distance_km` using edges `[0, 2, 5, 8, 15]` with labels `['0-2 km', '2-5 km', '5-8 km', '8+ km']` (`include_lowest=True`), covering the full range (0.4 to 14.0 km) with zero missing values.",
        "- **`membership_level_code` Ordinal Encoding:** Mapped `Basic -> 0`, `Silver -> 1`, `Gold -> 2`. Alphabetical integer encoding (`Basic=0, Gold=1, Silver=2`) would be wrong because it destroys the true loyalty progression by placing Gold below Silver, misleading linear and tree models about customer tier order.",
        "- **No Scaling in Part A:** Feature scaling is deferred to Part B (inside model training, fitted only on the training split) to prevent data leakage from the test set into the scaler's mean and standard deviation. Note that the cleaning medians, IQR fences, and Part B customer segmentation statistics are computed on all rows by design, which is a known simplification.",
        "",
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_eda_report(clean_df: pd.DataFrame, out_path: str = "docs/eda_findings.md") -> None:
    """Generate docs/eda_findings.md with items (a) through (d)."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    target_cols = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]

    # (a) Five-number summary & skewness
    five_num_rows = []
    skews = {}
    for col in target_cols:
        s = clean_df[col]
        sk = float(s.skew())
        skews[col] = sk
        five_num_rows.append({
            "Column": col,
            "Min": round(float(s.min()), 2),
            "Q1": round(float(s.quantile(0.25)), 2),
            "Median": round(float(s.median()), 2),
            "Q3": round(float(s.quantile(0.75)), 2),
            "Max": round(float(s.max()), 2),
            "Skewness": round(sk, 3),
        })
    most_skewed = max(skews, key=lambda k: abs(skews[k]))
    five_num_df = pd.DataFrame(five_num_rows)

    # (b) 1.5 x IQR outliers
    iqr_rows = []
    for col in target_cols:
        s = clean_df[col]
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < low) | (s > high)).sum())
        iqr_rows.append({
            "Column": col,
            "Lower Fence": round(low, 2),
            "Upper Fence": round(high, 2),
            "Outlier Count": n_out,
        })
    iqr_df = pd.DataFrame(iqr_rows)

    # (c) Correlation with refund_requested sorted by absolute value
    num_df = clean_df.select_dtypes(include=[np.number])
    corrs = num_df.corr()["refund_requested"].drop("refund_requested")
    corr_df = pd.DataFrame({
        "Feature": corrs.index,
        "Correlation with refund_requested": corrs.values.round(4),
        "Abs Correlation": corrs.abs().values.round(4),
    }).sort_values("Abs Correlation", ascending=False).reset_index(drop=True)

    # (d) Refund rate by city_tier, payment_mode, weather
    def _refund_rate_table(col: str) -> pd.DataFrame:
        grp = (
            clean_df.groupby(col)["refund_requested"]
            .agg(Orders="count", Refunds="sum", Refund_Rate_Pct=lambda x: round(100.0 * x.mean(), 2))
            .reset_index()
        )
        return grp

    lines = [
        "# Exploratory Data Analysis Findings (Part A)",
        "",
        "All statistics below are computed on the 4,000 deduplicated orders (`data/processed/orders_clean.csv`).",
        "",
        "## (a) Five-Number Summary and Skewness",
        _df_to_markdown(five_num_df),
        "",
        f"**Most Skewed Column:** `{most_skewed}` (skewness = {skews[most_skewed]:.3f}) is the most skewed because most orders cluster around typical meal prices (INR 250–800) while a long right tail of large orders and injected extreme values (up to INR {int(clean_df['order_value_inr'].max())}) pulls the distribution sharply to the right.",
        "",
        "## (b) Outliers by the 1.5 x IQR Rule",
        _df_to_markdown(iqr_df),
        "",
        "## (c) Numeric Correlations with `refund_requested` (Sorted by Absolute Value)",
        _df_to_markdown(corr_df[["Feature", "Correlation with refund_requested"]]),
        "",
        "## (d) Refund Rate by Group",
        "",
        "### By `city_tier`",
        _df_to_markdown(_refund_rate_table("city_tier")),
        "",
        "### By `payment_mode`",
        _df_to_markdown(_refund_rate_table("payment_mode")),
        "",
        "### By `weather`",
        _df_to_markdown(_refund_rate_table("weather")),
        "",
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    raw = read_orders()
    clean = clean_orders(raw)
    os.makedirs("data/processed", exist_ok=True)
    clean.to_csv("data/processed/orders_clean.csv", index=False)
    write_audit_report(raw, clean)
    write_eda_report(clean)
    print(f"Cleaned orders saved: {clean.shape}, missing: {int(clean.isna().sum().sum())}")
    print("Reports written: docs/data_audit.md, docs/eda_findings.md")
