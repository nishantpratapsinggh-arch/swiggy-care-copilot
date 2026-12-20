"""Part B: Standalone inference module for refund-risk prediction."""
import joblib
import pandas as pd

MODEL_PATH = "models/model_v2.pkl"
SEGMENTER_PATH = "models/segmenter.pkl"
RISK_THRESHOLD = 0.2

MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
NOMINAL_COLS = ["city_tier", "cuisine_category", "payment_mode", "weather", "segment"]

_MODEL_BUNDLE = None
_SEGMENTER_BUNDLE = None


def _load_artifacts():
    global _MODEL_BUNDLE, _SEGMENTER_BUNDLE
    if _MODEL_BUNDLE is None:
        _MODEL_BUNDLE = joblib.load(MODEL_PATH)
    if _SEGMENTER_BUNDLE is None:
        _SEGMENTER_BUNDLE = joblib.load(SEGMENTER_PATH)
    return _MODEL_BUNDLE, _SEGMENTER_BUNDLE


def predict_refund_risk(order: dict) -> dict:
    """Predict refund probability and high-risk flag for a single order dict."""
    model_bundle, seg_bundle = _load_artifacts()
    model = model_bundle["model"]
    feature_cols = model_bundle["feature_cols"]
    threshold = float(model_bundle.get("threshold", RISK_THRESHOLD))

    row = dict(order)

    # 1. Assign customer segment using saved K-Means segmenter if not provided
    if not row.get("segment"):
        seg_cols = seg_bundle["cols"]
        seg_input = pd.DataFrame([[row[c] for c in seg_cols]], columns=seg_cols)
        seg_scaled = seg_bundle["scaler"].transform(seg_input)
        cluster_id = int(seg_bundle["kmeans"].predict(seg_scaled)[0])
        row["segment"] = seg_bundle["name_map"][cluster_id]

    df = pd.DataFrame([row])

    # 2. Date features
    if "order_date" in df.columns:
        dt = pd.to_datetime(df["order_date"], dayfirst=True, errors="coerce")
        df["order_month"] = dt.dt.month.fillna(1).astype(int)
        df["order_dayofweek"] = dt.dt.dayofweek.fillna(0).astype(int)
    else:
        df["order_month"] = int(row.get("order_month", 1))
        df["order_dayofweek"] = int(row.get("order_dayofweek", 0))
    df["is_weekend"] = (df["order_dayofweek"] >= 5).astype(int)

    # 3. Derived numeric features
    df["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    df["delay_ratio"] = df["delay_min"] / df["promised_eta_min"]
    df["value_per_item"] = df["order_value_inr"] / df["items_count"]
    df["is_high_value_order"] = int(row.get("is_high_value_order", row["order_value_inr"] > 1200))
    df["membership_level_code"] = df["membership_level"].map(MEMBERSHIP_MAP).fillna(0).astype(int)

    # 4. One-hot encode nominal columns and align with training feature columns
    df = pd.get_dummies(df, columns=NOMINAL_COLS, dtype=int)
    X = df.reindex(columns=feature_cols, fill_value=0)

    prob = float(model.predict_proba(X)[0, 1])
    return {
        "refund_probability": round(prob, 4),
        "is_high_risk": bool(prob >= threshold),
        "risk_threshold": threshold,
        "segment": row["segment"],
        "model_version": model_bundle.get("version", "v2"),
    }


if __name__ == "__main__":
    sample_order = {
        "order_date": "15-03-2026",
        "order_hour": 20,
        "city_tier": "Tier-2",
        "cuisine_category": "Biryani",
        "membership_level": "Silver",
        "payment_mode": "Wallet",
        "weather": "Rain",
        "items_count": 5,
        "order_value_inr": 650,
        "delivery_distance_km": 6.5,
        "promised_eta_min": 45,
        "actual_delivery_min": 82,
        "restaurant_rating": 3.4,
        "customer_age": 29,
        "customer_tenure_days": 120,
        "orders_last_90d": 6,
        "avg_order_value_inr": 520,
    }
    result = predict_refund_risk(sample_order)
    print("Sample prediction:", result)
