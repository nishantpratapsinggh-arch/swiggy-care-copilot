"""Part A: Feature engineering for cleaned orders."""
import os
import pandas as pd

MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
DISTANCE_BINS = [0, 2, 5, 8, 15]
DISTANCE_LABELS = ["0-2 km", "2-5 km", "5-8 km", "8+ km"]
NOMINAL_COLS = ["city_tier", "cuisine_category", "payment_mode", "weather"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build model-ready features from cleaned orders without scaling."""
    feat = df.copy()
    feat["order_date"] = pd.to_datetime(feat["order_date"])

    # 1. Date-time features
    feat["order_month"] = feat["order_date"].dt.month
    feat["order_dayofweek"] = feat["order_date"].dt.dayofweek
    feat["is_weekend"] = (feat["order_dayofweek"] >= 5).astype(int)

    # 2. Derived features
    feat["delay_min"] = feat["actual_delivery_min"] - feat["promised_eta_min"]
    feat["delay_ratio"] = feat["delay_min"] / feat["promised_eta_min"]
    feat["value_per_item"] = feat["order_value_inr"] / feat["items_count"]

    # 3. Binned distance_band covering full range (0.4 to 14.0 km)
    feat["distance_band"] = pd.cut(
        feat["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
    )

    # 4. Ordinal encoding for membership_level (Basic < Silver < Gold)
    feat["membership_level_code"] = feat["membership_level"].map(MEMBERSHIP_MAP)

    # 5. One-hot encoding for nominal columns
    feat = pd.get_dummies(feat, columns=NOMINAL_COLS, dtype=int)

    return feat


if __name__ == "__main__":
    clean_df = pd.read_csv("data/processed/orders_clean.csv")
    features_df = build_features(clean_df)
    os.makedirs("data/processed", exist_ok=True)
    features_df.to_csv("data/processed/orders_features.csv", index=False)
    print(f"Features saved: {features_df.shape}")
    print("Missing in distance_band:", int(features_df["distance_band"].isna().sum()))
    print("membership_level_code values:", sorted(features_df["membership_level_code"].unique().tolist()))
