"""Part B & Part F: Standalone single-record and batch inference for refund risk."""
from __future__ import annotations

import os
import re
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from src.features import build_features

MODEL_V1_PATH = os.path.join("models", "model_v1.pkl")
MODEL_V2_PATH = os.path.join("models", "model_v2.pkl")
SEGMENTER_PATH = os.path.join("models", "segmenter.pkl")
CUSTOMER_SEGMENTS_PATH = os.path.join("data", "processed", "customer_segments.csv")
RISK_THRESHOLD = 0.2

_MODEL_CACHE: Dict[str, dict] = {}
_SEGMENTER_BUNDLE = None
_CUSTOMER_SEG_MAP: Dict[str, str] | None = None


def load_model(version: str = "v2") -> dict:
    """Load serialized model bundle for version 'v1' or 'v2' using joblib."""
    key = version.strip().lower()
    if key in ("v1", "model_v1", "model_v1.pkl"):
        path = MODEL_V1_PATH
        cache_key = "v1"
    elif key in ("v2", "model_v2", "model_v2.pkl"):
        path = MODEL_V2_PATH
        cache_key = "v2"
    else:
        raise ValueError(f"Unknown model version '{version}'. Expected 'v1' or 'v2'.")

    if cache_key not in _MODEL_CACHE:
        _MODEL_CACHE[cache_key] = joblib.load(path)
    return _MODEL_CACHE[cache_key]


def _load_segment_lookup() -> Tuple[Dict[str, str], dict]:
    global _CUSTOMER_SEG_MAP, _SEGMENTER_BUNDLE
    if _CUSTOMER_SEG_MAP is None:
        seg_df = pd.read_csv(CUSTOMER_SEGMENTS_PATH)
        _CUSTOMER_SEG_MAP = dict(zip(seg_df["customer_id"].astype(str), seg_df["segment"].astype(str)))
    if _SEGMENTER_BUNDLE is None:
        _SEGMENTER_BUNDLE = joblib.load(SEGMENTER_PATH)
    return _CUSTOMER_SEG_MAP, _SEGMENTER_BUNDLE


def _normalize_order_dates(series: pd.Series) -> pd.Series:
    """Ensure order_date strings parse cleanly in build_features whether ISO or DD-MM-YYYY."""
    def _conv(val):
        s = str(val).strip()
        if re.fullmatch(r"\d{2}-\d{2}-\d{4}", s):
            return pd.to_datetime(s, format="%d-%m-%Y").strftime("%Y-%m-%d")
        return s

    return series.map(_conv)


def _attach_segments(df: pd.DataFrame) -> pd.DataFrame:
    seg_map, seg_bundle = _load_segment_lookup()
    out = df.copy()
    seg_cols = seg_bundle["cols"]

    assigned = []
    for _, row in out.iterrows():
        if "segment" in out.columns and pd.notna(row.get("segment")) and str(row.get("segment")).strip():
            assigned.append(str(row["segment"]))
            continue
        cid = str(row.get("customer_id", "")).strip()
        if cid in seg_map:
            assigned.append(seg_map[cid])
        else:
            seg_input = pd.DataFrame([[row[c] for c in seg_cols]], columns=seg_cols)
            seg_scaled = seg_bundle["scaler"].transform(seg_input)
            cluster_id = int(seg_bundle["kmeans"].predict(seg_scaled)[0])
            assigned.append(str(seg_bundle["name_map"][cluster_id]))

    out["segment"] = assigned
    return out


def _prepare_model_matrix(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    work = df.copy()
    if "order_date" in work.columns:
        work["order_date"] = _normalize_order_dates(work["order_date"])
    if "is_high_value_order" not in work.columns:
        work["is_high_value_order"] = work["order_value_inr"] > 1200

    feat = build_features(work)
    feat = _attach_segments(feat)
    feat = pd.get_dummies(feat, columns=["segment"], dtype=int)
    X = feat.reindex(columns=feature_cols, fill_value=0).astype(np.float64)
    return X


def predict_one(order_dict: dict, version: str = "v2") -> float:
    """Predict refund-risk probability for a single cleaned-order dictionary."""
    bundle = load_model(version)
    df = pd.DataFrame([dict(order_dict)])
    X = _prepare_model_matrix(df, bundle["feature_cols"])
    prob = float(bundle["model"].predict_proba(X)[0, 1])
    return prob


def predict_batch(input_csv: str, output_csv: str, version: str = "v2") -> pd.DataFrame:
    """Predict refund-risk probabilities and flags for a CSV of cleaned orders."""
    bundle = load_model(version)
    df = pd.read_csv(input_csv)
    X = _prepare_model_matrix(df, bundle["feature_cols"])
    probs = bundle["model"].predict_proba(X)[:, 1].astype(np.float64)
    flags = probs >= RISK_THRESHOLD

    out = pd.DataFrame(
        {
            "order_id": df["order_id"] if "order_id" in df.columns else np.arange(len(df)),
            "customer_id": df["customer_id"] if "customer_id" in df.columns else "",
            "refund_probability": probs,
            "is_high_risk": flags,
        }
    )
    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out.to_csv(output_csv, index=False)
    return out


def predict_refund_risk(order: dict, version: str = "v2") -> dict:
    """Backward-compatible wrapper returning probability, flag, threshold, and segment."""
    bundle = load_model(version)
    df = pd.DataFrame([dict(order)])
    df_with_seg = _attach_segments(df)
    prob = predict_one(order, version=version)
    threshold = float(bundle.get("threshold", RISK_THRESHOLD))
    return {
        "refund_probability": round(prob, 4),
        "is_high_risk": bool(prob >= threshold),
        "risk_threshold": threshold,
        "segment": str(df_with_seg["segment"].iloc[0]),
        "model_version": bundle.get("version", version),
    }


if __name__ == "__main__":
    m1 = load_model("v1")
    m2 = load_model("v2")
    print("Loaded models:", m1.get("version", "v1"), "and", m2.get("version", "v2"), "| RISK_THRESHOLD:", RISK_THRESHOLD)

    clean_path = os.path.join("data", "processed", "orders_clean.csv")
    out_path = os.path.join("data", "processed", "orders_predictions.csv")
    batch_df = predict_batch(clean_path, out_path)

    sample_20 = pd.read_csv(clean_path).head(20).drop(columns=["refund_requested"])
    single_probs = np.array([predict_one(r.to_dict()) for _, r in sample_20.iterrows()], dtype=np.float64)
    batch_probs = batch_df["refund_probability"].head(20).to_numpy(dtype=np.float64)
    max_diff = float(np.max(np.abs(single_probs - batch_probs)))
    print(f"Batch rows: {len(batch_df)} | Max |predict_one - predict_batch| on 20 orders: {max_diff:.2e}")
    assert max_diff < 1e-9, f"Mismatch exceeded 1e-9: {max_diff}"
    print("predict_one and predict_batch agreement verified (< 1e-9)!")
