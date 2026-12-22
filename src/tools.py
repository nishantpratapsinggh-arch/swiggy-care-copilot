"""Part E: Four plain Python care-agent tools returning dictionaries."""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Optional

import pandas as pd

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDERS_CLEAN_PATH = os.path.join("data", "processed", "orders_clean.csv")
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")

_ORDERS_DF: Optional[pd.DataFrame] = None


def _get_orders_df() -> pd.DataFrame:
    global _ORDERS_DF
    if _ORDERS_DF is None:
        _ORDERS_DF = pd.read_csv(ORDERS_CLEAN_PATH)
    return _ORDERS_DF


def _validate_order_id(order_id: Any) -> Optional[str]:
    if not isinstance(order_id, str):
        return f"Malformed order ID '{order_id}'. Expected format ORD followed by 6 digits (e.g., ORD000266)."
    oid = order_id.strip()
    if not ORDER_ID_RE.match(oid):
        return f"Malformed order ID '{order_id}'. Expected format ORD followed by 6 digits (e.g., ORD000266)."
    return None


def get_order_details(order_id: str) -> Dict[str, Any]:
    """Look up an order in data/processed/orders_clean.csv and return key delivery and billing fields."""
    err = _validate_order_id(order_id)
    if err:
        return {"error": err}

    oid = order_id.strip()
    df = _get_orders_df()
    match = df.loc[df["order_id"] == oid]
    if match.empty:
        return {"error": f"Order '{oid}' was not found in our records."}

    row = match.iloc[0]
    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    delay_min = actual - promised

    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": int(delay_min),
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> Dict[str, Any]:
    """Apply policy P01 exactly (>=60 min: INR 100; >=30 min: INR 50; otherwise INR 0)."""
    details = get_order_details(order_id)
    if "error" in details:
        return details

    delay = int(details["delay_min"])
    if delay >= 60:
        amount = 100
    elif delay >= 30:
        amount = 50
    else:
        amount = 0

    return {
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> Dict[str, Any]:
    """Build Part A features for order_id, score with models/model_v2.pkl, and compare against RISK_THRESHOLD."""
    err = _validate_order_id(order_id)
    if err:
        return {"error": err}

    oid = order_id.strip()
    df = _get_orders_df()
    match = df.loc[df["order_id"] == oid]
    if match.empty:
        return {"error": f"Order '{oid}' was not found in our records."}

    row_dict = match.iloc[0].drop(labels=["refund_requested"], errors="ignore").to_dict()
    prob = float(predict_one(row_dict, version="v2"))
    return {
        "order_id": oid,
        "refund_probability": round(prob, 6),
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str) -> Dict[str, Any]:
    """Retrieve the top-3 relevant Swiggy Care policy chunks from Part D."""
    hits = retrieve(str(query), k=3)
    return {
        "query": str(query),
        "results": hits,
        "top_policy_id": hits[0]["policy_id"] if hits else None,
        "top_score": float(hits[0]["score"]) if hits else 0.0,
    }
