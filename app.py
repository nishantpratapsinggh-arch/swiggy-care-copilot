"""Part F: FastAPI application exposing /health, /predict-risk, /triage, and /ask."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"
SESSIONS: Dict[str, Memory] = {}

app = FastAPI(
    title="Swiggy Care Copilot API",
    version="1.0.0",
    description="Local FastAPI service for refund-risk scoring, ticket triage, and the care agent.",
)


class PredictRiskRequest(BaseModel):
    order_id: str = Field(default="ORD000001", min_length=1)
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=8)
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal[
        "North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"
    ]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., gt=0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., gt=0)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0)
    customer_age: float = Field(..., ge=18, le=100)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0)
    is_high_value_order: Optional[bool] = None


class TriageRequest(BaseModel):
    ticket_text: str = Field(..., min_length=1)

    @field_validator("ticket_text")
    @classmethod
    def non_blank_ticket(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("ticket_text must not be empty or whitespace-only.")
        return v.strip()


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)

    @field_validator("message", "session_id")
    @classmethod
    def non_blank_field(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Field must not be empty or whitespace-only.")
        return v.strip()


@app.get("/health")
def health() -> Dict[str, Any]:
    """Return service status and active refund-risk model version."""
    bundle = load_model(MODEL_VERSION)
    return {
        "status": "ok",
        "model_version": bundle.get("version", MODEL_VERSION),
        "risk_threshold": RISK_THRESHOLD,
    }


@app.post("/predict-risk")
def predict_risk(payload: PredictRiskRequest) -> Dict[str, Any]:
    """Score refund risk for a single cleaned order record."""
    order_dict = payload.model_dump()
    if order_dict.get("is_high_value_order") is None:
        order_dict.pop("is_high_value_order", None)
    prob = float(predict_one(order_dict, version=MODEL_VERSION))
    return {
        "refund_probability": round(prob, 6),
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
        "model_version": MODEL_VERSION,
    }


@app.post("/triage")
def triage(payload: TriageRequest) -> Dict[str, Any]:
    """Classify an incoming support ticket into one of the six care queues."""
    category, confidence = classify_ticket(payload.ticket_text)
    return {"category": category, "confidence": confidence}


@app.post("/ask")
def ask(payload: AskRequest) -> Dict[str, Any]:
    """Run the stateful care agent for a given session_id."""
    if payload.session_id not in SESSIONS:
        SESSIONS[payload.session_id] = Memory()
    session = SESSIONS[payload.session_id]
    result = run_agent(payload.message, session)
    return {
        "session_id": payload.session_id,
        "answer": result["answer"],
        "trace": result["trace"],
    }


def _http_call(method: str, url: str, payload: Optional[dict] = None) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            status = resp.status
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        status = exc.code
        body = json.loads(exc.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {"status": status, "elapsed_ms": round(elapsed_ms, 2), "response": body}


def generate_api_log() -> None:
    """Start local uvicorn server, log real HTTP calls and batch-vs-realtime timings to docs/api_log.md."""
    start_cmd = "uvicorn app:app --host 127.0.0.1 --port 8000"
    base_url = "http://127.0.0.1:8000"

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        # Wait for local server readiness
        ready = False
        for _ in range(60):
            try:
                res = _http_call("GET", f"{base_url}/health")
                if res["status"] == 200:
                    health_res = res
                    ready = True
                    break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("Local uvicorn server did not start within 30 seconds.")

        # Warm-up calls so first-call model loading does not distort test logs
        _http_call("POST", f"{base_url}/triage", {"ticket_text": "warmup late order"})

        clean_path = os.path.join("data", "processed", "orders_clean.csv")
        clean_df = pd.read_csv(clean_path)

        ord_high = clean_df.loc[clean_df["order_id"] == "ORD000266"].iloc[0].drop("refund_requested").to_dict()
        ord_low = clean_df.loc[clean_df["order_id"] == "ORD000002"].iloc[0].drop("refund_requested").to_dict()
        ord_invalid = dict(ord_low)
        ord_invalid["order_value_inr"] = -500
        ord_invalid["city_tier"] = "Tier-9"

        # 3 requests per POST endpoint (2 valid + 1 invalid rejection)
        endpoints_plan = [
            (
                "POST /predict-risk",
                f"{base_url}/predict-risk",
                [
                    ("Valid High-Risk Order (`ORD000266`)", ord_high, 200),
                    ("Valid Low-Risk Order (`ORD000002`)", ord_low, 200),
                    ("Invalid Payload (negative order value & bad `city_tier`)", ord_invalid, 422),
                ],
            ),
            (
                "POST /triage",
                f"{base_url}/triage",
                [
                    ("Valid Late Delivery Ticket", {"ticket_text": "My order has not arrived and it is 50 minutes late."}, 200),
                    ("Valid Payment Failure Ticket", {"ticket_text": "UPI money debited from bank but order not confirmed."}, 200),
                    ("Invalid Payload (blank whitespace `ticket_text`)", {"ticket_text": "   "}, 422),
                ],
            ),
            (
                "POST /ask",
                f"{base_url}/ask",
                [
                    ("Valid Order Delay Query", {"message": "ORD000266 was delivered so late, what do I get?", "session_id": "demo-01"}, 200),
                    ("Valid Policy Question", {"message": "How long does a card refund take?", "session_id": "demo-01"}, 200),
                    ("Invalid Payload (empty `message` and `session_id`)", {"message": "", "session_id": ""}, 422),
                ],
            ),
        ]

        sections_md: List[str] = []
        sections_md.append(
            f"## 1. Server Start-Up Command & Health Check\n\n"
            f"Exact command used to start the local server:\n"
            f"```bash\n{start_cmd}\n```\n\n"
            f"**`GET /health`** — HTTP `{health_res['status']}` | Response time: **`{health_res['elapsed_ms']} ms`**\n"
            f"```json\n{json.dumps(health_res['response'], indent=2)}\n```\n"
        )

        sections_md.append("## 2. Live Local POST Request & Response Logs\n")
        for title, url, cases in endpoints_plan:
            sections_md.append(f"### {title}\n")
            for idx, (label, payload, expected_code) in enumerate(cases, start=1):
                res = _http_call("POST", url, payload)
                assert res["status"] == expected_code, (
                    f"{title} case {idx} expected {expected_code}, got {res['status']}: {res['response']}"
                )
                sections_md.append(
                    f"#### Case {idx}: {label}\n"
                    f"- **HTTP Status:** `{res['status']}`\n"
                    f"- **Response Time:** **`{res['elapsed_ms']} ms`**\n\n"
                    f"**Request JSON:**\n```json\n{json.dumps(payload, indent=2)}\n```\n\n"
                    f"**Response JSON:**\n```json\n{json.dumps(res['response'], indent=2)}\n```\n"
                )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    # Batch versus real-time benchmark (src/predict.py)
    clean_path = os.path.join("data", "processed", "orders_clean.csv")
    out_csv = os.path.join("data", "processed", "orders_predictions.csv")
    clean_df = pd.read_csv(clean_path)

    # Warm-up one call
    sample_100 = clean_df.head(100).drop(columns=["refund_requested"]).to_dict(orient="records")
    _ = predict_one(sample_100[0])

    t0 = time.perf_counter()
    one_probs_100 = [predict_one(rec) for rec in sample_100]
    t1 = time.perf_counter()
    realtime_total_ms = (t1 - t0) * 1000.0
    realtime_avg_ms = realtime_total_ms / 100.0

    tb0 = time.perf_counter()
    batch_df = predict_batch(clean_path, out_csv)
    tb1 = time.perf_counter()
    batch_total_ms = (tb1 - tb0) * 1000.0
    batch_per_order_ms = batch_total_ms / len(batch_df)

    # Agreement check on 20 orders (in-memory < 1e-9, re-read CSV < 1e-6)
    one_20 = np.asarray(one_probs_100[:20], dtype=np.float64)
    batch_mem_20 = batch_df["refund_probability"].head(20).to_numpy(dtype=np.float64)
    reread_20 = pd.read_csv(out_csv)["refund_probability"].head(20).to_numpy(dtype=np.float64)
    diff_mem = float(np.max(np.abs(one_20 - batch_mem_20)))
    diff_csv = float(np.max(np.abs(one_20 - reread_20)))
    assert diff_mem < 1e-9, f"In-memory diff >= 1e-9: {diff_mem}"
    assert diff_csv < 1e-6, f"CSV diff >= 1e-6: {diff_csv}"

    speedup = realtime_avg_ms / batch_per_order_ms if batch_per_order_ms > 0 else 0.0

    bench_md = f"""## 3. Batch versus Real-Time Prediction (`src/predict.py`)

| Mode | Workload | Total Time (ms) | Per-Order Time (ms) |
| --- | --- | --- | --- |
| Real-time (`predict_one`) | 100 sequential calls | {realtime_total_ms:.2f} | {realtime_avg_ms:.4f} |
| Batch (`predict_batch`) | 1 call over {len(batch_df):,} orders | {batch_total_ms:.2f} | {batch_per_order_ms:.4f} |

- **Speed-up per order (Batch vs Real-Time):** **{speedup:.1f}x faster** in batch mode.
- **Consistency verification (20 orders):**
  - Max `|predict_one - predict_batch|` in memory = **`{diff_mem:.2e}`** (strictly `< 1e-9`).
  - Max `|predict_one - predict_batch|` after CSV write/re-read = **`{diff_csv:.2e}`** (strictly `< 1e-6`).

### When to Use Each Mode
- **Real-time (`predict_one` via `/predict-risk` and `/ask`):** Use during live customer support chats and incoming ticket triage, where an agent or copilot needs an immediate refund-risk score for one specific order within milliseconds before deciding whether to trigger human review (Policy P12).
- **Batch (`predict_batch`):** Use for scheduled offline operations—such as a nightly or hourly job scoring all delivered orders to generate a proactive outreach list for care managers and to feed weekly drift-monitoring dashboards—because vectorised feature building and inference amortise overhead across thousands of orders at a fraction of the per-order latency.
"""

    full_md = "# API Request Log & Serving Benchmark (Part F)\n\n" + "\n".join(sections_md) + "\n" + bench_md
    os.makedirs("docs", exist_ok=True)
    with open(os.path.join("docs", "api_log.md"), "w", encoding="utf-8") as f:
        f.write(full_md)

    print("Saved docs/api_log.md successfully!")
    print(f"Real-time avg (100 calls): {realtime_avg_ms:.4f} ms/order")
    print(f"Batch total (4000 orders): {batch_total_ms:.2f} ms ({batch_per_order_ms:.4f} ms/order, {speedup:.1f}x faster)")
    print(f"Agreement (20 orders): in-memory={diff_mem:.2e}, csv={diff_csv:.2e}")


if __name__ == "__main__":
    generate_api_log()
