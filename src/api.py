"""Part E: FastAPI service integrating refund-risk ML, NLP ticket classifier, and Policy RAG."""
import os
from typing import Optional
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.predict import predict_refund_risk
from src.nlp import predict_ticket_category
from src.rag import answer_policy_query

PROMPT_PATH = "prompts/care_reply_prompt.md"

app = FastAPI(
    title="Swiggy Care Copilot API",
    description="Unified API for refund-risk prediction, ticket classification, and policy-grounded care replies.",
    version="1.0.0",
)


class OrderInput(BaseModel):
    order_date: str = Field(..., example="15-03-2026")
    order_hour: int = Field(..., ge=0, le=23, example=20)
    city_tier: str = Field(..., example="Tier-2")
    cuisine_category: str = Field(..., example="Biryani")
    membership_level: str = Field(..., example="Silver")
    payment_mode: str = Field(..., example="Wallet")
    weather: str = Field(..., example="Rain")
    items_count: int = Field(..., ge=1, example=5)
    order_value_inr: float = Field(..., gt=0, example=650)
    delivery_distance_km: float = Field(..., gt=0, example=6.5)
    promised_eta_min: int = Field(..., gt=0, example=45)
    actual_delivery_min: int = Field(..., gt=0, example=82)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0, example=3.4)
    customer_age: float = Field(..., ge=18, le=100, example=29)
    customer_tenure_days: int = Field(..., ge=0, example=120)
    orders_last_90d: int = Field(..., ge=0, example=6)
    avg_order_value_inr: float = Field(..., gt=0, example=520)
    segment: Optional[str] = None


class TicketInput(BaseModel):
    ticket_text: str = Field(..., min_length=3, example="My order is 50 minutes late and still not here!")


class PolicyQueryInput(BaseModel):
    query: str = Field(..., min_length=3, example="How long does a UPI refund take?")
    top_k: int = Field(default=3, ge=1, le=5)


class CopilotRequest(BaseModel):
    ticket_text: str = Field(..., min_length=3)
    order: Optional[OrderInput] = None


def _draft_care_reply(ticket_res: dict, rag_res: dict, risk_res: Optional[dict]) -> str:
    """Build a deterministic, policy-grounded reply following prompts/care_reply_prompt.md."""
    cat_label = ticket_res["category"].replace("_", " ")
    lines = [
        f"Hello, we are sorry for the trouble regarding your {cat_label} issue.",
        rag_res["answer"],
    ]
    if risk_res and risk_res.get("is_high_risk"):
        lines.append(
            "Per Policy P12, your order has been flagged as high refund risk and queued for human review before any automated decision."
        )
    elif not rag_res.get("grounded"):
        lines.append("A senior care executive will review your ticket and follow up shortly.")
    return " ".join(lines)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "prompt_template_loaded": os.path.exists(PROMPT_PATH),
    }


@app.post("/predict/refund-risk")
def refund_risk_endpoint(order: OrderInput):
    return predict_refund_risk(order.model_dump())


@app.post("/predict/ticket-category")
def ticket_category_endpoint(ticket: TicketInput):
    return predict_ticket_category(ticket.ticket_text)


@app.post("/rag/policy")
def policy_rag_endpoint(payload: PolicyQueryInput):
    return answer_policy_query(payload.query, top_k=payload.top_k)


@app.post("/copilot/assist")
def copilot_assist_endpoint(req: CopilotRequest):
    ticket_res = predict_ticket_category(req.ticket_text)
    rag_res = answer_policy_query(req.ticket_text, top_k=3)
    risk_res = predict_refund_risk(req.order.model_dump()) if req.order else None

    draft_reply = _draft_care_reply(ticket_res, rag_res, risk_res)
    needs_human_review = bool(
        (risk_res and risk_res.get("is_high_risk")) or (not rag_res.get("grounded"))
    )

    return {
        "ticket_classification": ticket_res,
        "refund_risk": risk_res,
        "policy_rag": {
            "cited_policies": rag_res["cited_policies"],
            "grounded": rag_res["grounded"],
            "answer": rag_res["answer"],
        },
        "needs_human_review": needs_human_review,
        "draft_reply": draft_reply,
    }
