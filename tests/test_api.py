"""Automated smoke tests for the Swiggy Care Copilot FastAPI service."""
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["prompt_template_loaded"] is True


def test_ticket_category():
    res = client.post(
        "/predict/ticket-category",
        json={"ticket_text": "My order arrived 50 minutes late and food is cold."},
    )
    assert res.status_code == 200
    body = res.json()
    assert "category" in body and "confidence" in body


def test_policy_rag():
    res = client.post(
        "/rag/policy",
        json={"query": "How long does a UPI refund take?", "top_k": 3},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["grounded"] is True
    assert "P02" in body["cited_policies"]


def test_copilot_assist_high_risk():
    payload = {
        "ticket_text": "My order is 45 minutes late!",
        "order": {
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
        },
    }
    res = client.post("/copilot/assist", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["refund_risk"]["is_high_risk"] is True
    assert body["needs_human_review"] is True
    assert "P01" in body["policy_rag"]["cited_policies"]


if __name__ == "__main__":
    test_health()
    test_ticket_category()
    test_policy_rag()
    test_copilot_assist_high_risk()
    print("All API smoke tests passed!")
