"""Unit tests for core ML, NLP, and RAG pipeline modules."""
from src.nlp import clean_ticket_text, predict_ticket_category
from src.rag import retrieve_policies


def test_clean_ticket_text():
    raw = "Order #ORD12345 is late! Visit https://swiggy.com @support #delay"
    cleaned = clean_ticket_text(raw)
    assert "ord12345" not in cleaned
    assert "http" not in cleaned
    assert "@" not in cleaned
    assert "late" in cleaned


def test_ticket_prediction_structure():
    res = predict_ticket_category("Missing biryani from my delivered order")
    assert isinstance(res["category"], str)
    assert 0.0 <= res["confidence"] <= 1.0


def test_rag_retrieval_top_k():
    hits = retrieve_policies("UPI refund timeline", top_k=3)
    assert len(hits) == 3
    assert hits[0]["policy_id"] == "P02"


if __name__ == "__main__":
    test_clean_ticket_text()
    test_ticket_prediction_structure()
    test_rag_retrieval_top_k()
    print("All pipeline unit tests passed!")
