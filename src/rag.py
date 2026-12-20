"""Part D: Local semantic policy retrieval (RAG) using sentence-transformers."""
import os
import re
import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

POLICY_PATH = "data/raw/policies.md"
INDEX_PATH = "models/policy_index.pkl"
REPORT_PATH = "docs/rag_report.md"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
MIN_SIMILARITY = 0.30

_RAG_BUNDLE = None
_EMBED_MODEL = None


def parse_policies(path: str = POLICY_PATH) -> list[dict]:
    """Split policies.md into structured chunks by '## PXX - Title' headings."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    pattern = re.compile(r"^##\s+(P\d+)\s*-\s*(.+)$", re.MULTILINE)
    matches = list(pattern.finditer(text))
    chunks = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        policy_id = m.group(1).strip()
        title = m.group(2).strip()
        chunks.append({
            "policy_id": policy_id,
            "title": title,
            "text": body,
            "full_text": f"{policy_id} - {title}: {body}",
        })
    return chunks


def _get_embedder(model_name: str = EMBED_MODEL_NAME) -> SentenceTransformer:
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        _EMBED_MODEL = SentenceTransformer(model_name)
    return _EMBED_MODEL


def build_policy_index(
    policy_path: str = POLICY_PATH,
    index_out: str = INDEX_PATH,
    model_name: str = EMBED_MODEL_NAME,
) -> dict:
    """Embed all policy chunks and save normalized vectors to models/policy_index.pkl."""
    chunks = parse_policies(policy_path)
    embedder = _get_embedder(model_name)
    texts = [c["full_text"] for c in chunks]
    embeddings = embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    bundle = {
        "model_name": model_name,
        "chunks": chunks,
        "embeddings": embeddings,
    }
    os.makedirs(os.path.dirname(index_out), exist_ok=True)
    joblib.dump(bundle, index_out)
    return bundle


def _load_index() -> dict:
    global _RAG_BUNDLE
    if _RAG_BUNDLE is None:
        _RAG_BUNDLE = joblib.load(INDEX_PATH)
    return _RAG_BUNDLE


def retrieve_policies(query: str, top_k: int = 3) -> list[dict]:
    """Retrieve top_k policy chunks ranked by cosine similarity."""
    bundle = _load_index()
    embedder = _get_embedder(bundle["model_name"])
    q_vec = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    scores = np.dot(bundle["embeddings"], q_vec)
    top_idx = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_idx:
        chunk = bundle["chunks"][int(idx)]
        results.append({
            "policy_id": chunk["policy_id"],
            "title": chunk["title"],
            "text": chunk["text"],
            "score": round(float(scores[idx]), 4),
        })
    return results


def answer_policy_query(query: str, top_k: int = 3) -> dict:
    """Return a grounded policy answer citing retrieved policy IDs, or abstain if low confidence."""
    hits = retrieve_policies(query, top_k=top_k)
    if not hits or hits[0]["score"] < MIN_SIMILARITY:
        return {
            "answer": "I could not find a matching Swiggy Care policy for this question. Please escalate to a care executive.",
            "cited_policies": [],
            "retrieved": hits,
            "grounded": False,
        }

    top = hits[0]
    answer = f"According to {top['policy_id']} ({top['title']}): {top['text']}"
    cited = [h["policy_id"] for h in hits if h["score"] >= MIN_SIMILARITY]
    return {
        "answer": answer,
        "cited_policies": cited,
        "retrieved": hits,
        "grounded": True,
    }


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row.values) + " |" for _, row in df.iterrows()]
    return "\n".join([header, sep] + rows)


def evaluate_and_write_report(report_path: str = REPORT_PATH) -> None:
    """Evaluate retrieval quality on benchmark queries and save docs/rag_report.md."""
    eval_set = [
        ("My order arrived 45 minutes late, do I get any credit?", "P01"),
        ("How long does a UPI refund take to reach my bank?", "P02"),
        ("A dish was missing from my delivery bag, what is the time limit?", "P03"),
        ("The food was stale and smelled bad, can I get a refund?", "P04"),
        ("Money was deducted from my account but the order failed.", "P05"),
        ("Can I pay Cash on Delivery for a 2500 INR order?", "P06"),
        ("What is the cancellation fee after the restaurant accepts my order?", "P07"),
        ("Can I apply two promo codes together?", "P08"),
        ("How do I update my registered mobile number?", "P09"),
        ("The app keeps crashing on the cart screen.", "P10"),
        ("What are the benefits of Gold membership?", "P11"),
        ("My ticket has been unresolved for more than two days.", "P12"),
    ]

    rows = []
    hit_at_1 = 0
    hit_at_3 = 0
    rr_sum = 0.0

    for q, expected in eval_set:
        hits = retrieve_policies(q, top_k=3)
        pred_ids = [h["policy_id"] for h in hits]
        top1 = pred_ids[0]
        if top1 == expected:
            hit_at_1 += 1
        if expected in pred_ids:
            hit_at_3 += 1
            rank = pred_ids.index(expected) + 1
            rr_sum += 1.0 / rank
        rows.append({
            "Query": q,
            "Expected": expected,
            "Top_1": top1,
            "Top_3": ", ".join(pred_ids),
            "Top_1_Score": hits[0]["score"],
        })

    n = len(eval_set)
    r1 = round(hit_at_1 / n, 4)
    r3 = round(hit_at_3 / n, 4)
    mrr = round(rr_sum / n, 4)
    eval_df = pd.DataFrame(rows)

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    lines = [
        "# Policy RAG Evaluation Report (Part D)",
        "",
        "## 1. Indexing Setup",
        f"- **Source Document:** `{POLICY_PATH}` (12 policy sections, `P01`–`P12`).",
        "- **Chunking Strategy:** Section-level chunking by Markdown `## PXX - Title` headings so each policy rule stays intact without mid-sentence splits.",
        f"- **Embedding Model:** `{EMBED_MODEL_NAME}` (local, free, 384-dim L2-normalized vectors).",
        "- **Similarity Metric:** Cosine similarity (dot product on normalized embeddings).",
        f"- **Abstention Threshold:** `{MIN_SIMILARITY}` (below this score, the copilot abstains and escalates).",
        "",
        "## 2. Retrieval Benchmark (12 Policy Queries)",
        f"- **Recall@1:** {r1} ({hit_at_1}/{n})",
        f"- **Recall@3:** {r3} ({hit_at_3}/{n})",
        f"- **MRR@3:** {mrr}",
        "",
        _df_to_markdown(eval_df),
        "",
    ]
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"RAG Evaluation -> Recall@1: {r1}, Recall@3: {r3}, MRR@3: {mrr}")
    print(f"Saved {INDEX_PATH} and {REPORT_PATH}")


if __name__ == "__main__":
    build_policy_index()
    evaluate_and_write_report()
    sample_q = "How many days will my UPI refund take?"
    print("Sample RAG answer:", answer_policy_query(sample_q)["answer"])
