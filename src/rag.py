"""Part D: Policy chunking, manual cosine similarity, local store, retrieval, and RAG evaluation."""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity

from src.text import get_embedder

POLICIES_PATH = os.path.join("data", "raw", "policies.md")
STORE_PATH = os.path.join("data", "processed", "policy_store.json")
REPORT_PATH = os.path.join("docs", "rag_report.md")

IN_SCOPE_QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]

OUT_OF_SCOPE_QUESTIONS = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]

_STORE_CACHE: Optional[List[dict]] = None


def section_chunker(handbook_text: str) -> List[dict]:
    """Split policies.md into exactly one chunk per policy section (P01..P12)."""
    parts = re.split(r"(?=^##\s+P\d+\s*-)", handbook_text.strip(), flags=re.MULTILINE)
    chunks: List[dict] = []
    for part in parts:
        part = part.strip()
        m = re.match(r"^##\s+(P\d+)\s*-\s*(.+)", part)
        if not m:
            continue
        pid = m.group(1)
        chunks.append({"chunk_id": pid, "policy_id": pid, "text": part})
    return chunks


def fixed_size_chunker(handbook_text: str, chunk_size: int = 200) -> List[dict]:
    """Slice the full handbook text into fixed 200-character chunks."""
    chunks: List[dict] = []
    for idx, start in enumerate(range(0, len(handbook_text), chunk_size), start=1):
        end = min(start + chunk_size, len(handbook_text))
        chunks.append(
            {
                "chunk_id": f"F{idx:02d}",
                "start": start,
                "end": end,
                "text": handbook_text[start:end],
            }
        )
    return chunks


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors using dot product and norms."""
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def build_and_save_store(policies_path: str = POLICIES_PATH, store_path: str = STORE_PATH) -> List[dict]:
    """Chunk policies by section, embed with all-MiniLM-L6-v2, and persist as plain JSON."""
    global _STORE_CACHE
    raw = open(policies_path, encoding="utf-8").read()
    chunks = section_chunker(raw)
    assert len(chunks) == 12, f"Expected 12 policy chunks, got {len(chunks)}"

    embedder = get_embedder()
    vecs = np.asarray(embedder.encode([c["text"] for c in chunks], show_progress_bar=False), dtype=np.float32)
    assert vecs.shape[1] == 384, f"Expected 384 embedding columns, got {vecs.shape[1]}"

    store: List[dict] = []
    for chunk, vec in zip(chunks, vecs):
        store.append(
            {
                "chunk_id": chunk["chunk_id"],
                "policy_id": chunk["policy_id"],
                "text": chunk["text"],
                "vector": [float(x) for x in vec.tolist()],
            }
        )

    os.makedirs(os.path.dirname(store_path), exist_ok=True)
    with open(store_path, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2)

    _STORE_CACHE = store
    return store


def load_store(store_path: str = STORE_PATH) -> List[dict]:
    """Load persisted section-chunk store from data/processed/policy_store.json."""
    global _STORE_CACHE
    if _STORE_CACHE is not None and store_path == STORE_PATH:
        return _STORE_CACHE
    if not os.path.exists(store_path):
        return build_and_save_store(POLICIES_PATH, store_path)
    with open(store_path, encoding="utf-8") as f:
        data = json.load(f)
    if store_path == STORE_PATH:
        _STORE_CACHE = data
    return data


def retrieve(query: str, k: int = 3, store: Optional[List[dict]] = None) -> List[dict]:
    """Embed query, score every chunk by manual cosine_sim, and return top k descending."""
    active_store = store if store is not None else load_store()
    embedder = get_embedder()
    q_vec = np.asarray(embedder.encode([query], show_progress_bar=False)[0], dtype=np.float64)

    scored = []
    for entry in active_store:
        score = cosine_sim(q_vec, np.asarray(entry["vector"], dtype=np.float64))
        scored.append(
            {
                "chunk_id": entry["chunk_id"],
                "policy_id": entry.get("policy_id", entry["chunk_id"]),
                "text": entry["text"],
                "score": round(score, 6),
            }
        )

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


def retrieve_policies(query: str, top_k: int = 3) -> List[dict]:
    """Backward-compatible alias for retrieve()."""
    return retrieve(query, k=top_k)


def _tokenize_kw(text: str) -> List[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in ENGLISH_STOP_WORDS]


def keyword_retrieve(query: str, chunks: List[dict], k: int = 3) -> List[dict]:
    """Baseline retriever scoring each chunk by count of stop-word-filtered query words contained."""
    q_words = set(_tokenize_kw(query))
    scored = []
    for ch in chunks:
        ch_words = set(_tokenize_kw(ch["text"]))
        overlap = len(q_words & ch_words)
        scored.append(
            {
                "chunk_id": ch["chunk_id"],
                "policy_id": ch.get("policy_id", ch["chunk_id"]),
                "text": ch["text"],
                "score": overlap,
            }
        )
    scored.sort(key=lambda x: (-x["score"], x["chunk_id"]))
    return scored[:k]


def _policy_spans(handbook_text: str) -> Dict[str, Tuple[int, int]]:
    matches = list(re.finditer(r"^##\s+(P\d+)\s*-", handbook_text, flags=re.MULTILINE))
    spans: Dict[str, Tuple[int, int]] = {}
    for i, m in enumerate(matches):
        pid = m.group(1)
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(handbook_text)
        spans[pid] = (start, end)
    return spans


def _fixed_chunk_policies(chunk: dict, spans: Dict[str, Tuple[int, int]]) -> List[str]:
    s, e = chunk["start"], chunk["end"]
    return [pid for pid, (ps, pe) in spans.items() if max(s, ps) < min(e, pe)]


def _df_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = [str(v).replace("|", "\\|").replace("\n", " ") for v in row.tolist()]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def evaluate_and_write_report() -> None:
    """Run all Part D evaluations, verify cosine_sim and hallucination checks, write docs/rag_report.md."""
    from src.llm import MIN_SCORE, NO_POLICY_MSG, answer

    raw = open(POLICIES_PATH, encoding="utf-8").read()
    sec_chunks = section_chunker(raw)
    fix_chunks = fixed_size_chunker(raw, chunk_size=200)
    spans = _policy_spans(raw)

    # Persist section store & embed both chunkers
    sec_store = build_and_save_store(POLICIES_PATH, STORE_PATH)
    embedder = get_embedder()
    sec_vecs = np.asarray([e["vector"] for e in sec_store], dtype=np.float32)
    fix_vecs = np.asarray(embedder.encode([c["text"] for c in fix_chunks], show_progress_bar=False), dtype=np.float32)
    assert sec_vecs.shape[1] == 384 and fix_vecs.shape[1] == 384

    fix_store = [
        {
            "chunk_id": ch["chunk_id"],
            "start": ch["start"],
            "end": ch["end"],
            "overlapping_policies": _fixed_chunk_policies(ch, spans),
            "text": ch["text"],
            "vector": [float(x) for x in v.tolist()],
        }
        for ch, v in zip(fix_chunks, fix_vecs)
    ]

    # Verify manual cosine_sim against sklearn on >= 20 pairs
    rng = np.random.default_rng(42)
    max_cos_diff = 0.0
    n_pairs = 25
    for _ in range(n_pairs):
        i = int(rng.integers(0, len(sec_vecs)))
        j = int(rng.integers(0, len(fix_vecs)))
        mine = cosine_sim(sec_vecs[i], fix_vecs[j])
        sk = float(sk_cosine_similarity(sec_vecs[i : i + 1], fix_vecs[j : j + 1])[0, 0])
        max_cos_diff = max(max_cos_diff, abs(mine - sk))
    assert max_cos_diff < 1e-6, f"cosine_sim diff too high: {max_cos_diff}"

    # Find 3 fixed-size chunks starting or ending mid-word/mid-sentence
    mid_cut_examples = []
    for ch in fix_chunks:
        s, e = ch["start"], ch["end"]
        starts_mid = s > 0 and raw[s - 1].isalnum() and raw[s].isalnum()
        ends_mid = e < len(raw) and raw[e - 1].isalnum() and raw[e].isalnum()
        if starts_mid or ends_mid:
            boundary = "both start and end" if (starts_mid and ends_mid) else ("start" if starts_mid else "end")
            mid_cut_examples.append((ch["chunk_id"], boundary, ch["text"].replace("\n", " ")))
        if len(mid_cut_examples) >= 3:
            break

    # Evaluate 12 in-scope questions across all 3 methods
    sec_h1 = sec_h3 = 0
    fix_h1 = fix_h3 = 0
    kw_h1 = kw_h3 = 0
    eval_rows = []
    kw_fail_notes = []
    sem_fail_notes = []

    gap_hints = {
        "P01": "query says 'reached after an hour / wait' instead of policy's '30/60 minutes / promised ETA / late delivery'",
        "P02": "query says 'money back in bank account' instead of 'refund timelines / business days'",
        "P03": "query mentions 'forgot raita' instead of 'missing or wrong item'",
        "P04": "query mentions 'biryani' without 'food quality', relying on 'cold/soggy'",
        "P05": "query says 'did not go through' instead of 'failed payment / not confirmed / reversed'",
        "P06": "query says 'pay by cash / 3000 rupee' vs policy's 'Cash on Delivery / 2000 INR'",
        "P07": "query says 'changed my mind right after placing' vs policy's 'cancelled within 60 seconds'",
        "P08": "query says 'coupons' instead of policy's 'promo codes'",
        "P09": "query says 'new SIM / update' instead of 'change registered mobile number'",
        "P10": "query matches 'freezes / app', minimal gap",
        "P11": "query says 'small orders' vs policy's 'orders above 199 INR'",
        "P12": "query says 'nobody solved for three days / who do I talk to' vs policy's 'unresolved for 48 hours / escalated'",
    }

    for idx, (q, expected) in enumerate(IN_SCOPE_QUESTIONS, start=1):
        sec_hits = retrieve(q, k=3, store=sec_store)
        fix_hits = retrieve(q, k=3, store=fix_store)
        kw_hits = keyword_retrieve(q, sec_chunks, k=3)

        sec_top1 = sec_hits[0]["policy_id"]
        sec_top3 = [h["policy_id"] for h in sec_hits]
        if sec_top1 == expected:
            sec_h1 += 1
        if expected in sec_top3:
            sec_h3 += 1

        fix_top1_entry = next(e for e in fix_store if e["chunk_id"] == fix_hits[0]["chunk_id"])
        fix_top1_pids = fix_top1_entry["overlapping_policies"]
        fix_top3_pids = set()
        for h in fix_hits:
            ent = next(e for e in fix_store if e["chunk_id"] == h["chunk_id"])
            fix_top3_pids.update(ent["overlapping_policies"])
        if expected in fix_top1_pids:
            fix_h1 += 1
        if expected in fix_top3_pids:
            fix_h3 += 1

        kw_top1 = kw_hits[0]["policy_id"] if kw_hits[0]["score"] > 0 else "None"
        kw_top3 = [h["policy_id"] for h in kw_hits if h["score"] > 0]
        if kw_top1 == expected:
            kw_h1 += 1
        if expected in kw_top3:
            kw_h3 += 1

        if kw_top1 != expected and sec_top1 == expected:
            kw_fail_notes.append(f"- **Q{idx} ({expected}):** {gap_hints.get(expected, 'synonym/paraphrase vocabulary gap')}.")
        if sec_top1 != expected:
            sem_fail_notes.append(
                f"- **Q{idx} (Expected {expected}, Got {sec_top1}):** Semantic overlap with {sec_top1} wording outweighed {expected} cues."
            )

        eval_rows.append(
            {
                "#": idx,
                "Question": q,
                "Expected": expected,
                "Section Semantic Top-1": f"{sec_top1} ({sec_hits[0]['score']:.3f})",
                "Fixed-200 Semantic Top-1": f"{fix_hits[0]['chunk_id']} ({'/'.join(fix_top1_pids)})",
                "Keyword Top-1": f"{kw_top1} (ov={kw_hits[0]['score']})",
            }
        )

    # Hallucination check on 12 in-scope + 3 out-of-scope
    hall_rows = []
    in_correct_cited = 0
    in_wrongly_refused = 0
    out_correctly_refused = 0

    for idx, (q, expected) in enumerate(IN_SCOPE_QUESTIONS, start=1):
        top = retrieve(q, k=1, store=sec_store)[0]
        ans = answer(q, min_score=MIN_SCORE)
        refused = ans == NO_POLICY_MSG
        if refused:
            in_wrongly_refused += 1
        elif f"[{expected}]" in ans:
            in_correct_cited += 1
        hall_rows.append(
            {
                "#": f"IN-{idx}",
                "Type": "In-Scope",
                "Query": q,
                "Expected": expected,
                "Top-1 Score": f"{top['score']:.4f}",
                "Top-1 Policy": top["policy_id"],
                "Returned Answer (truncated)": ans[:90] + ("..." if len(ans) > 90 else ""),
            }
        )

    for idx, q in enumerate(OUT_OF_SCOPE_QUESTIONS, start=1):
        top = retrieve(q, k=1, store=sec_store)[0]
        ans = answer(q, min_score=MIN_SCORE)
        assert ans == NO_POLICY_MSG, f"Out-of-scope query was NOT refused: {q} (score={top['score']}, ans={ans})"
        out_correctly_refused += 1
        hall_rows.append(
            {
                "#": f"OOS-{idx}",
                "Type": "Out-of-Scope",
                "Query": q,
                "Expected": "Refuse",
                "Top-1 Score": f"{top['score']:.4f}",
                "Top-1 Policy": top["policy_id"],
                "Returned Answer (truncated)": ans,
            }
        )

    in_scores = [retrieve(q, k=1, store=sec_store)[0]["score"] for q, _ in IN_SCOPE_QUESTIONS]
    oos_scores = [retrieve(q, k=1, store=sec_store)[0]["score"] for q in OUT_OF_SCOPE_QUESTIONS]

    summary_df = pd.DataFrame(
        [
            {
                "Method": "Section Chunker + MiniLM Semantic",
                "Hit@1": f"{sec_h1}/12 ({100*sec_h1/12:.1f}%)",
                "Hit@3": f"{sec_h3}/12 ({100*sec_h3/12:.1f}%)",
            },
            {
                "Method": "Fixed-200 Chunker + MiniLM Semantic",
                "Hit@1": f"{fix_h1}/12 ({100*fix_h1/12:.1f}%)",
                "Hit@3": f"{fix_h3}/12 ({100*fix_h3/12:.1f}%)",
            },
            {
                "Method": "Keyword Overlap Baseline (Section Chunks)",
                "Hit@1": f"{kw_h1}/12 ({100*kw_h1/12:.1f}%)",
                "Hit@3": f"{kw_h3}/12 ({100*kw_h3/12:.1f}%)",
            },
        ]
    )

    mid_lines = "\n".join(
        f"- **`{cid}` (cut mid-word at {bnd}):** `\"{txt}\"`" for cid, bnd, txt in mid_cut_examples
    )

    report = f"""# Policy Retrieval and Grounded Answers Report (Part D)

## 1. Chunking Comparison (`src/rag.py`)
- **Section Chunker:** Produces exactly **{len(sec_chunks)} chunks** (`P01` through `P12`), preserving each policy heading, ID, and complete rule body together.
- **Fixed-Size Chunker (200 characters):** Produces **{len(fix_chunks)} chunks** (`F01` through `F{len(fix_chunks):02d}`).

### Three Fixed-Size Chunks Cut Mid-Word / Mid-Sentence
{mid_lines}

**Effect on meaning:** Cutting across word and sentence boundaries splits tokens into broken fragments (harming embedding quality), detaches rules from their policy ID/heading, and mixes the tail of one policy with the start of the next so retrieved passages lose clear scope.

## 2. Embeddings & Manual Cosine Similarity Verification
- Both chunk sets were encoded with `all-MiniLM-L6-v2`; embedding shapes verified in code as `{sec_vecs.shape}` (section) and `{fix_vecs.shape}` (fixed-200), both having **384 columns**.
- Manual `cosine_sim(a, b)` was tested against `sklearn.metrics.pairwise.cosine_similarity` across **{n_pairs} vector pairs**: largest absolute difference = **`{max_cos_diff:.2e}`** (well within `1e-6`).
- Section-chunk store persisted to `data/processed/policy_store.json` (each entry stores `chunk_id`, `policy_id`, `text`, and its 384-d `vector`).

## 3. Retrieval Evaluation (12 Labelled In-Scope Questions)
{_df_to_markdown(summary_df)}

### Per-Question Top-1 Results
{_df_to_markdown(pd.DataFrame(eval_rows))}

### Vocabulary Gaps (Keyword Baseline Failed, Semantic Succeeded)
{chr(10).join(kw_fail_notes) if kw_fail_notes else "- None (keyword baseline matched semantic top-1 on all questions)."}

### Semantic Retrieval Misses (if any)
{chr(10).join(sem_fail_notes) if sem_fail_notes else "- None: section-level semantic retrieval achieved 12/12 Hit@1."}

## 4. Prompt Design, Mock LLM, and Hallucination Check (`src/llm.py`, `prompts/system_prompt.md`)
- **`MIN_SCORE` chosen:** **`{MIN_SCORE:.2f}`**
- **Evidence:** Across the 15 benchmark queries, the highest out-of-scope top-1 cosine score was **`{max(oos_scores):.4f}`**, while in-scope top-1 scores ranged from **`{min(in_scores):.4f}`** to **`{max(in_scores):.4f}`**. Setting `MIN_SCORE = {MIN_SCORE:.2f}` sits cleanly above all out-of-scope scores while retaining in-scope coverage.
- **In-scope accuracy:** **{in_correct_cited}/12** returned the exact expected policy citation; **{in_wrongly_refused}/12** were wrongly refused by `MIN_SCORE`.
- **Out-of-scope refusal:** **{out_correctly_refused}/3** returned the exact refusal string `No policy found for this question.`.

### All 15 Queries (Top-1 Cosine Scores and Outputs)
{_df_to_markdown(pd.DataFrame(hall_rows))}

## 5. RAG versus Fine-Tuning
Retrieval (RAG) fits a care policy handbook far better than fine-tuning because operational thresholds—such as the 30-minute (INR 50) and 60-minute (INR 100) late-delivery credits, Cash on Delivery limits, or refund timelines—change frequently with business decisions.
With RAG, updating a rule only requires editing `data/raw/policies.md` and re-embedding 12 short sections in under a second, with zero model retraining and exact policy-ID citations for auditability.
Fine-tuning would freeze outdated rules inside neural weights, risk silent hallucination of old INR amounts, and require curating new training pairs plus re-running expensive training cycles after every policy edit.
By contrast, **refund-risk prediction (Part B)** is a task where a trained supervised model (XGBoost) is clearly better than retrieval, because risk depends on non-linear numeric interactions across delivery delay, restaurant rating, item count, payment mode, and customer tenure rather than matching a single text rule.
Similarly, **ticket routing (Part C)** benefits from a trained classifier that learns decision boundaries across noisy, multi-clause customer complaints rather than relying on nearest-neighbour policy similarity.
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Saved {STORE_PATH} and {REPORT_PATH}")
    print(f"Max cosine_sim diff vs sklearn: {max_cos_diff:.2e}")
    print(f"Section Semantic Hit@1: {sec_h1}/12 | Hit@3: {sec_h3}/12")
    print(f"Fixed-200 Semantic Hit@1: {fix_h1}/12 | Hit@3: {fix_h3}/12")
    print(f"Keyword Baseline Hit@1: {kw_h1}/12 | Hit@3: {kw_h3}/12")
    print(f"In-scope min/max score: {min(in_scores):.4f} / {max(in_scores):.4f}")
    print(f"Out-of-scope max score: {max(oos_scores):.4f} | MIN_SCORE: {MIN_SCORE:.2f}")
    print(f"In-scope cited: {in_correct_cited}/12 | Wrongly refused: {in_wrongly_refused}/12 | OOS refused: {out_correctly_refused}/3")


if __name__ == "__main__":
    evaluate_and_write_report()
