# Policy RAG Evaluation Report (Part D)

## 1. Indexing Setup
- **Source Document:** `data/raw/policies.md` (12 policy sections, `P01`–`P12`).
- **Chunking Strategy:** Section-level chunking by Markdown `## PXX - Title` headings so each policy rule stays intact without mid-sentence splits.
- **Embedding Model:** `all-MiniLM-L6-v2` (local, free, 384-dim L2-normalized vectors).
- **Similarity Metric:** Cosine similarity (dot product on normalized embeddings).
- **Abstention Threshold:** `0.3` (below this score, the copilot abstains and escalates).

## 2. Retrieval Benchmark (12 Policy Queries)
- **Recall@1:** 1.0 (12/12)
- **Recall@3:** 1.0 (12/12)
- **MRR@3:** 1.0

| Query | Expected | Top_1 | Top_3 | Top_1_Score |
| --- | --- | --- | --- | --- |
| My order arrived 45 minutes late, do I get any credit? | P01 | P01 | P01, P03, P05 | 0.5522 |
| How long does a UPI refund take to reach my bank? | P02 | P02 | P02, P05, P01 | 0.6357 |
| A dish was missing from my delivery bag, what is the time limit? | P03 | P03 | P03, P04, P12 | 0.465 |
| The food was stale and smelled bad, can I get a refund? | P04 | P04 | P04, P02, P03 | 0.4897 |
| Money was deducted from my account but the order failed. | P05 | P05 | P05, P06, P07 | 0.5768 |
| Can I pay Cash on Delivery for a 2500 INR order? | P06 | P06 | P06, P01, P11 | 0.6703 |
| What is the cancellation fee after the restaurant accepts my order? | P07 | P07 | P07, P05, P04 | 0.743 |
| Can I apply two promo codes together? | P08 | P08 | P08, P06, P09 | 0.6341 |
| How do I update my registered mobile number? | P09 | P09 | P09, P10, P07 | 0.5867 |
| The app keeps crashing on the cart screen. | P10 | P10 | P10, P04, P06 | 0.5567 |
| What are the benefits of Gold membership? | P11 | P11 | P11, P06, P01 | 0.6011 |
| My ticket has been unresolved for more than two days. | P12 | P12 | P12, P03, P11 | 0.5215 |
