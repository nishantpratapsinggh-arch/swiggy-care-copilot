# Policy Retrieval and Grounded Answers Report (Part D)

## 1. Chunking Comparison (`src/rag.py`)
- **Section Chunker:** Produces exactly **12 chunks** (`P01` through `P12`), preserving each policy heading, ID, and complete rule body together.
- **Fixed-Size Chunker (200 characters):** Produces **15 chunks** (`F01` through `F15`).

### Three Fixed-Size Chunks Cut Mid-Word / Mid-Sentence
- **`F02` (cut mid-word at end):** `" more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.  ## P02 - Refund Timelines Approved refunds go back to the original paym"`
- **`F03` (cut mid-word at both start and end):** `"ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl"`
- **`F04` (cut mid-word at start):** `"aced.  ## P03 - Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery"`

**Effect on meaning:** Cutting across word and sentence boundaries splits tokens into broken fragments (harming embedding quality), detaches rules from their policy ID/heading, and mixes the tail of one policy with the start of the next so retrieved passages lose clear scope.

## 2. Embeddings & Manual Cosine Similarity Verification
- Both chunk sets were encoded with `all-MiniLM-L6-v2`; embedding shapes verified in code as `(12, 384)` (section) and `(15, 384)` (fixed-200), both having **384 columns**.
- Manual `cosine_sim(a, b)` was tested against `sklearn.metrics.pairwise.cosine_similarity` across **25 vector pairs**: largest absolute difference = **`1.09e-07`** (well within `1e-6`).
- Section-chunk store persisted to `data/processed/policy_store.json` (each entry stores `chunk_id`, `policy_id`, `text`, and its 384-d `vector`).

## 3. Retrieval Evaluation (12 Labelled In-Scope Questions)
| Method | Hit@1 | Hit@3 |
| --- | --- | --- |
| Section Chunker + MiniLM Semantic | 10/12 (83.3%) | 11/12 (91.7%) |
| Fixed-200 Chunker + MiniLM Semantic | 10/12 (83.3%) | 11/12 (91.7%) |
| Keyword Overlap Baseline (Section Chunks) | 5/12 (41.7%) | 6/12 (50.0%) |

### Per-Question Top-1 Results
| # | Question | Expected | Section Semantic Top-1 | Fixed-200 Semantic Top-1 | Keyword Top-1 |
| --- | --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.446) | F05 (P03/P04) | P04 (ov=2) |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (0.534) | F03 (P02) | P05 (ov=1) |
| 3 | They forgot to include my raita | P03 | P03 (0.308) | F04 (P02/P03) | None (ov=0) |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (0.276) | F05 (P03/P04) | P04 (ov=1) |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 (0.519) | F06 (P04/P05) | P02 (ov=2) |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.551) | F08 (P06/P07) | P01 (ov=1) |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (0.409) | F09 (P07) | P07 (ov=3) |
| 8 | Can I use two coupons together? | P08 | P08 (0.425) | F10 (P07/P08) | None (ov=0) |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (0.491) | F11 (P08/P09) | P09 (ov=2) |
| 10 | The app freezes whenever I open the cart | P10 | P10 (0.531) | F13 (P10/P11) | P10 (ov=1) |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (0.662) | F08 (P06/P07) | P11 (ov=4) |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.332) | F15 (P12) | P02 (ov=1) |

### Vocabulary Gaps (Keyword Baseline Failed, Semantic Succeeded)
- **Q2 (P02):** query says 'money back in bank account' instead of 'refund timelines / business days'.
- **Q3 (P03):** query mentions 'forgot raita' instead of 'missing or wrong item'.
- **Q5 (P05):** query says 'did not go through' instead of 'failed payment / not confirmed / reversed'.
- **Q6 (P06):** query says 'pay by cash / 3000 rupee' vs policy's 'Cash on Delivery / 2000 INR'.
- **Q8 (P08):** query says 'coupons' instead of policy's 'promo codes'.

### Semantic Retrieval Misses (if any)
- **Q1 (Expected P01, Got P04):** Semantic overlap with P04 wording outweighed P01 cues.
- **Q12 (Expected P12, Got P03):** Semantic overlap with P03 wording outweighed P12 cues.

## 4. Prompt Design, Mock LLM, and Hallucination Check (`src/llm.py`, `prompts/system_prompt.md`)
- **`MIN_SCORE` chosen:** **`0.30`**
- **Evidence:** Across the 15 benchmark queries, the highest out-of-scope top-1 cosine score was **`0.1381`**, while in-scope top-1 scores ranged from **`0.2763`** to **`0.6623`**. Setting `MIN_SCORE = 0.30` sits cleanly above all out-of-scope scores while retaining in-scope coverage.
- **In-scope accuracy:** **9/12** returned the exact expected policy citation; **1/12** were wrongly refused by `MIN_SCORE`.
- **Out-of-scope refusal:** **3/3** returned the exact refusal string `No policy found for this question.`.

### All 15 Queries (Top-1 Cosine Scores and Outputs)
| # | Type | Query | Expected | Top-1 Score | Top-1 Policy | Returned Answer (truncated) |
| --- | --- | --- | --- | --- | --- | --- |
| IN-1 | In-Scope | My food reached after an hour, do I get anything for the wait? | P01 | 0.4460 | P04 | P04 - Food Quality Complaints: Complaints about cold, stale, spilled or unhygienic food mu... |
| IN-2 | In-Scope | How long until the money is back in my bank account after cancelling? | P02 | 0.5340 | P02 | P02 - Refund Timelines: Approved refunds go back to the original payment method. Wallet re... |
| IN-3 | In-Scope | They forgot to include my raita | P03 | 0.3080 | P03 | P03 - Missing or Wrong Items: A missing or incorrect item must be reported within 2 hours ... |
| IN-4 | In-Scope | The biryani was stone cold and soggy when it arrived | P04 | 0.2763 | P04 | No policy found for this question. |
| IN-5 | In-Scope | Amount debited from my UPI but the order did not go through | P05 | 0.5190 | P05 | P05 - Failed Payments with Amount Deducted: If money is deducted but the order is not conf... |
| IN-6 | In-Scope | Can I pay by cash for a 3000 rupee order? | P06 | 0.5507 | P06 | P06 - Cash on Delivery Rules: Cash on Delivery is available only for orders up to 2000 INR... |
| IN-7 | In-Scope | I changed my mind right after placing the order, any charge? | P07 | 0.4088 | P07 | P07 - Order Cancellation: An order can be cancelled free of charge within 60 seconds of pl... |
| IN-8 | In-Scope | Can I use two coupons together? | P08 | 0.4247 | P08 | P08 - Promo Codes and Discounts: Only one promo code can be applied to an order. Expired o... |
| IN-9 | In-Scope | I got a new SIM and need to update my registered number | P09 | 0.4905 | P09 | P09 - Account and Mobile Number Changes: The registered mobile number can be changed from ... |
| IN-10 | In-Scope | The app freezes whenever I open the cart | P10 | 0.5306 | P10 | P10 - App Problems: For crashes, freezing or blank screens, customers should update the ap... |
| IN-11 | In-Scope | Do Gold members pay delivery fee on small orders? | P11 | 0.6623 | P11 | P11 - Gold Membership Benefits: Gold members get free delivery on orders above 199 INR and... |
| IN-12 | In-Scope | Nobody solved my issue for three days, who do I talk to? | P12 | 0.3322 | P03 | P03 - Missing or Wrong Items: A missing or incorrect item must be reported within 2 hours ... |
| OOS-1 | Out-of-Scope | What is the capital of Australia? | Refuse | 0.0207 | P11 | No policy found for this question. |
| OOS-2 | Out-of-Scope | Recommend a good laptop under 60000 rupees | Refuse | 0.1381 | P10 | No policy found for this question. |
| OOS-3 | Out-of-Scope | How do I invest in mutual funds? | Refuse | 0.0462 | P02 | No policy found for this question. |

## 5. RAG versus Fine-Tuning
Retrieval (RAG) fits a care policy handbook far better than fine-tuning because operational thresholds—such as the 30-minute (INR 50) and 60-minute (INR 100) late-delivery credits, Cash on Delivery limits, or refund timelines—change frequently with business decisions.
With RAG, updating a rule only requires editing `data/raw/policies.md` and re-embedding 12 short sections in under a second, with zero model retraining and exact policy-ID citations for auditability.
Fine-tuning would freeze outdated rules inside neural weights, risk silent hallucination of old INR amounts, and require curating new training pairs plus re-running expensive training cycles after every policy edit.
By contrast, **refund-risk prediction (Part B)** is a task where a trained supervised model (XGBoost) is clearly better than retrieval, because risk depends on non-linear numeric interactions across delivery delay, restaurant rating, item count, payment mode, and customer tenure rather than matching a single text rule.
Similarly, **ticket routing (Part C)** benefits from a trained classifier that learns decision boundaries across noisy, multi-clause customer complaints rather than relying on nearest-neighbour policy similarity.
