# Swiggy Care Copilot

An end-to-end, fully local Python system for food-delivery customer care automation. It combines data auditing and feature engineering, K-Means customer segmentation, refund-risk prediction, NLP ticket classification, local semantic policy RAG, and a unified FastAPI service—running completely free with zero paid APIs.

## Project Structure

```text
swiggy-care-copilot/
├── data/
│   ├── raw/                  # Synthetic orders.csv, tickets.csv, policies.md
│   └── processed/            # Cleaned orders, engineered features, customer segments
├── docs/
│   ├── data_audit.md         # Part A data audit & cleaning justifications
│   ├── eda_findings.md       # Part A EDA summaries, IQR outliers, correlations
│   ├── modelling_report.md   # Part B clustering, ML comparison, threshold & fairness
│   ├── nlp_report.md         # Part C ticket classification metrics & error analysis
│   └── rag_report.md         # Part D policy retrieval benchmark (Recall@1, Recall@3, MRR)
├── models/
│   ├── segmenter.pkl         # K-Means (K=3) customer segmenter
│   ├── model_v1.pkl          # Best untuned baseline refund-risk model
│   ├── model_v2.pkl          # Tuned champion refund-risk model (XGBoost)
│   ├── model_registry.md     # Model version tracking table
│   ├── ticket_classifier.pkl # TF-IDF ticket category classifier
│   └── policy_index.pkl      # Local MiniLM policy embeddings index
├── prompts/
│   └── care_reply_prompt.md  # Grounded care reply prompt template
├── src/
│   ├── generate_data.py      # Synthetic dataset generator (fixed seed)
│   ├── data.py               # Audit, cleaning, and EDA report builder
│   ├── features.py           # Feature engineering pipeline
│   ├── segments.py           # Customer segmentation (K-Means)
│   ├── train.py              # Model training, tuning, cost threshold, fairness
│   ├── predict.py            # Standalone refund-risk inference module
│   ├── nlp.py                # Ticket text cleaning & classification
│   ├── rag.py                # Local policy RAG indexing & retrieval
│   └── api.py                # FastAPI service unifying all components
└── requirements.txt          # Pinned Python dependencies

## Running Tests

```bash
python -m tests.test_api
python -m tests.test_pipeline

## Key Results Summary
- **Customer Segmentation (Part B):** K-Means (`K=3`) across 1,048 unique customers.
- **Refund-Risk Champion (Part B):** Tuned XGBoost (`models/model_v2.pkl`) with Test ROC AUC **0.7959** and cost-optimal threshold **0.2** (FP = INR 15, FN = INR 120).
- **NLP Ticket Classifier (Part C):** TF-IDF (1–2 n-grams) classifier saved in `models/ticket_classifier.pkl`.
- **Policy RAG (Part D):** Local `all-MiniLM-L6-v2` index over 12 Swiggy Care policies (`P01`–`P12`) with abstention threshold `0.30`.
