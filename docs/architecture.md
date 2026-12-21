# Swiggy Care Copilot — System Architecture

## End-to-End Flow

```text
Raw Data (orders.csv, tickets.csv, policies.md)
   │
   ├──► Part A: src/data.py & src/features.py
   │       └─► orders_clean.csv, orders_features.csv
   │
   ├──► Part B: src/segments.py & src/train.py
   │       └─► segmenter.pkl (K=3), model_v1.pkl, model_v2.pkl (XGBoost)
   │
   ├──► Part C: src/nlp.py
   │       └─► ticket_classifier.pkl (TF-IDF + Classifier)
   │
   ├──► Part D: src/rag.py
   │       └─► policy_index.pkl (all-MiniLM-L6-v2 embeddings)
   │
   └──► Part E: src/api.py (FastAPI)
           ├─► /predict/refund-risk     (src/predict.py)
           ├─► /predict/ticket-category (src/nlp.py)
           ├─► /rag/policy              (src/rag.py)
           └─► /copilot/assist          (Unified grounded reply + P12 human review)
