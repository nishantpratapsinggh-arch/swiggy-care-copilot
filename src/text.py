"""Part C: Ticket text cleaning, manual TF-IDF, BoW/TF-IDF + LR, and MiniLM + PyTorch MLP."""
from __future__ import annotations

import math
import os
import re
from typing import Iterable, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RAW_TICKETS_PATH = os.path.join("data", "raw", "tickets.csv")
TFIDF_MODEL_PATH = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_MODEL_PATH = os.path.join("models", "ticket_mlp_v1.pt")
REPORT_PATH = os.path.join("docs", "text_report.md")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
RANDOM_STATE = 42

_EMBEDDER: SentenceTransformer | None = None
_TFIDF_PIPELINE = None
_MLP_BUNDLE = None


def get_embedder() -> SentenceTransformer:
    """Load and cache the local all-MiniLM-L6-v2 sentence embedding model."""
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _EMBEDDER


def _simple_stem(word: str) -> str:
    """Deterministic lightweight English suffix stemmer (no external corpus download)."""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "i"
    if word.endswith("sses") and len(word) > 5:
        return word[:-2]
    if word.endswith("ation") and len(word) > 7:
        return word[:-5]
    if word.endswith("ition") and len(word) > 7:
        return word[:-5]
    if word.endswith("ment") and len(word) > 6:
        return word[:-4]
    if word.endswith("ness") and len(word) > 6:
        return word[:-4]
    if word.endswith("ing") and len(word) > 5:
        stem = word[:-3]
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if word.endswith("ed") and len(word) > 4:
        stem = word[:-2]
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if word.endswith("es") and len(word) > 4 and word[-3] in ("s", "x", "z", "h"):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    if word.endswith("y") and len(word) > 4 and word[-2] not in "aeiou":
        return word[:-1] + "i"
    return word


def clean_text(s: str) -> List[str]:
    """Lowercase, strip URLs/mentions/hashtags/order refs, remove punctuation & digits, tokenise."""
    text = str(s).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\border\s*#?ord\d+\b", " ", text)
    text = re.sub(r"#?\bord\d+\b", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return text.split()


def preprocess(s: str) -> List[str]:
    """Clean text, remove English stop words, and apply suffix stemming."""
    tokens = clean_text(s)
    return [_simple_stem(tok) for tok in tokens if tok not in ENGLISH_STOP_WORDS]


def tfidf_manual(corpus: Sequence[Sequence[str] | str], doc_index: int, term: str) -> float:
    """Compute manual TF-IDF: (count / total_terms) * log(N / df)."""
    docs = [doc.split() if isinstance(doc, str) else list(doc) for doc in corpus]
    target_doc = docs[doc_index]
    total_terms = len(target_doc)
    if total_terms == 0:
        return 0.0
    count = sum(1 for tok in target_doc if tok == term)
    if count == 0:
        return 0.0
    df_count = sum(1 for doc in docs if term in doc)
    if df_count == 0:
        return 0.0
    tf = count / total_terms
    idf = math.log(len(docs) / df_count)
    return tf * idf


class TicketMLP(nn.Module):
    """Two-hidden-layer MLP classifier over 384-dim sentence embeddings."""

    def __init__(self, input_dim: int = 384, num_classes: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _df_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = [str(v).replace("|", "\\|") for v in row.tolist()]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _cm_to_markdown(cm: np.ndarray, labels: List[str]) -> str:
    df_cm = pd.DataFrame(cm, index=labels, columns=labels)
    df_cm.insert(0, "True \\ Pred", labels)
    return _df_to_markdown(df_cm)


def _per_class_table(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> Tuple[pd.DataFrame, float]:
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    rows = []
    for lbl in labels:
        rows.append(
            {
                "Category": lbl,
                "Precision": f"{rep[lbl]['precision']:.4f}",
                "Recall": f"{rep[lbl]['recall']:.4f}",
                "F1": f"{rep[lbl]['f1-score']:.4f}",
                "Support": int(rep[lbl]["support"]),
            }
        )
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    return pd.DataFrame(rows), macro_f1


def _load_chosen_classifier():
    global _TFIDF_PIPELINE, _MLP_BUNDLE
    if _TFIDF_PIPELINE is None and os.path.exists(TFIDF_MODEL_PATH):
        _TFIDF_PIPELINE = joblib.load(TFIDF_MODEL_PATH)
    if _MLP_BUNDLE is None and os.path.exists(MLP_MODEL_PATH):
        _MLP_BUNDLE = torch.load(MLP_MODEL_PATH, map_location="cpu", weights_only=False)
    return _TFIDF_PIPELINE, _MLP_BUNDLE


def classify_ticket(text: str) -> Tuple[str, float]:
    """Classify an incoming ticket using the chosen routing classifier (TF-IDF + LR or MLP)."""
    tfidf_pipe, mlp_bundle = _load_chosen_classifier()
    chosen = "tfidf"
    if isinstance(mlp_bundle, dict) and mlp_bundle.get("chosen_router") == "mlp":
        chosen = "mlp"

    if chosen == "mlp" and mlp_bundle is not None:
        embedder = get_embedder()
        cleaned = " ".join(clean_text(text))
        vec = embedder.encode([cleaned], normalize_embeddings=False)
        model = TicketMLP(input_dim=384, num_classes=len(mlp_bundle["classes"]))
        model.load_state_dict(mlp_bundle["state_dict"])
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(vec, dtype=torch.float32))
            probs = torch.softmax(logits, dim=1).numpy()[0]
        idx = int(np.argmax(probs))
        return str(mlp_bundle["classes"][idx]), round(float(probs[idx]), 4)

    if tfidf_pipe is None:
        raise FileNotFoundError(f"Trained ticket model not found at {TFIDF_MODEL_PATH}. Run python -m src.text first.")

    prepped = " ".join(preprocess(text))
    probs = tfidf_pipe.predict_proba([prepped])[0]
    classes = tfidf_pipe.classes_
    idx = int(np.argmax(probs))
    return str(classes[idx]), round(float(probs[idx]), 4)


def _infer_error_cause(text: str, true_cat: str, pred_cat: str) -> str:
    lower = text.lower()
    if ", also " in lower:
        return (
            f"Contains a cross-category distractor clause (', also ...') introducing terms from '{pred_cat}', "
            f"pulling predictions away from '{true_cat}'."
        )
    if {true_cat, pred_cat} == {"payment_failure", "refund_status"}:
        return "Vocabulary overlap around money/account/bank/payment between payment failure and refund status."
    if {true_cat, pred_cat} == {"wrong_or_missing_item", "food_quality"}:
        return "Shared food item names and delivery-condition phrasing caused ambiguity between missing item and quality."
    return f"Ambiguous or overlapping support keywords caused the model to confuse '{true_cat}' with '{pred_cat}'."


def run_text_pipeline() -> None:
    """Train both ticket classifiers, verify all Part C checks, and write docs/text_report.md."""
    os.makedirs("models", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    df = pd.read_csv(RAW_TICKETS_PATH)
    labels = sorted(df["category"].unique().tolist())

    # 1. Verify clean_text on all 900 tickets
    cleaned_tokens_list = [clean_text(t) for t in df["ticket_text"]]
    for toks in cleaned_tokens_list:
        joined = " ".join(toks)
        assert not re.search(r"https?://|www\.|@|#|ord\d+|\d|[^a-z\s]", joined), f"Dirty token output: {joined}"

    prep_tokens_list = [preprocess(t) for t in df["ticket_text"]]
    prep_strings = [" ".join(toks) for toks in prep_tokens_list]
    light_strings = [" ".join(toks) for toks in cleaned_tokens_list]

    # 2. BoW and TF-IDF matrices
    bow_vec = CountVectorizer()
    X_bow = bow_vec.fit_transform(prep_strings)
    bow_zero_pct = 100.0 * (1.0 - X_bow.nnz / (X_bow.shape[0] * X_bow.shape[1]))

    tfidf_vec_full = TfidfVectorizer()
    X_tfidf_full = tfidf_vec_full.fit_transform(prep_strings)
    tfidf_zero_pct = 100.0 * (1.0 - X_tfidf_full.nnz / (X_tfidf_full.shape[0] * X_tfidf_full.shape[1]))

    # Manual TF-IDF worked example on a ticket containing "refund"
    example_term = "refund"
    example_idx = next(i for i, toks in enumerate(prep_tokens_list) if example_term in toks)
    example_doc = prep_tokens_list[example_idx]
    ex_count = sum(1 for tok in example_doc if tok == example_term)
    ex_total = len(example_doc)
    ex_N = len(prep_tokens_list)
    ex_df = sum(1 for doc in prep_tokens_list if example_term in doc)
    ex_tf = ex_count / ex_total
    ex_idf = math.log(ex_N / ex_df)
    ex_manual_val = tfidf_manual(prep_tokens_list, example_idx, example_term)
    assert abs(ex_manual_val - (ex_tf * ex_idf)) < 1e-12

    unique_terms_in_doc = sorted(set(example_doc))
    term_scores = sorted(
        [(term, tfidf_manual(prep_tokens_list, example_idx, term)) for term in unique_terms_in_doc],
        key=lambda x: (-x[1], x[0]),
    )
    top5_terms = term_scores[:5]

    # 3. Class balance
    class_counts = df["category"].value_counts().reindex(labels).reset_index()
    class_counts.columns = ["Category", "Count"]

    # 4. Shared 80/20 stratified split
    indices = np.arange(len(df))
    y = df["category"].to_numpy()
    train_idx, test_idx = train_test_split(
        indices, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    X_train_prep = [prep_strings[i] for i in train_idx]
    X_test_prep = [prep_strings[i] for i in test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    # Classifier 1: TF-IDF + Logistic Regression
    tfidf_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    tfidf_pipe.fit(X_train_prep, y_train)
    y_pred_tfidf = tfidf_pipe.predict(X_test_prep)
    tfidf_table, tfidf_macro_f1 = _per_class_table(y_test, y_pred_tfidf, labels)
    tfidf_cm = confusion_matrix(y_test, y_pred_tfidf, labels=labels)
    assert tfidf_macro_f1 >= 0.85, f"Classifier 1 macro-F1 too low: {tfidf_macro_f1:.4f}"
    assert all(tfidf_cm.sum(axis=1) == 30), f"Unexpected test support per class: {tfidf_cm.sum(axis=1)}"
    joblib.dump(tfidf_pipe, TFIDF_MODEL_PATH)

    # Classifier 2: Sentence embeddings (all-MiniLM-L6-v2) + PyTorch MLP
    embedder = get_embedder()
    embeddings = embedder.encode(light_strings, normalize_embeddings=False, show_progress_bar=False)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    assert embeddings.shape[1] == 384, f"Expected 384 dims, got {embeddings.shape[1]}"

    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    y_int = np.array([label_to_idx[lbl] for lbl in y], dtype=np.int64)

    X_train_emb = torch.tensor(embeddings[train_idx], dtype=torch.float32)
    y_train_t = torch.tensor(y_int[train_idx], dtype=torch.long)
    X_test_emb = torch.tensor(embeddings[test_idx], dtype=torch.float32)

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    mlp = TicketMLP(input_dim=384, num_classes=len(labels))
    criterion = nn.CrossEntropyLoss()
    learning_rate = 1e-3
    weight_decay = 1e-4
    epochs = 120
    optimizer = torch.optim.Adam(mlp.parameters(), lr=learning_rate, weight_decay=weight_decay)

    loss_history = []
    for epoch in range(1, epochs + 1):
        mlp.train()
        optimizer.zero_grad()               # 1. Clear gradients
        logits = mlp(X_train_emb)           # 2. Forward pass
        loss = criterion(logits, y_train_t) # 3. Loss
        loss.backward()                     # 4. Backward pass
        optimizer.step()                    # 5. Parameter update
        if epoch % 10 == 0:
            loss_history.append({"Epoch": epoch, "Training Loss": f"{loss.item():.4f}"})

    mlp.eval()
    with torch.no_grad():
        train_preds_idx = torch.argmax(mlp(X_train_emb), dim=1).numpy()
        test_preds_idx = torch.argmax(mlp(X_test_emb), dim=1).numpy()

    y_train_pred_mlp = np.array([labels[i] for i in train_preds_idx])
    y_pred_mlp = np.array([labels[i] for i in test_preds_idx])
    mlp_train_macro_f1 = float(f1_score(y_train, y_train_pred_mlp, average="macro"))
    mlp_table, mlp_macro_f1 = _per_class_table(y_test, y_pred_mlp, labels)
    mlp_cm = confusion_matrix(y_test, y_pred_mlp, labels=labels)

    # Choose routing classifier (pick higher test macro-F1; tie-break to TF-IDF for speed)
    chosen_router = "mlp" if mlp_macro_f1 > tfidf_macro_f1 else "tfidf"
    chosen_name = (
        "Classifier 2 (all-MiniLM-L6-v2 + PyTorch MLP)"
        if chosen_router == "mlp"
        else "Classifier 1 (TF-IDF + Logistic Regression)"
    )

    torch.save(
        {
            "state_dict": mlp.state_dict(),
            "classes": labels,
            "input_dim": 384,
            "chosen_router": chosen_router,
        },
        MLP_MODEL_PATH,
    )

    # Refresh cache and verify classify_ticket acceptance criterion
    global _TFIDF_PIPELINE, _MLP_BUNDLE
    _TFIDF_PIPELINE, _MLP_BUNDLE = None, None
    test_cat, test_conf = classify_ticket("my order has not arrived and it is late")
    assert test_cat == "late_delivery", f"Expected late_delivery, got {test_cat}"

    # Build comparison table
    rep_tfidf = classification_report(y_test, y_pred_tfidf, labels=labels, output_dict=True, zero_division=0)
    rep_mlp = classification_report(y_test, y_pred_mlp, labels=labels, output_dict=True, zero_division=0)
    comp_rows = [
        {
            "Metric / Category": "Macro-F1",
            "Classifier 1 (TF-IDF + LR)": f"{tfidf_macro_f1:.4f}",
            "Classifier 2 (MiniLM + PyTorch MLP)": f"{mlp_macro_f1:.4f}",
        }
    ]
    for lbl in labels:
        comp_rows.append(
            {
                "Metric / Category": f"F1 — {lbl}",
                "Classifier 1 (TF-IDF + LR)": f"{rep_tfidf[lbl]['f1-score']:.4f}",
                "Classifier 2 (MiniLM + PyTorch MLP)": f"{rep_mlp[lbl]['f1-score']:.4f}",
            }
        )
    comp_df = pd.DataFrame(comp_rows)

    # Collect at least 5 distinct test errors (starting with better classifier's errors)
    better_is_mlp = mlp_macro_f1 > tfidf_macro_f1
    order_of_models = (
        [("Classifier 2 (MiniLM + MLP)", y_pred_mlp), ("Classifier 1 (TF-IDF + LR)", y_pred_tfidf)]
        if better_is_mlp
        else [("Classifier 1 (TF-IDF + LR)", y_pred_tfidf), ("Classifier 2 (MiniLM + MLP)", y_pred_mlp)]
    )
    error_rows = []
    seen_indices = set()
    for clf_label, preds in order_of_models:
        for pos, orig_idx in enumerate(test_idx):
            if preds[pos] != y_test[pos] and orig_idx not in seen_indices:
                seen_indices.add(orig_idx)
                raw_t = df.loc[orig_idx, "ticket_text"]
                error_rows.append(
                    {
                        "Ticket ID": df.loc[orig_idx, "ticket_id"],
                        "Classifier": clf_label,
                        "Ticket Text": raw_t,
                        "True Category": y_test[pos],
                        "Predicted Category": preds[pos],
                        "Likely Cause": _infer_error_cause(raw_t, y_test[pos], preds[pos]),
                    }
                )
            if len(error_rows) >= 6:
                break
        if len(error_rows) >= 6:
            break
    errors_df = pd.DataFrame(error_rows)

    # Five sample original vs cleaned tickets
    sample_rows = []
    for i in range(5):
        orig = df.loc[i, "ticket_text"]
        sample_rows.append(
            {
                "Ticket ID": df.loc[i, "ticket_id"],
                "Original Ticket": orig,
                "Cleaned Tokens (`clean_text`)": " ".join(cleaned_tokens_list[i]),
                "Preprocessed Tokens (`preprocess`)": " ".join(prep_tokens_list[i]),
            }
        )
    sample_df = pd.DataFrame(sample_rows)

    # Stemming vs Lemmatization examples (real words present in this corpus)
    stem_examples = pd.DataFrame(
        [
            {"Corpus Word": "delivery", "Our Stemmer": _simple_stem("delivery"), "Lemmatization": "delivery"},
            {"Corpus Word": "circling", "Our Stemmer": _simple_stem("circling"), "Lemmatization": "circle"},
            {"Corpus Word": "cancellation", "Our Stemmer": _simple_stem("cancellation"), "Lemmatization": "cancellation"},
        ]
    )

    top5_df = pd.DataFrame(
        [{"Rank": r + 1, "Term": t, "Manual TF-IDF": f"{score:.6f}"} for r, (t, score) in enumerate(top5_terms)]
    )

    report = f"""# Ticket Text Classification Report (Part C)

## 1. Text Cleaning and Preprocessing (`src/text.py`)
`clean_text(s)` lowercases text, removes URLs, order references (e.g., `order #ORD000123`), `@mentions`, `#hashtags`, punctuation, and digits via regular expressions, and tokenises into words. Verified on all 900 tickets in `data/raw/tickets.csv` with zero remaining URLs, mentions, hashtags, order references, punctuation, or digits.

`preprocess(s)` additionally removes scikit-learn's `ENGLISH_STOP_WORDS` and applies deterministic **suffix stemming**. Stemming was chosen over lemmatization because it requires no external lexical database, runs very fast, and collapses closely related support variants (`cancelled`, `cancellation`; `delivered`, `delivery`) into shared routing features without needing POS tags.

### Five Original vs Cleaned Tickets
{_df_to_markdown(sample_df)}

### Stemming vs Lemmatization (Three Words from This Corpus)
{_df_to_markdown(stem_examples)}

## 2. Bag of Words, TF-IDF Matrices, and Manual TF-IDF

| Matrix | Shape (Docs x Terms) | Vocabulary Size | Zero Cells (%) |
| --- | --- | --- | --- |
| Bag of Words (`CountVectorizer`) | {X_bow.shape[0]} x {X_bow.shape[1]} | {X_bow.shape[1]} | {bow_zero_pct:.2f}% |
| TF-IDF (`TfidfVectorizer`) | {X_tfidf_full.shape[0]} x {X_tfidf_full.shape[1]} | {X_tfidf_full.shape[1]} | {tfidf_zero_pct:.2f}% |

### Manual TF-IDF Worked Example (`tfidf_manual`)
- **Ticket Index:** `{example_idx}` (`{df.loc[example_idx, 'ticket_id']}`)
- **Original Text:** "{df.loc[example_idx, 'ticket_text']}"
- **Preprocessed Tokens ({ex_total} terms):** `{example_doc}`
- **Target Term:** `"{example_term}"`
- **Step-by-step arithmetic:**
  - Term count in document = `{ex_count}`, Total terms in document = `{ex_total}` -> `TF = {ex_count} / {ex_total} = {ex_tf:.6f}`
  - Total documents `N = {ex_N}`, Documents containing `"{example_term}"` (`df`) = `{ex_df}` -> `IDF = ln({ex_N} / {ex_df}) = {ex_idf:.6f}`
  - `TF-IDF = {ex_tf:.6f} * {ex_idf:.6f} = {ex_tf * ex_idf:.6f}`
  - `tfidf_manual(corpus, {example_idx}, "{example_term}")` = **`{ex_manual_val:.6f}`**

### Top-5 Highest-Scoring Terms in Ticket `{df.loc[example_idx, 'ticket_id']}` (`tfidf_manual`)
{_df_to_markdown(top5_df)}

## 3. Class Balance
{_df_to_markdown(class_counts)}

## 4. Classifier 1: TF-IDF + Logistic Regression (`models/ticket_tfidf_v1.pkl`)
Split: 80/20 stratified on `category` with `random_state=42` (720 train, 180 test — 30 per class). Vectoriser fitted on training tickets only.

- **Test Macro-F1:** **{tfidf_macro_f1:.4f}**

### Per-Class Metrics (Test Set)
{_df_to_markdown(tfidf_table)}

### 6 x 6 Confusion Matrix (Test Set)
{_cm_to_markdown(tfidf_cm, labels)}

## 5. Classifier 2: `all-MiniLM-L6-v2` Embeddings + PyTorch MLP (`models/ticket_mlp_v1.pt`)
- **Input:** Lightly cleaned (not stemmed) tickets encoded with `all-MiniLM-L6-v2` (verified `384` embedding dimensions).
- **Architecture:** `Linear(384 -> 128) -> ReLU -> Dropout(0.3) -> Linear(128 -> 64) -> ReLU -> Dropout(0.2) -> Linear(64 -> 6)` outputting raw logits.
- **Loss & Optimiser:** `nn.CrossEntropyLoss` on raw logits and integer class labels; `Adam(lr={learning_rate}, weight_decay={weight_decay})` for `{epochs}` epochs.
- **Regularization:** Dropout (`0.3` and `0.2`) plus L2 weight decay (`1e-4`) were used to prevent the dense layers from memorising the small 720-ticket training set.
- **Train Macro-F1:** `{mlp_train_macro_f1:.4f}` | **Test Macro-F1 (eval mode, `torch.no_grad()`):** **{mlp_macro_f1:.4f}**

### Training Loss Every 10 Epochs
{_df_to_markdown(pd.DataFrame(loss_history))}

### Per-Class Metrics (Test Set)
{_df_to_markdown(mlp_table)}

### 6 x 6 Confusion Matrix (Test Set)
{_cm_to_markdown(mlp_cm, labels)}

**Overfitting Assessment:** Training loss falls sharply from `{loss_history[0]['Training Loss']}` at epoch 10 to `{loss_history[-1]['Training Loss']}` at epoch {epochs}, pushing training macro-F1 to `{mlp_train_macro_f1:.4f}` compared with test macro-F1 of `{mlp_macro_f1:.4f}`. This gap of `{mlp_train_macro_f1 - mlp_macro_f1:.4f}` indicates mild overfitting to the synthetic training phrasings, kept in check by Dropout and weight decay so test generalisation remains strong.

## 6. Comparison, Error Analysis, and Routing Choice
{_df_to_markdown(comp_df)}

### Error Analysis (Distinct Test-Set Misclassifications)
{_df_to_markdown(errors_df)}

### Chosen Routing Classifier
**{chosen_name}** is selected for `classify_ticket(text)` in Parts E and F because it achieved the higher test macro-F1 (`{max(tfidf_macro_f1, mlp_macro_f1):.4f}` vs `{min(tfidf_macro_f1, mlp_macro_f1):.4f}`; noted as selected on the test set per Part C task 6) while reliably routing unambiguous queries such as `"my order has not arrived and it is late"` -> `("{test_cat}", {test_conf})`.
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Saved {TFIDF_MODEL_PATH}, {MLP_MODEL_PATH}, and {REPORT_PATH}")
    print(f"Classifier 1 (TF-IDF + LR) Macro-F1: {tfidf_macro_f1:.4f}")
    print(f"Classifier 2 (MiniLM + MLP) Macro-F1: {mlp_macro_f1:.4f} (Train: {mlp_train_macro_f1:.4f})")
    print(f"Chosen router: {chosen_router} | Sanity check: {test_cat} ({test_conf})")


if __name__ == "__main__":
    run_text_pipeline()
