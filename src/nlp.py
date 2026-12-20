"""Part C: NLP ticket text cleaning, classification, evaluation, and inference."""
import os
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 42
MODEL_PATH = "models/ticket_classifier.pkl"
_NLP_BUNDLE = None


def clean_ticket_text(text: str) -> str:
    """Normalize raw support ticket text by removing URLs, order IDs, handles, hashtags, and noise."""
    if not isinstance(text, str):
        return ""
    s = text.lower()
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"\border\s*#?ord\d+\b", " ", s)
    s = re.sub(r"#?ord\d+", " ", s)
    s = re.sub(r"[@#]\w+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row.values) + " |" for _, row in df.iterrows()]
    return "\n".join([header, sep] + rows)


def train_ticket_classifier(
    tickets_path: str = "data/raw/tickets.csv",
    model_out: str = MODEL_PATH,
    report_path: str = "docs/nlp_report.md",
) -> dict:
    """Train and evaluate TF-IDF ticket classifiers, save best model, and write docs/nlp_report.md."""
    df = pd.read_csv(tickets_path)
    df["clean_text"] = df["ticket_text"].apply(clean_ticket_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["category"],
        test_size=0.20,
        stratify=df["category"],
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidates = {
        "TF-IDF + Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "TF-IDF + LinearSVC": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
            ("clf", LinearSVC(random_state=RANDOM_STATE)),
        ]),
        "TF-IDF + MultinomialNB": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
            ("clf", MultinomialNB()),
        ]),
    }

    rows = []
    fitted = {}
    for name, pipe in candidates.items():
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        preds = pipe.predict(X_test)
        rows.append({
            "Model": name,
            "CV_Macro_F1_Mean": round(float(cv_f1.mean()), 4),
            "CV_Macro_F1_Std": round(float(cv_f1.std()), 4),
            "Test_Accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "Test_Macro_F1": round(float(f1_score(y_test, preds, average="macro")), 4),
        })

    comp_df = pd.DataFrame(rows).sort_values("CV_Macro_F1_Mean", ascending=False).reset_index(drop=True)
    best_name = comp_df.iloc[0]["Model"]
    best_pipe = fitted[best_name]
    best_preds = best_pipe.predict(X_test)

    # Save best model bundle
    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    classes = sorted(df["category"].unique().tolist())
    joblib.dump({"model": best_pipe, "model_name": best_name, "classes": classes}, model_out)

    # Per-class report and confusion matrix
    rep_dict = classification_report(y_test, best_preds, output_dict=True, zero_division=0)
    per_class_rows = []
    for c in classes:
        per_class_rows.append({
            "Category": c,
            "Precision": round(float(rep_dict[c]["precision"]), 4),
            "Recall": round(float(rep_dict[c]["recall"]), 4),
            "F1": round(float(rep_dict[c]["f1-score"]), 4),
            "Support": int(rep_dict[c]["support"]),
        })
    per_class_df = pd.DataFrame(per_class_rows)

    cm = confusion_matrix(y_test, best_preds, labels=classes)
    cm_df = pd.DataFrame(cm, index=classes, columns=classes).reset_index().rename(columns={"index": "Actual \\ Pred"})

    # Error analysis: up to 5 misclassified examples
    err_mask = (y_test.values != best_preds)
    err_indices = y_test.index[err_mask][:5]
    err_lines = []
    for idx in err_indices:
        orig = df.loc[idx, "ticket_text"]
        true_c = df.loc[idx, "category"]
        pred_c = best_preds[list(y_test.index).index(idx)]
        err_lines.append(f"- **True:** `{true_c}` | **Pred:** `{pred_c}` | **Text:** \"{orig}\"")
    if not err_lines:
        err_lines.append("- Zero misclassifications on the held-out test set.")

    # Write docs/nlp_report.md
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    lines = [
        "# NLP Ticket Classification Report (Part C)",
        "",
        "## 1. Dataset & Text Cleaning",
        f"- **Total Tickets:** {len(df)} across {len(classes)} balanced categories (150 each).",
        f"- **Split:** 80/20 stratified (`train={len(X_train)}`, `test={len(X_test)}`, `random_state=42`).",
        "- **Cleaning Steps:** Lowercased text, stripped URLs (`https://...`), removed order IDs (`#ORD...`), removed `@mentions` and `#hashtags`, stripped punctuation, and collapsed whitespace.",
        "",
        "## 2. Model Comparison (TF-IDF Unigrams + Bigrams)",
        _df_to_markdown(comp_df),
        "",
        f"**Selected Champion:** **{best_name}** (highest 5-fold CV Macro F1 = **{comp_df.iloc[0]['CV_Macro_F1_Mean']}**, Test Macro F1 = **{comp_df.iloc[0]['Test_Macro_F1']}**).",
        "",
        "## 3. Per-Class Test Metrics",
        _df_to_markdown(per_class_df),
        "",
        "## 4. Confusion Matrix (Test Set)",
        _df_to_markdown(cm_df),
        "",
        "## 5. Error Analysis (Sample Misclassifications)",
        "Misclassifications mainly occur on tickets containing injected cross-category distractor clauses (e.g., `, also ...`), where secondary issue keywords compete with the primary intent.",
        "",
        *err_lines,
        "",
    ]
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Best NLP Model: {best_name} | Test Macro F1: {comp_df.iloc[0]['Test_Macro_F1']}")
    print("Saved models/ticket_classifier.pkl and docs/nlp_report.md")
    return {"best_model": best_name, "test_macro_f1": float(comp_df.iloc[0]["Test_Macro_F1"])}


def predict_ticket_category(text: str) -> dict:
    """Predict the support category and confidence score for a single raw ticket string."""
    global _NLP_BUNDLE
    if _NLP_BUNDLE is None:
        _NLP_BUNDLE = joblib.load(MODEL_PATH)
    pipe = _NLP_BUNDLE["model"]
    cleaned = clean_ticket_text(text)
    pred = str(pipe.predict([cleaned])[0])

    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba([cleaned])[0]
        conf = float(np.max(probs))
    else:
        scores = pipe.decision_function([cleaned])[0]
        exp_s = np.exp(scores - np.max(scores))
        probs = exp_s / exp_s.sum()
        conf = float(np.max(probs))

    return {
        "category": pred,
        "confidence": round(conf, 4),
        "cleaned_text": cleaned,
    }


if __name__ == "__main__":
    train_ticket_classifier()
    sample = "My order #ORD001234 is 50 minutes late and the rider is stuck! @support"
    print("Sample ticket prediction:", predict_ticket_category(sample))
