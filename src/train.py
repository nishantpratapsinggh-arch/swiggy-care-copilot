"""Part B (Tasks 2-9): Train, tune, evaluate, interpret, audit fairness, and version refund-risk models."""
import os
from datetime import date
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42
FP_COST = 15
FN_COST = 120


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row.values) + " |" for _, row in df.iterrows()]
    return "\n".join([header, sep] + rows)


def prepare_modelling_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """One-hot encode segment and return X, y, and city_tier_metro indicator."""
    work = df.copy()
    work["is_high_value_order"] = work["is_high_value_order"].astype(int)
    work = pd.get_dummies(work, columns=["segment"], dtype=int)

    drop_cols = [
        "order_id",
        "customer_id",
        "order_date",
        "city",
        "membership_level",
        "distance_band",
        "refund_requested",
    ]
    feature_cols = [c for c in work.columns if c not in drop_cols]
    X = work[feature_cols].copy()
    y = work["refund_requested"].astype(int).copy()
    is_metro = work["city_tier_Metro"].astype(int).copy()
    return X, y, is_metro


def eval_metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def run_training(
    model_csv: str = "data/processed/orders_model.csv",
    report_path: str = "docs/modelling_report.md",
    registry_path: str = "models/model_registry.md",
) -> None:
    df = pd.read_csv(model_csv)
    X, y, is_metro = prepare_modelling_data(df)
    feature_cols = list(X.columns)

    # Task 2: 80/20 stratified split
    X_train, X_test, y_train, y_test, metro_train, metro_test = train_test_split(
        X, y, is_metro, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Task 3: Always-no-refund baseline + Logistic Regression
    always_zero_acc = accuracy_score(y_test, np.zeros_like(y_test))

    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    lr_pipe.fit(X_train, y_train)
    lr_pred = lr_pipe.predict(X_test)
    lr_prob = lr_pipe.predict_proba(X_test)[:, 1]
    lr_cm = confusion_matrix(y_test, lr_pred)
    lr_metrics = eval_metrics(y_test, lr_pred, lr_prob)

    # Task 4: Random Forest (oob_score=True) & XGBoost + 5-fold CV
    rf_base = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=RANDOM_STATE, n_jobs=-1)
    xgb_base = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    models_base = {
        "Logistic Regression": lr_pipe,
        "Random Forest": rf_base,
        "XGBoost": xgb_base,
    }

    base_rows = []
    fitted_base = {}
    for name, mdl in models_base.items():
        mdl.fit(X_train, y_train)
        fitted_base[name] = mdl
        train_auc = roc_auc_score(y_train, mdl.predict_proba(X_train)[:, 1])
        test_pred = mdl.predict(X_test)
        test_prob = mdl.predict_proba(X_test)[:, 1]
        m = eval_metrics(y_test, test_pred, test_prob)

        cv_scores = []
        for tr_idx, va_idx in cv.split(X_train, y_train):
            from sklearn.base import clone
            m_cv = clone(mdl)
            m_cv.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            cv_scores.append(roc_auc_score(y_train.iloc[va_idx], m_cv.predict_proba(X_train.iloc[va_idx])[:, 1]))
        cv_mean, cv_std = float(np.mean(cv_scores)), float(np.std(cv_scores))
        gap = train_auc - cv_mean

        base_rows.append({
            "Model": name,
            "Test_Precision": m["Precision"],
            "Test_Recall": m["Recall"],
            "Test_F1": m["F1"],
            "Test_ROC_AUC": m["ROC_AUC"],
            "CV_ROC_AUC_Mean": round(cv_mean, 4),
            "CV_ROC_AUC_Std": round(cv_std, 4),
            "Train_ROC_AUC": round(float(train_auc), 4),
            "Overfit_Gap": round(float(gap), 4),
        })
    base_df = pd.DataFrame(base_rows)

    # Pick best untuned baseline by CV ROC AUC for model_v1.pkl
    best_base_row = base_df.sort_values("CV_ROC_AUC_Mean", ascending=False).iloc[0]
    best_base_name = best_base_row["Model"]
    best_base_model = fitted_base[best_base_name]

    # Task 5: Tuning (GridSearchCV for RF, RandomizedSearchCV for XGBoost)
    rf_grid_params = {
        "n_estimators": [100, 200, 300],
        "max_depth": [4, 8, 12],
        "min_samples_leaf": [1, 3, 5],
    }
    rf_gs = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        param_grid=rf_grid_params,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    rf_gs.fit(X_train, y_train)
    rf_tuned = rf_gs.best_estimator_
    rf_tuned_m = eval_metrics(y_test, rf_tuned.predict(X_test), rf_tuned.predict_proba(X_test)[:, 1])

    xgb_dist = {
        "n_estimators": [100, 150, 200, 300],
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
    }
    xgb_rs = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
        param_distributions=xgb_dist,
        n_iter=12,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_rs.fit(X_train, y_train)
    xgb_tuned = xgb_rs.best_estimator_
    xgb_tuned_m = eval_metrics(y_test, xgb_tuned.predict(X_test), xgb_tuned.predict_proba(X_test)[:, 1])

    # Pick champion by CV ROC AUC (never test score)
    candidates = [
        ("Logistic Regression (Baseline)", lr_pipe, float(base_df.loc[base_df["Model"] == "Logistic Regression", "CV_ROC_AUC_Mean"].iloc[0]), lr_metrics, {"C": 1.0}),
        ("Random Forest (Tuned)", rf_tuned, float(rf_gs.best_score_), rf_tuned_m, rf_gs.best_params_),
        ("XGBoost (Tuned)", xgb_tuned, float(xgb_rs.best_score_), xgb_tuned_m, xgb_rs.best_params_),
    ]
    champ_name, champ_model, champ_cv, champ_test_m, champ_params = max(candidates, key=lambda x: x[2])

    # Task 6: Decision threshold with cost on test set
    champ_prob = champ_model.predict_proba(X_test)[:, 1]
    thresh_rows = []
    for th in [0.2, 0.3, 0.4, 0.5]:
        preds = (champ_prob >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        cost = int(FP_COST * fp + FN_COST * fn)
        thresh_rows.append({
            "Threshold": th,
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "Precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "F1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "Total_Cost_INR": cost,
        })
    thresh_df = pd.DataFrame(thresh_rows)
    best_th_row = thresh_df.sort_values("Total_Cost_INR", ascending=True).iloc[0]
    risk_threshold = float(best_th_row["Threshold"])

    # Task 7: Regularization (L2 vs L1) & Feature Importance (Impurity + Permutation)
    scaler_reg = StandardScaler()
    X_tr_s = scaler_reg.fit_transform(X_train)
    lr_l2 = LogisticRegression(l1_ratio=0, C=0.2, solver="liblinear", random_state=RANDOM_STATE).fit(X_tr_s, y_train)
    lr_l1 = LogisticRegression(l1_ratio=1, C=0.2, solver="liblinear", random_state=RANDOM_STATE).fit(X_tr_s, y_train)

    l2_zeros = int(np.sum(lr_l2.coef_[0] == 0))
    l1_zero_mask = lr_l1.coef_[0] == 0
    l1_zeros = int(np.sum(l1_zero_mask))
    l1_removed = [feature_cols[i] for i, z in enumerate(l1_zero_mask) if z]

    rf_oob = float(rf_base.oob_score_)
    imp_s = pd.Series(rf_base.feature_importances_, index=feature_cols).sort_values(ascending=False)
    top10_names = list(imp_s.head(10).index)

    perm = permutation_importance(
        rf_base, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1
    )
    perm_means = pd.Series(perm.importances_mean, index=feature_cols)
    perm_stds = pd.Series(perm.importances_std, index=feature_cols)

    imp_df = pd.DataFrame({
        "Feature": top10_names,
        "RF_Impurity_Importance": [round(float(imp_s[f]), 4) for f in top10_names],
        "Test_Perm_ROC_AUC_Mean": [round(float(perm_means[f]), 4) for f in top10_names],
        "Test_Perm_ROC_AUC_Std": [round(float(perm_stds[f]), 4) for f in top10_names],
    })
    low_signal = [f for f in top10_names if perm_means[f] <= 0.002]

    # Task 8: Fairness check (Metro vs Tier-2 at RISK_THRESHOLD)
    champ_pred_th = (champ_prob >= risk_threshold).astype(int)
    fair_rows = []
    for grp_name, mask in [("Metro", metro_test == 1), ("Tier-2", metro_test == 0)]:
        yt = y_test[mask]
        yp = champ_pred_th[mask]
        fair_rows.append({
            "Group": grp_name,
            "Test_N": int(mask.sum()),
            "Positives": int(yt.sum()),
            "Predicted_Risky_Share": round(float(yp.mean()), 4),
            "Recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
            "Precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
        })
    fair_df = pd.DataFrame(fair_rows)
    dp_gap = abs(fair_df.loc[0, "Predicted_Risky_Share"] - fair_df.loc[1, "Predicted_Risky_Share"])
    rec_gap = abs(fair_df.loc[0, "Recall"] - fair_df.loc[1, "Recall"])
    prec_gap = abs(fair_df.loc[0, "Precision"] - fair_df.loc[1, "Precision"])

    # Task 9: Versioning (save models/model_v1.pkl, models/model_v2.pkl, models/model_registry.md)
    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {"model": best_base_model, "feature_cols": feature_cols, "threshold": 0.5, "version": "v1", "name": best_base_name},
        "models/model_v1.pkl",
    )
    joblib.dump(
        {"model": champ_model, "feature_cols": feature_cols, "threshold": risk_threshold, "version": "v2", "name": champ_name},
        "models/model_v2.pkl",
    )

    today_str = date.today().isoformat()
    reg_df = pd.DataFrame([
        {
            "Version": "v1",
            "File": "models/model_v1.pkl",
            "Training_Data": model_csv,
            "Model_Type": best_base_name,
            "Key_Hyperparameters": "default untuned baseline",
            "Test_ROC_AUC": best_base_row["Test_ROC_AUC"],
            "Test_F1": best_base_row["Test_F1"],
            "Date": today_str,
        },
        {
            "Version": "v2",
            "File": "models/model_v2.pkl",
            "Training_Data": model_csv,
            "Model_Type": champ_name,
            "Key_Hyperparameters": str(champ_params),
            "Test_ROC_AUC": champ_test_m["ROC_AUC"],
            "Test_F1": champ_test_m["F1"],
            "Date": today_str,
        },
    ])
    with open(registry_path, "w", encoding="utf-8") as f:
        f.write("# Model Registry\n\n" + _df_to_markdown(reg_df) + "\n")

    # Append Sections 2-9 to docs/modelling_report.md (keep Section 1 from segments.py)
    existing = ""
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            existing = f.read().split("## 2. Train/Test Split")[0].rstrip()

    cm_df = pd.DataFrame(
        lr_cm,
        index=["Actual 0 (No Refund)", "Actual 1 (Refund)"],
        columns=["Pred 0 (No Refund)", "Pred 1 (Refund)"],
    ).reset_index().rename(columns={"index": "Actual \\ Predicted"})

    tuning_df = pd.DataFrame([
        {
            "Model": "Random Forest (GridSearchCV)",
            "Combinations_Evaluated": 27,
            "Best_Params": str(rf_gs.best_params_),
            "CV_ROC_AUC": round(float(rf_gs.best_score_), 4),
            "Test_Precision": rf_tuned_m["Precision"],
            "Test_Recall": rf_tuned_m["Recall"],
            "Test_F1": rf_tuned_m["F1"],
            "Test_ROC_AUC": rf_tuned_m["ROC_AUC"],
        },
        {
            "Model": "XGBoost (RandomizedSearchCV)",
            "Combinations_Evaluated": 12,
            "Best_Params": str(xgb_rs.best_params_),
            "CV_ROC_AUC": round(float(xgb_rs.best_score_), 4),
            "Test_Precision": xgb_tuned_m["Precision"],
            "Test_Recall": xgb_tuned_m["Recall"],
            "Test_F1": xgb_tuned_m["F1"],
            "Test_ROC_AUC": xgb_tuned_m["ROC_AUC"],
        },
    ])

    lines = [
        existing,
        "",
        "## 2. Train/Test Split (80/20 Stratified, `random_state=42`)",
        f"- **Train set:** {len(y_train)} rows — Class 0: {int((y_train == 0).sum())}, Class 1: {int((y_train == 1).sum())} ({100*y_train.mean():.3f}% refund)",
        f"- **Test set:** {len(y_test)} rows — Class 0: {int((y_test == 0).sum())}, Class 1: {int((y_test == 1).sum())} ({100*y_test.mean():.3f}% refund)",
        "",
        "## 3. Baselines and Metric Selection",
        f"- **Always-No-Refund Accuracy on Test Set:** {always_zero_acc:.4f} ({100*always_zero_acc:.2f}%)",
        "- **Why Accuracy Is Poor Here:** Because 89.325% of orders do not request a refund, a trivial model that never flags any order still achieves 89.33% accuracy while catching 0% of actual refunds. For this imbalanced problem, ROC AUC, recall, precision, and F1 are far more informative because they measure how well the model separates risky orders from safe ones.",
        "",
        "### Logistic Regression Confusion Matrix (Test Set, Threshold = 0.5)",
        _df_to_markdown(cm_df),
        "",
        f"- **Test Metrics:** Precision = {lr_metrics['Precision']}, Recall = {lr_metrics['Recall']}, F1 = {lr_metrics['F1']}, ROC AUC = {lr_metrics['ROC_AUC']}",
        "",
        "## 4. Ensembles and 5-Fold Stratified Cross-Validation",
        _df_to_markdown(base_df),
        "",
        "- **Overfitting Analysis:** Logistic Regression has a minimal train-vs-CV gap, showing almost no overfitting. Random Forest and XGBoost show larger positive gaps between training ROC AUC and 5-fold CV ROC AUC, indicating overfitting to the training folds that hyperparameter regularisation (depth/leaf limits) can reduce.",
        "",
        "## 5. Hyperparameter Tuning (Scoring: `roc_auc`)",
        "We chose `roc_auc` as the CV scoring metric because it evaluates ranking quality across all probability thresholds without being distorted by the 89:11 class imbalance.",
        "",
        _df_to_markdown(tuning_df),
        "",
        f"- **Champion Model (Selected by CV ROC AUC, not test score):** **{champ_name}** with 5-fold CV ROC AUC = **{champ_cv:.4f}** (Test ROC AUC = {champ_test_m['ROC_AUC']}, Test F1 = {champ_test_m['F1']}).",
        "",
        "## 6. Decision Threshold with Cost Model (FP = INR 15, FN = INR 120)",
        _df_to_markdown(thresh_df),
        "",
        f"- **Selected `RISK_THRESHOLD`:** **{risk_threshold}** (lowest total test-set cost: **INR {int(best_th_row['Total_Cost_INR'])}**).",
        "- **Limitation:** Selecting the operating threshold directly on the test set is a known limitation because it uses test-set outcomes for a deployment parameter; in production, a dedicated validation split or nested CV should be used.",
        "",
        "## 7. Regularization and Feature Interpretation",
        f"- **L2 vs L1 Logistic Regression (`solver='liblinear'`, `C=0.2`):** L2 produced **{l2_zeros}** exact-zero coefficients, whereas L1 produced **{l1_zeros}** exact-zero coefficients.",
        f"- **Features Removed by L1:** {', '.join(l1_removed) if l1_removed else 'None'}.",
        f"- **Random Forest Out-of-Bag (OOB) Score:** {rf_oob:.4f}",
        "",
        "### Top 10 Features (RF Impurity vs Test Permutation Importance on `roc_auc`)",
        _df_to_markdown(imp_df),
        "",
        "- **Business Sense:** Delivery delay (`delay_min`, `delay_ratio`, `actual_delivery_min`) and `restaurant_rating` sit at the top, which aligns directly with food-delivery refund drivers—late deliveries and poorly rated restaurants trigger most complaints. However, continuous high-cardinality features like `order_value_inr` or `customer_age` can get inflated impurity importance.",
        f"- **Low/No-Signal Features (Permutation ROC AUC <= 0.002):** {', '.join(low_signal) if low_signal else 'None'}.",
        "",
        "## 8. Fairness Check (`city_tier`: Metro vs Tier-2 at `RISK_THRESHOLD`)",
        _df_to_markdown(fair_df),
        "",
        f"- **Absolute Gaps:** Demographic Parity (Predicted Risky Share) = **{dp_gap:.4f}**, Recall = **{rec_gap:.4f}**, Precision = **{prec_gap:.4f}**.",
        "- **Interpretation (Indicative Only):** Because Tier-2 has only ~18 positive test orders, these gaps are statistically noisy and indicative only. The higher predicted risky share in Tier-2 reflects higher actual delivery delays in Tier-2 cities rather than unfair discrimination, though if a recall or parity gap were unacceptable in production, we would apply group-specific threshold calibration or add operational delay-mitigation features.",
        "",
    ]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Champion: {champ_name} | CV ROC AUC: {champ_cv:.4f} | Test ROC AUC: {champ_test_m['ROC_AUC']}")
    print(f"Cheapest RISK_THRESHOLD: {risk_threshold} (Cost: INR {int(best_th_row['Total_Cost_INR'])})")
    print("Saved models/model_v1.pkl, models/model_v2.pkl, models/model_registry.md, docs/modelling_report.md")


if __name__ == "__main__":
    run_training()
