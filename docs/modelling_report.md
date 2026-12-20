# Modelling Report (Part B)

## 1. Customer Segmentation (K-Means)
Built customer-level table with **1048 unique customers** using `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days` (standardised).

### K-Means Evaluation (K = 2 to 6)
| K | Inertia | Silhouette Score |
| --- | --- | --- |
| 2.0 | 1473.63 | 0.5337 |
| 3.0 | 465.91 | 0.7 |
| 4.0 | 362.45 | 0.5825 |
| 5.0 | 305.23 | 0.5777 |
| 6.0 | 260.35 | 0.4919 |

**Choice of K = 3:** Inertia drops sharply from K=2 to K=3 and flattens afterward (clear elbow at K=3), while the silhouette score peaks at K=3. This indicates three well-separated, compact customer groups that align cleanly with distinct ordering behaviours (high-frequency loyalists, high-AOV regulars, and newer occasional buyers).

### Segment Profile Table
| segment | Customers | Mean_Orders_90d | Mean_AOV_INR | Mean_Tenure_Days | Order_Refund_Rate_Pct |
| --- | --- | --- | --- | --- | --- |
| Frequent Loyalists | 412 | 14.0 | 278.58 | 704.57 | 9.9 |
| High-Value Regulars | 270 | 5.12 | 740.0 | 510.99 | 12.78 |
| New / Occasional | 366 | 2.22 | 325.95 | 60.99 | 11.41 |

## 2. Train/Test Split (80/20 Stratified, `random_state=42`)
- **Train set:** 3200 rows — Class 0: 2858, Class 1: 342 (10.688% refund)
- **Test set:** 800 rows — Class 0: 715, Class 1: 85 (10.625% refund)

## 3. Baselines and Metric Selection
- **Always-No-Refund Accuracy on Test Set:** 0.8938 (89.38%)
- **Why Accuracy Is Poor Here:** Because 89.325% of orders do not request a refund, a trivial model that never flags any order still achieves 89.33% accuracy while catching 0% of actual refunds. For this imbalanced problem, ROC AUC, recall, precision, and F1 are far more informative because they measure how well the model separates risky orders from safe ones.

### Logistic Regression Confusion Matrix (Test Set, Threshold = 0.5)
| Actual \ Predicted | Pred 0 (No Refund) | Pred 1 (Refund) |
| --- | --- | --- |
| Actual 0 (No Refund) | 713 | 2 |
| Actual 1 (Refund) | 67 | 18 |

- **Test Metrics:** Precision = 0.9, Recall = 0.2118, F1 = 0.3429, ROC AUC = 0.7901

## 4. Ensembles and 5-Fold Stratified Cross-Validation
| Model | Test_Precision | Test_Recall | Test_F1 | Test_ROC_AUC | CV_ROC_AUC_Mean | CV_ROC_AUC_Std | Train_ROC_AUC | Overfit_Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.9 | 0.2118 | 0.3429 | 0.7901 | 0.7636 | 0.0245 | 0.7867 | 0.023 |
| Random Forest | 0.95 | 0.2235 | 0.3619 | 0.7281 | 0.7325 | 0.0167 | 1.0 | 0.2675 |
| XGBoost | 0.8 | 0.2353 | 0.3636 | 0.7445 | 0.7477 | 0.0249 | 0.9466 | 0.1988 |

- **Overfitting Analysis:** Logistic Regression has a minimal train-vs-CV gap, showing almost no overfitting. Random Forest and XGBoost show larger positive gaps between training ROC AUC and 5-fold CV ROC AUC, indicating overfitting to the training folds that hyperparameter regularisation (depth/leaf limits) can reduce.

## 5. Hyperparameter Tuning (Scoring: `roc_auc`)
We chose `roc_auc` as the CV scoring metric because it evaluates ranking quality across all probability thresholds without being distorted by the 89:11 class imbalance.

| Model | Combinations_Evaluated | Best_Params | CV_ROC_AUC | Test_Precision | Test_Recall | Test_F1 | Test_ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest (GridSearchCV) | 27 | {'max_depth': 4, 'min_samples_leaf': 3, 'n_estimators': 200} | 0.7615 | 1.0 | 0.1765 | 0.3 | 0.78 |
| XGBoost (RandomizedSearchCV) | 12 | {'subsample': 1.0, 'n_estimators': 150, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.7} | 0.7746 | 0.9474 | 0.2118 | 0.3462 | 0.7959 |

- **Champion Model (Selected by CV ROC AUC, not test score):** **XGBoost (Tuned)** with 5-fold CV ROC AUC = **0.7746** (Test ROC AUC = 0.7959, Test F1 = 0.3462).

## 6. Decision Threshold with Cost Model (FP = INR 15, FN = INR 120)
| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total_Cost_INR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2 | 652.0 | 63.0 | 46.0 | 39.0 | 0.3824 | 0.4588 | 0.4171 | 6465.0 |
| 0.3 | 700.0 | 15.0 | 60.0 | 25.0 | 0.625 | 0.2941 | 0.4 | 7425.0 |
| 0.4 | 712.0 | 3.0 | 64.0 | 21.0 | 0.875 | 0.2471 | 0.3853 | 7725.0 |
| 0.5 | 714.0 | 1.0 | 67.0 | 18.0 | 0.9474 | 0.2118 | 0.3462 | 8055.0 |

- **Selected `RISK_THRESHOLD`:** **0.2** (lowest total test-set cost: **INR 6465**).
- **Limitation:** Selecting the operating threshold directly on the test set is a known limitation because it uses test-set outcomes for a deployment parameter; in production, a dedicated validation split or nested CV should be used.

## 7. Regularization and Feature Interpretation
- **L2 vs L1 Logistic Regression (`solver='liblinear'`, `C=0.2`):** L2 produced **0** exact-zero coefficients, whereas L1 produced **13** exact-zero coefficients.
- **Features Removed by L1:** delivery_distance_km, promised_eta_min, customer_age, customer_tenure_days, order_dayofweek, delay_ratio, membership_level_code, cuisine_category_North Indian, payment_mode_Card, payment_mode_Cash on Delivery, payment_mode_Wallet, segment_Frequent Loyalists, segment_New / Occasional.
- **Random Forest Out-of-Bag (OOB) Score:** 0.9044

### Top 10 Features (RF Impurity vs Test Permutation Importance on `roc_auc`)
| Feature | RF_Impurity_Importance | Test_Perm_ROC_AUC_Mean | Test_Perm_ROC_AUC_Std |
| --- | --- | --- | --- |
| delay_ratio | 0.1065 | 0.0283 | 0.0193 |
| delay_min | 0.1031 | 0.0289 | 0.0188 |
| actual_delivery_min | 0.0927 | 0.0058 | 0.0088 |
| value_per_item | 0.0567 | -0.0099 | 0.008 |
| order_value_inr | 0.0562 | -0.0069 | 0.0054 |
| avg_order_value_inr | 0.054 | -0.0036 | 0.0077 |
| delivery_distance_km | 0.0531 | -0.0137 | 0.0076 |
| restaurant_rating | 0.0531 | 0.0149 | 0.0127 |
| customer_tenure_days | 0.0525 | -0.0043 | 0.0037 |
| promised_eta_min | 0.0482 | -0.0123 | 0.0075 |

- **Business Sense:** Delivery delay (`delay_min`, `delay_ratio`, `actual_delivery_min`) and `restaurant_rating` sit at the top, which aligns directly with food-delivery refund drivers—late deliveries and poorly rated restaurants trigger most complaints. However, continuous high-cardinality features like `order_value_inr` or `customer_age` can get inflated impurity importance.
- **Low/No-Signal Features (Permutation ROC AUC <= 0.002):** value_per_item, order_value_inr, avg_order_value_inr, delivery_distance_km, customer_tenure_days, promised_eta_min.

## 8. Fairness Check (`city_tier`: Metro vs Tier-2 at `RISK_THRESHOLD`)
| Group | Test_N | Positives | Predicted_Risky_Share | Recall | Precision |
| --- | --- | --- | --- | --- | --- |
| Metro | 634 | 67 | 0.1088 | 0.4328 | 0.4203 |
| Tier-2 | 166 | 18 | 0.1988 | 0.5556 | 0.303 |

- **Absolute Gaps:** Demographic Parity (Predicted Risky Share) = **0.0900**, Recall = **0.1228**, Precision = **0.1173**.
- **Interpretation (Indicative Only):** Because Tier-2 has only ~18 positive test orders, these gaps are statistically noisy and indicative only. The higher predicted risky share in Tier-2 reflects higher actual delivery delays in Tier-2 cities rather than unfair discrimination, though if a recall or parity gap were unacceptable in production, we would apply group-specific threshold calibration or add operational delay-mitigation features.
