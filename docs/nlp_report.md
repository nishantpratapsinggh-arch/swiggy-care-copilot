# NLP Ticket Classification Report (Part C)

## 1. Dataset & Text Cleaning
- **Total Tickets:** 900 across 6 balanced categories (150 each).
- **Split:** 80/20 stratified (`train=720`, `test=180`, `random_state=42`).
- **Cleaning Steps:** Lowercased text, stripped URLs (`https://...`), removed order IDs (`#ORD...`), removed `@mentions` and `#hashtags`, stripped punctuation, and collapsed whitespace.

## 2. Model Comparison (TF-IDF Unigrams + Bigrams)
| Model | CV_Macro_F1_Mean | CV_Macro_F1_Std | Test_Accuracy | Test_Macro_F1 |
| --- | --- | --- | --- | --- |
| TF-IDF + LinearSVC | 0.9752 | 0.0142 | 0.9833 | 0.9832 |
| TF-IDF + Logistic Regression | 0.9471 | 0.0114 | 0.9556 | 0.9555 |
| TF-IDF + MultinomialNB | 0.9318 | 0.0068 | 0.9444 | 0.9447 |

**Selected Champion:** **TF-IDF + LinearSVC** (highest 5-fold CV Macro F1 = **0.9752**, Test Macro F1 = **0.9832**).

## 3. Per-Class Test Metrics
| Category | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9655 | 0.9333 | 0.9492 | 30 |
| food_quality | 1.0 | 1.0 | 1.0 | 30 |
| late_delivery | 0.9667 | 0.9667 | 0.9667 | 30 |
| payment_failure | 0.9677 | 1.0 | 0.9836 | 30 |
| refund_status | 1.0 | 1.0 | 1.0 | 30 |
| wrong_or_missing_item | 1.0 | 1.0 | 1.0 | 30 |

## 4. Confusion Matrix (Test Set)
| Actual \ Pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 0 | 30 | 0 | 0 | 0 | 0 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 0 | 0 | 0 | 0 | 30 | 0 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

## 5. Error Analysis (Sample Misclassifications)
Misclassifications mainly occur on tickets containing injected cross-category distractor clauses (e.g., `, also ...`), where secondary issue keywords compete with the primary intent.

- **True:** `late_delivery` | **Pred:** `app_or_account` | **Text:** "the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank"
- **True:** `app_or_account` | **Pred:** `late_delivery` | **Text:** "kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck"
- **True:** `app_or_account` | **Pred:** `payment_failure` | **Text:** "unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761"
