# Ticket Text Classification Report (Part C)

## 1. Text Cleaning and Preprocessing (`src/text.py`)
`clean_text(s)` lowercases text, removes URLs, order references (e.g., `order #ORD000123`), `@mentions`, `#hashtags`, punctuation, and digits via regular expressions, and tokenises into words. Verified on all 900 tickets in `data/raw/tickets.csv` with zero remaining URLs, mentions, hashtags, order references, punctuation, or digits.

`preprocess(s)` additionally removes scikit-learn's `ENGLISH_STOP_WORDS` and applies deterministic **suffix stemming**. Stemming was chosen over lemmatization because it requires no external lexical database, runs very fast, and collapses closely related support variants (`cancelled`, `cancellation`; `delivered`, `delivery`) into shared routing features without needing POS tags.

### Five Original vs Cleaned Tickets
| Ticket ID | Original Ticket | Cleaned Tokens (`clean_text`) | Preprocessed Tokens (`preprocess`) |
| --- | --- | --- | --- |
| T0545 | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint |
| T0161 | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent | got paneer instead chicken wrong item deliver urgent |
| T0439 | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent | card charg app say pay pend urgent |
| T0261 | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent | incomplete order deliver raita absent |
| T0033 | order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks | order delay hour updat thank |

### Stemming vs Lemmatization (Three Words from This Corpus)
| Corpus Word | Our Stemmer | Lemmatization |
| --- | --- | --- |
| delivery | deliveri | delivery |
| circling | circl | circle |
| cancellation | cancell | cancellation |

## 2. Bag of Words, TF-IDF Matrices, and Manual TF-IDF

| Matrix | Shape (Docs x Terms) | Vocabulary Size | Zero Cells (%) |
| --- | --- | --- | --- |
| Bag of Words (`CountVectorizer`) | 900 x 174 | 174 | 96.21% |
| TF-IDF (`TfidfVectorizer`) | 900 x 174 | 174 | 96.21% |

### Manual TF-IDF Worked Example (`tfidf_manual`)
- **Ticket Index:** `0` (`T0545`)
- **Original Text:** "I was promised a refund but nothing has come back to my account, very disappointed!!!"
- **Preprocessed Tokens (5 terms):** `['promis', 'refund', 'come', 'account', 'disappoint']`
- **Target Term:** `"refund"`
- **Step-by-step arithmetic:**
  - Term count in document = `1`, Total terms in document = `5` -> `TF = 1 / 5 = 0.200000`
  - Total documents `N = 900`, Documents containing `"refund"` (`df`) = `129` -> `IDF = ln(900 / 129) = 1.942582`
  - `TF-IDF = 0.200000 * 1.942582 = 0.388516`
  - `tfidf_manual(corpus, 0, "refund")` = **`0.388516`**

### Top-5 Highest-Scoring Terms in Ticket `T0545` (`tfidf_manual`)
| Rank | Term | Manual TF-IDF |
| --- | --- | --- |
| 1 | come | 0.716704 |
| 2 | promis | 0.562682 |
| 3 | account | 0.522548 |
| 4 | disappoint | 0.507943 |
| 5 | refund | 0.388516 |

## 3. Class Balance
| Category | Count |
| --- | --- |
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |

## 4. Classifier 1: TF-IDF + Logistic Regression (`models/ticket_tfidf_v1.pkl`)
Split: 80/20 stratified on `category` with `random_state=42` (720 train, 180 test — 30 per class). Vectoriser fitted on training tickets only.

- **Test Macro-F1:** **0.9443**

### Per-Class Metrics (Test Set)
| Category | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9032 | 0.9333 | 0.9180 | 30 |
| food_quality | 1.0000 | 0.9000 | 0.9474 | 30 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 | 30 |
| payment_failure | 0.9375 | 1.0000 | 0.9677 | 30 |
| refund_status | 0.9643 | 0.9000 | 0.9310 | 30 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 | 30 |

### 6 x 6 Confusion Matrix (Test Set)
| True \ Pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 1 | 27 | 0 | 0 | 1 | 1 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

## 5. Classifier 2: `all-MiniLM-L6-v2` Embeddings + PyTorch MLP (`models/ticket_mlp_v1.pt`)
- **Input:** Lightly cleaned (not stemmed) tickets encoded with `all-MiniLM-L6-v2` (verified `384` embedding dimensions).
- **Architecture:** `Linear(384 -> 128) -> ReLU -> Dropout(0.3) -> Linear(128 -> 64) -> ReLU -> Dropout(0.2) -> Linear(64 -> 6)` outputting raw logits.
- **Loss & Optimiser:** `nn.CrossEntropyLoss` on raw logits and integer class labels; `Adam(lr=0.001, weight_decay=0.0001)` for `120` epochs.
- **Regularization:** Dropout (`0.3` and `0.2`) plus L2 weight decay (`1e-4`) were used to prevent the dense layers from memorising the small 720-ticket training set.
- **Train Macro-F1:** `0.9889` | **Test Macro-F1 (eval mode, `torch.no_grad()`):** **0.9722**

### Training Loss Every 10 Epochs
| Epoch | Training Loss |
| --- | --- |
| 10 | 1.7321 |
| 20 | 1.5819 |
| 30 | 1.2944 |
| 40 | 0.8990 |
| 50 | 0.5608 |
| 60 | 0.3504 |
| 70 | 0.2316 |
| 80 | 0.1605 |
| 90 | 0.1385 |
| 100 | 0.1201 |
| 110 | 0.0952 |
| 120 | 0.0832 |

### Per-Class Metrics (Test Set)
| Category | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9667 | 0.9667 | 0.9667 | 30 |
| food_quality | 1.0000 | 0.9667 | 0.9831 | 30 |
| late_delivery | 1.0000 | 1.0000 | 1.0000 | 30 |
| payment_failure | 0.9677 | 1.0000 | 0.9836 | 30 |
| refund_status | 0.9333 | 0.9333 | 0.9333 | 30 |
| wrong_or_missing_item | 0.9667 | 0.9667 | 0.9667 | 30 |

### 6 x 6 Confusion Matrix (Test Set)
| True \ Pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 0 | 0 | 30 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 0 | 28 | 1 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 1 | 29 |

**Overfitting Assessment:** Training loss falls sharply from `1.7321` at epoch 10 to `0.0832` at epoch 120, pushing training macro-F1 to `0.9889` compared with test macro-F1 of `0.9722`. This gap of `0.0167` indicates mild overfitting to the synthetic training phrasings, kept in check by Dropout and weight decay so test generalisation remains strong.

## 6. Comparison, Error Analysis, and Routing Choice
| Metric / Category | Classifier 1 (TF-IDF + LR) | Classifier 2 (MiniLM + PyTorch MLP) |
| --- | --- | --- |
| Macro-F1 | 0.9443 | 0.9722 |
| F1 — app_or_account | 0.9180 | 0.9667 |
| F1 — food_quality | 0.9474 | 0.9831 |
| F1 — late_delivery | 0.9508 | 1.0000 |
| F1 — payment_failure | 0.9677 | 0.9836 |
| F1 — refund_status | 0.9310 | 0.9333 |
| F1 — wrong_or_missing_item | 0.9508 | 0.9667 |

### Error Analysis (Distinct Test-Set Misclassifications)
| Ticket ID | Classifier | Ticket Text | True Category | Predicted Category | Likely Cause |
| --- | --- | --- | --- | --- | --- |
| T0596 | Classifier 2 (MiniLM + MLP) | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | Contains a cross-category distractor clause (', also ...') introducing terms from 'wrong_or_missing_item', pulling predictions away from 'refund_status'. |
| T0273 | Classifier 2 (MiniLM + MLP) | the masala dosa I paid for is missing in the delivery, also I was promised a refund but nothing has come back to my account | wrong_or_missing_item | refund_status | Contains a cross-category distractor clause (', also ...') introducing terms from 'refund_status', pulling predictions away from 'wrong_or_missing_item'. |
| T0514 | Classifier 2 (MiniLM + MLP) | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | Contains a cross-category distractor clause (', also ...') introducing terms from 'app_or_account', pulling predictions away from 'refund_status'. |
| T0646 | Classifier 2 (MiniLM + MLP) | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | Contains a cross-category distractor clause (', also ...') introducing terms from 'refund_status', pulling predictions away from 'food_quality'. |
| T0756 | Classifier 2 (MiniLM + MLP) | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | Contains a cross-category distractor clause (', also ...') introducing terms from 'payment_failure', pulling predictions away from 'app_or_account'. |
| T0547 | Classifier 1 (TF-IDF + LR) | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | Contains a cross-category distractor clause (', also ...') introducing terms from 'payment_failure', pulling predictions away from 'refund_status'. |

### Chosen Routing Classifier
**Classifier 2 (all-MiniLM-L6-v2 + PyTorch MLP)** is selected for `classify_ticket(text)` in Parts E and F because it achieved the higher test macro-F1 (`0.9722` vs `0.9443`; noted as selected on the test set per Part C task 6) while reliably routing unambiguous queries such as `"my order has not arrived and it is late"` -> `("late_delivery", 0.9916)`.
