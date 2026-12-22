# Swiggy Care Agent Report (Part E)

## 1. Agent Architecture & Explicit Tool-Selection Rule Table (`src/agent.py`)
`run_agent(message, session)` executes the four stages **Perceive -> Reason -> Act -> Observe** in order and returns `answer` plus a `trace` where every step contains `thought`, `action`, `action_input`, and `observation`. All grounded answers pass through `build_prompt` and `mock_llm` (`src/llm.py`), including key facts, the guarded buffer view (`MAX_CONTEXT_TOKENS = 150`), and recalled turns.

| Condition | Tools Called | Behaviour |
| --- | --- | --- |
| Empty or whitespace-only message | None | Polite refusal; no tool call. |
| Order-like token fails `^ORD\d{6}$` (e.g., `ORD00026`) | None | Polite refusal; no tool call. |
| Memory key-facts question (`my name`, `which order`, `remind me`) | None | Reads `Memory.key_facts` via `.get()`, passes `[MEMORY]` chunk to `mock_llm`. |
| Memory recall question (`what did I ask`, `earlier`) | None | Uses `Memory.recall(query, k=2)`, passes top recalled turn as `[MEMORY]` chunk to `mock_llm`. |
| Valid `ORD######` in message OR remembered `last_order_id` on lateness/compensation query | `get_order_details` -> (if found) `check_delay_compensation`, `predict_refund_risk` | If not found, stops after `get_order_details` and refuses politely; if found, computes P01 credit and XGBoost refund risk and answers via `mock_llm`. |
| Introduction/greeting only (no order ID, no care question) | None | Updates `Memory.key_facts` and greets customer via `[MEMORY]` chunk. |
| Policy / care question with no order ID (any ticket class) | `search_policy` | Retrieves top-3 policies via Part D RAG and answers via `mock_llm` (refuses below `MIN_SCORE`). |

## 2. Validation & Polite Refusal Behaviour (All Three Cases)
| Case | Input | Tools Called | Agent Reply |
| --- | --- | --- | --- |
| Empty / whitespace message | `"   "` | None (0 calls) | I received an empty message. Please share your order ID or care question so I can help you. |
| Malformed order ID | `"Where is ORD00026?"` | None (0 calls) | Sorry, 'ORD00026' is not a valid order ID. Order IDs must start with 'ORD' followed by exactly six digits (for example, ORD000266). |
| Unknown well-formed order ID | `"ORD999999 never reached me"` | `get_order_details` (1 call only) | Sorry, I could not find order ORD999999 in our records. Please double-check your order ID and try again. |

## 3. Scripted 12-Turn Session Transcript (`src/memory.py`)
| Turn | User Text | Answer | Tools Called | Buffer View Tokens | Older Turns Dropped? | Recalled Turns |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Hi, I am Aarav from Pune. | Hello Aarav from Pune! Welcome to Swiggy Care. How can I help with your order or policy question today? [MEMORY] | None | 26/150 | No | None |
| 2 | My order ORD000266 was very late. | Order ORD000266 (Bengaluru, UPI) had a delay of 104 minutes (promised 30 min, actual 134 min). Under Policy P01 you receive INR 100 wallet credit automatically within 24 hours. Model refund risk is 0.8406 (high refund risk). [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 70/150 | No | T1 (0.1524): Hi, I am Aarav from Pune. |
| 3 | Will I get any compensation for it? | Order ORD000266 (Bengaluru, UPI) had a delay of 104 minutes (promised 30 min, actual 134 min). Under Policy P01 you receive INR 100 wallet credit automatically within 24 hours. Model refund risk is 0.8406 (high refund risk). [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 115/150 | No | T2 (0.1132): My order ORD000266 was very late.; T1 (0.0451): Hi, I am Aarav from Pune. |
| 4 | Also what is the refund timeline for UPI? | P02 - Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy | 146/150 | Yes | T2 (0.2707): My order ORD000266 was very late.; T3 (0.2178): Will I get any compensation for it? |
| 5 | Can I use two promo codes next time? | P08 - Promo Codes and Discounts: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | search_policy | 143/150 | Yes | T2 (0.2399): My order ORD000266 was very late.; T3 (0.1533): Will I get any compensation for it? |
| 6 | How do I change my registered mobile number? | P09 - Account and Mobile Number Changes: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | search_policy | 147/150 | Yes | T5 (0.2203): Can I use two promo codes next time?; T2 (0.1347): My order ORD000266 was very late. |
| 7 | Do Gold members get free delivery? | P11 - Gold Membership Benefits: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | 133/150 | Yes | T2 (0.1921): My order ORD000266 was very late.; T3 (0.1879): Will I get any compensation for it? |
| 8 | The app freezes on the cart page. | P10 - App Problems: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy | 137/150 | Yes | T2 (0.1882): My order ORD000266 was very late.; T7 (0.1296): Do Gold members get free delivery? |
| 9 | What is the cancellation fee after the restaurant accepts? | P07 - Order Cancellation: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | search_policy | 144/150 | Yes | T4 (0.3241): Also what is the refund timeline for UPI?; T7 (0.3065): Do Gold members get free delivery? |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | P06 - Cash on Delivery Rules: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | search_policy | 148/150 | Yes | T7 (0.4200): Do Gold members get free delivery?; T9 (0.2303): What is the cancellation fee after the restaurant accepts? |
| 11 | Remind me which order I complained about and what is my name? | From session key facts, your name is Aarav (from Pune) and the order you complained about is ORD000266. [MEMORY] | None | 134/150 | Yes | T2 (0.4922): My order ORD000266 was very late.; T3 (0.1880): Will I get any compensation for it? |
| 12 | What did I ask earlier about changing my number? | Earlier in turn 6 (similarity 0.5552), you asked: "How do I change my registered mobile number?" [MEMORY] | None | 104/150 | Yes | T6 (0.5552): How do I change my registered mobile number?; T11 (0.3059): Remind me which order I complained about and what is my name? |

### Memory Component Attribution for Key Turns
- **Turn 3 ("Will I get any compensation for it?"):** Supplied by **`Memory.key_facts`** (`last_order_id = "ORD000266"` read via `.get()`), triggering `get_order_details`, `check_delay_compensation` (104 min delay -> INR 100 under P01), and `predict_refund_risk`.
- **Turn 11 ("Remind me which order I complained about and what is my name?"):** Older turns (including Turns 1 and 2) were already dropped from `history_for_prompt()` (`dropped_older_turns = Yes`, buffer view capped at `<= 150` tokens). Supplied by **`Memory.key_facts`** (`customer_name = "Aarav"`, `last_order_id = "ORD000266"`), placed first in Context tagged `[MEMORY]`.
- **Turn 12 ("What did I ask earlier about changing my number?"):** Supplied by **`Memory.vector_memory`** via `recall(query, k=2)`, which retrieved **Turn 6** (`"How do I change my registered mobile number?"`) with cosine similarity **`0.5552`**, placed first in Context tagged `[MEMORY]`.

## 4. Eight-Scenario Single-Message Evaluation (Fresh Session Each)
| # | Message | Tools Called | Observed Result / Compensation | Expected | Match? |
| --- | --- | --- | --- | --- | --- |
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | delay 104 min, INR 100 (P01) | delay 104, INR 100, policy P01 | Yes |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk | delay 58 min, INR 50 (P01) | delay 58, INR 50, policy P01 | Yes |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | delay 30 min, INR 50 (P01) | delay 30, INR 50, policy P01 | Yes |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | delay 29 min, INR 0 (P01) | delay 29, INR 0 | Yes |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | delay 8 min, INR 0 (P01) | delay 8, INR 0 | Yes |
| 6 | ORD999999 never reached me | get_order_details | N/A (not found) | order not found: only get_order_details called, polite refusal | Yes |
| 7 | Where is ORD00026? | None | N/A (rejected) | malformed ID rejected, no tool called | Yes |
| 8 | How long does a card refund take? | search_policy | N/A (policy P02) | no order ID, search_policy used, policy P02 cited | Yes |

## 5. Single Agent or Several?
We built a **single agent** here because the entire workflow operates over four fast, deterministic local Python tools (`get_order_details`, `check_delay_compensation`, `predict_refund_risk`, `search_policy`), a small 12-policy handbook, and one shared conversation memory; a single Perceive-Reason-Act-Observe loop keeps latency low, tracing simple, and validation rules easy to audit without cross-agent coordination overhead.
We would split this into **multiple agents** when production traffic grows to require independent scaling, stricter access control (for example separating read-only policy lookup from wallet-credit issuance), or distinct LLM/tool stacks with complex multi-step approvals.
In a multi-agent design, four specialist agents would divide the work:
1. **Triage & Guardrail Agent:** Validates inputs, classifies ticket intent, and hands a structured `{"ticket_category", "order_id", "customer_id", "intent"}` packet to the right specialist.
2. **Order & Risk Agent:** Queries live order databases, calculates P01 delay compensation, runs the XGBoost refund-risk model, and hands `{"order_details", "compensation_inr", "refund_probability", "is_high_risk"}` downstream.
3. **Policy RAG Agent:** Retrieves grounded policy sections from an updated handbook store and hands `{"cited_policies", "policy_snippets", "top_score"}` to the responder.
4. **Response & Escalation Agent:** Combines the structured facts, policy citations, and session memory into a customer-safe reply, and hands high-risk or P12-escalated cases (with full audit trace) to a human care queue.
