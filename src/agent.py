"""Part E: Swiggy Care Agent (Perceive -> Reason -> Act -> Observe) and report generator."""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

import pandas as pd

from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import MAX_CONTEXT_TOKENS, Memory
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

REPORT_PATH = os.path.join("docs", "agent_report.md")
VALID_ORDER_RE = re.compile(r"^ORD\d{6}$")
ANY_ORDER_TOKEN_RE = re.compile(r"#?\bORD\d+\b", flags=re.IGNORECASE)

DELAY_COMP_KEYWORDS = (
    "late", "delay", "delayed", "compensation", "credit", "wait", "waiting", "for it",
)
KEY_FACT_KEYWORDS = (
    "remind me", "what is my name", "my name", "which order", "complained about", "where am i from",
)
RECALL_KEYWORDS = (
    "what did i ask", "earlier", "previously", "asked before", "before about",
)

SCRIPTED_TURNS = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

SCENARIOS = [
    (1, "ORD000266 was delivered so late, what do I get?", "delay 104, INR 100, policy P01", 104, 100, "P01"),
    (2, "Order ORD000047 arrived late", "delay 58, INR 50, policy P01", 58, 50, "P01"),
    (3, "ORD000009 reached after a long wait", "delay 30, INR 50, policy P01", 30, 50, "P01"),
    (4, "ORD000001 was a bit late", "delay 29, INR 0", 29, 0, "P01"),
    (5, "ORD000002 was fine, just checking the status", "delay 8, INR 0", 8, 0, "P01"),
    (6, "ORD999999 never reached me", "order not found: only get_order_details called, polite refusal", None, None, None),
    (7, "Where is ORD00026?", "malformed ID rejected, no tool called", None, None, None),
    (8, "How long does a card refund take?", "no order ID, search_policy used, policy P02 cited", None, None, "P02"),
]


def _extract_order_token(text: str) -> Optional[str]:
    m = ANY_ORDER_TOKEN_RE.search(text)
    if not m:
        return None
    return m.group(0).lstrip("#").upper()


def _is_intro_only(text: str, category: str) -> bool:
    low = text.lower().strip()
    if "?" in low:
        return False
    intro_hit = bool(re.search(r"\b(hi|hello|hey)\b", low)) and bool(
        re.search(r"\b(i am|my name is)\b", low)
    )
    issue_words = ("late", "delay", "refund", "missing", "wrong", "freeze", "crash", "cancel", "promo", "cash", "ord")
    return intro_hit and not any(w in low for w in issue_words)


def run_agent(message: str, session: Optional[Memory] = None) -> Dict[str, Any]:
    """Run the 4-stage Perceive -> Reason -> Act -> Observe care agent loop."""
    if session is None:
        session = Memory()

    trace: List[Dict[str, Any]] = []
    tools_called: List[str] = []

    # ------------------------------------------------------------------ VALIDATE EMPTY
    if not isinstance(message, str) or not message.strip():
        thought = "Message is empty or whitespace-only; refusing politely without calling any tool."
        answer_text = "I received an empty message. Please share your order ID or care question so I can help you."
        trace.append(
            {
                "thought": thought,
                "action": "refuse_invalid_input",
                "action_input": {"message": str(message)},
                "observation": {"refused": True, "reason": "empty_message"},
            }
        )
        return {
            "answer": answer_text,
            "trace": trace,
            "tools_called": tools_called,
            "memory_stats": session.buffer_stats(),
            "recalled_turns": [],
        }

    # ------------------------------------------------------------------ 1. PERCEIVE
    raw_text = message.strip()
    found_token = _extract_order_token(raw_text)
    ticket_category, ticket_conf = classify_ticket(raw_text)
    recalled_turns = session.recall(raw_text, k=2)

    perceived = {
        "raw_text": raw_text,
        "order_id_token": found_token,
        "ticket_category": ticket_category,
        "ticket_confidence": ticket_conf,
    }

    # ------------------------------------------------------------------ 2. REASON (VALIDATE ID)
    if found_token is not None and not VALID_ORDER_RE.match(found_token):
        thought = (
            f"Perceived malformed order ID '{found_token}' (must match ORD + 6 digits); "
            "refusing politely with zero tool calls."
        )
        answer_text = (
            f"Sorry, '{found_token}' is not a valid order ID. "
            "Order IDs must start with 'ORD' followed by exactly six digits (for example, ORD000266)."
        )
        trace.append(
            {
                "thought": thought,
                "action": "refuse_malformed_order_id",
                "action_input": {"order_id": found_token},
                "observation": {"refused": True, "reason": "malformed_order_id"},
            }
        )
        return {
            "answer": answer_text,
            "trace": trace,
            "tools_called": tools_called,
            "memory_stats": session.buffer_stats(),
            "recalled_turns": recalled_turns,
        }

    # Update memory with this valid user message (after recalling prior turns)
    current_turn_no = session.add_user_turn(raw_text)
    low = raw_text.lower()

    remembered_oid = session.get_fact("last_order_id", None)
    active_oid = found_token
    used_remembered_oid = False
    if active_oid is None and remembered_oid and any(kw in low for kw in DELAY_COMP_KEYWORDS):
        active_oid = remembered_oid
        used_remembered_oid = True

    is_key_fact_q = any(kw in low for kw in KEY_FACT_KEYWORDS)
    is_recall_q = any(kw in low for kw in RECALL_KEYWORDS) and len(recalled_turns) > 0

    context_chunks: List[Dict[str, str]] = []
    final_answer: Optional[str] = None

    # ------------------------------------------------------------------ 3. ACT + 4. OBSERVE
    if is_key_fact_q:
        thought = "User is asking about session key facts (name/order); answering from Memory key_facts without tools."
        name = session.get_fact("customer_name", "not provided yet")
        city = session.get_fact("city", "not provided yet")
        oid = session.get_fact("last_order_id", "none mentioned yet")
        mem_text = (
            f"From session key facts, your name is {name} (from {city}) "
            f"and the order you complained about is {oid}."
        )
        trace.append(
            {
                "thought": thought,
                "action": "memory_key_facts",
                "action_input": {"keys": ["customer_name", "city", "last_order_id"]},
                "observation": {"customer_name": name, "city": city, "last_order_id": oid},
            }
        )
        context_chunks.append({"source_tag": "MEMORY", "text": mem_text})

    elif is_recall_q:
        top_rec = recalled_turns[0]
        thought = (
            f"User is asking about an earlier question; recalling turn {top_rec['turn']} "
            f"(similarity {top_rec['score']:.4f}) from vector memory without calling external tools."
        )
        mem_text = (
            f"Earlier in turn {top_rec['turn']} (similarity {top_rec['score']:.4f}), "
            f"you asked: \"{top_rec['text']}\""
        )
        trace.append(
            {
                "thought": thought,
                "action": "memory_vector_recall",
                "action_input": {"query": raw_text, "k": 2},
                "observation": recalled_turns,
            }
        )
        context_chunks.append({"source_tag": "MEMORY", "text": mem_text})

    elif active_oid is not None:
        source_note = "remembered from session key facts" if used_remembered_oid else "found in message"
        thought_1 = (
            f"Valid order ID {active_oid} ({source_note}; classified as {ticket_category}). "
            "Calling get_order_details first to verify the order exists."
        )
        details = get_order_details(active_oid)
        tools_called.append("get_order_details")
        trace.append(
            {
                "thought": thought_1,
                "action": "get_order_details",
                "action_input": {"order_id": active_oid},
                "observation": details,
            }
        )

        if "error" in details:
            # Strict rule: unknown well-formed ID calls ONLY get_order_details, then polite refusal
            final_answer = (
                f"Sorry, I could not find order {active_oid} in our records. "
                "Please double-check your order ID and try again."
            )
        else:
            thought_2 = (
                f"Order {active_oid} verified (delay {details['delay_min']} min). "
                "Calling check_delay_compensation to apply Policy P01."
            )
            comp = check_delay_compensation(active_oid)
            tools_called.append("check_delay_compensation")
            trace.append(
                {
                    "thought": thought_2,
                    "action": "check_delay_compensation",
                    "action_input": {"order_id": active_oid},
                    "observation": comp,
                }
            )

            thought_3 = f"Checking refund-risk score for {active_oid} with predict_refund_risk."
            risk = predict_refund_risk(active_oid)
            tools_called.append("predict_refund_risk")
            trace.append(
                {
                    "thought": thought_3,
                    "action": "predict_refund_risk",
                    "action_input": {"order_id": active_oid},
                    "observation": risk,
                }
            )

            delay = comp["delay_min"]
            amt = comp["compensation_inr"]
            risk_label = "high refund risk" if risk["is_high_risk"] else "low refund risk"
            if amt > 0:
                order_summary = (
                    f"Order {active_oid} ({details['city']}, {details['payment_mode']}) had a delay of {delay} minutes "
                    f"(promised {details['promised_eta_min']} min, actual {details['actual_delivery_min']} min). "
                    f"Under Policy P01 you receive INR {amt} wallet credit automatically within 24 hours. "
                    f"Model refund risk is {risk['refund_probability']:.4f} ({risk_label})."
                )
            else:
                order_summary = (
                    f"Order {active_oid} ({details['city']}, {details['payment_mode']}) had a delay of {delay} minutes "
                    f"(promised {details['promised_eta_min']} min, actual {details['actual_delivery_min']} min). "
                    f"Under Policy P01 (30+ minutes required), compensation is INR 0. "
                    f"Model refund risk is {risk['refund_probability']:.4f} ({risk_label})."
                )
            context_chunks.append({"source_tag": "P01", "text": order_summary})

    elif _is_intro_only(raw_text, ticket_category):
        name = session.get_fact("customer_name", "there")
        city = session.get_fact("city", "")
        loc = f" from {city}" if city else ""
        thought = "Customer introduced themselves with no order ID or policy question; saving key facts and greeting."
        mem_text = f"Hello {name}{loc}! Welcome to Swiggy Care. How can I help with your order or policy question today?"
        trace.append(
            {
                "thought": thought,
                "action": "memory_greeting",
                "action_input": {"customer_name": name, "city": city},
                "observation": {"saved_key_facts": dict(session.key_facts)},
            }
        )
        context_chunks.append({"source_tag": "MEMORY", "text": mem_text})

    else:
        thought = (
            f"No order ID present (classified as {ticket_category}, conf={ticket_conf:.2f}); "
            "calling search_policy to retrieve relevant care policies."
        )
        pol_res = search_policy(raw_text)
        tools_called.append("search_policy")
        trace.append(
            {
                "thought": thought,
                "action": "search_policy",
                "action_input": {"query": raw_text},
                "observation": {
                    "top_policy_id": pol_res["top_policy_id"],
                    "top_score": pol_res["top_score"],
                    "num_results": len(pol_res["results"]),
                },
            }
        )
        hits = pol_res["results"]
        if hits and float(hits[0]["score"]) >= MIN_SCORE:
            context_chunks = hits
        else:
            context_chunks = []

    # Generate final answer via build_prompt + mock_llm (unless already refused on unknown order)
    if final_answer is None:
        history_str = session.format_prompt_memory(recalled_turns)
        prompt = build_prompt(raw_text, context_chunks, history=history_str)
        final_answer = mock_llm(prompt)

    session.add_ai_turn(final_answer)
    mem_stats = session.buffer_stats()

    return {
        "answer": final_answer,
        "trace": trace,
        "tools_called": tools_called,
        "perceived": perceived,
        "turn_number": current_turn_no,
        "memory_stats": mem_stats,
        "recalled_turns": recalled_turns,
    }


def _df_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = [str(v).replace("|", "\\|").replace("\n", " ") for v in row.tolist()]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def generate_agent_report() -> None:
    """Run validation tests, 12-turn scripted session, and 8 scenarios; write docs/agent_report.md."""
    # 1. Validation cases (3 refusals)
    val_empty = run_agent("   ", Memory())
    val_malformed = run_agent("Where is ORD00026?", Memory())
    val_unknown = run_agent("ORD999999 never reached me", Memory())

    assert val_empty["tools_called"] == [], f"Empty msg called tools: {val_empty['tools_called']}"
    assert val_malformed["tools_called"] == [], f"Malformed ID called tools: {val_malformed['tools_called']}"
    assert val_unknown["tools_called"] == ["get_order_details"], f"Unknown ID tools: {val_unknown['tools_called']}"

    # 2. Scripted 12-turn session
    sess = Memory()
    transcript_rows = []
    turn_outputs: Dict[int, Dict[str, Any]] = {}

    for turn_no, msg in enumerate(SCRIPTED_TURNS, start=1):
        out = run_agent(msg, sess)
        turn_outputs[turn_no] = out
        stats = out["memory_stats"]
        assert stats["view_tokens"] <= MAX_CONTEXT_TOKENS, f"Buffer exceeded {MAX_CONTEXT_TOKENS}: {stats}"
        for step in out["trace"]:
            assert set(step.keys()) == {"thought", "action", "action_input", "observation"}

        recalled_str = (
            "; ".join(f"T{r['turn']} ({r['score']:.4f}): {r['text']}" for r in out["recalled_turns"])
            if out["recalled_turns"]
            else "None"
        )
        transcript_rows.append(
            {
                "Turn": turn_no,
                "User Text": msg,
                "Answer": out["answer"],
                "Tools Called": ", ".join(out["tools_called"]) if out["tools_called"] else "None",
                "Buffer View Tokens": f"{stats['view_tokens']}/{MAX_CONTEXT_TOKENS}",
                "Older Turns Dropped?": "Yes" if stats["dropped_older_turns"] else "No",
                "Recalled Turns": recalled_str,
            }
        )

    # Verify scripted session acceptance criteria
    assert "104" in turn_outputs[3]["answer"] and "100" in turn_outputs[3]["answer"] and "ORD000266" in turn_outputs[3]["answer"]
    assert turn_outputs[11]["memory_stats"]["dropped_older_turns"] is True
    assert "ORD000266" in turn_outputs[11]["answer"] and "Aarav" in turn_outputs[11]["answer"]
    assert "turn 6" in turn_outputs[12]["answer"].lower() and "mobile number" in turn_outputs[12]["answer"].lower()

    # 3. Eight single-message scenarios (fresh session each)
    scenario_rows = []
    for num, msg, expected_desc, exp_delay, exp_comp, exp_pol in SCENARIOS:
        res = run_agent(msg, Memory())
        tools = res["tools_called"]
        comp_obs = next((t["observation"] for t in res["trace"] if t["action"] == "check_delay_compensation"), None)
        actual_delay = comp_obs["delay_min"] if isinstance(comp_obs, dict) and "delay_min" in comp_obs else None
        actual_comp = comp_obs["compensation_inr"] if isinstance(comp_obs, dict) and "compensation_inr" in comp_obs else None

        if num <= 5:
            matched = (actual_delay == exp_delay) and (actual_comp == exp_comp) and (f"[{exp_pol}]" in res["answer"])
            comp_display = f"delay {actual_delay} min, INR {actual_comp} (P01)"
        elif num == 6:
            matched = (tools == ["get_order_details"]) and ("could not find" in res["answer"].lower())
            comp_display = "N/A (not found)"
        elif num == 7:
            matched = (tools == []) and ("not a valid order id" in res["answer"].lower())
            comp_display = "N/A (rejected)"
        else:
            matched = (tools == ["search_policy"]) and (f"[{exp_pol}]" in res["answer"])
            comp_display = "N/A (policy P02)"

        assert matched, f"Scenario {num} failed! tools={tools}, answer={res['answer']}"
        scenario_rows.append(
            {
                "#": num,
                "Message": msg,
                "Tools Called": ", ".join(tools) if tools else "None",
                "Observed Result / Compensation": comp_display,
                "Expected": expected_desc,
                "Match?": "Yes" if matched else "No",
            }
        )

    rule_table_df = pd.DataFrame(
        [
            {"Condition": "Empty or whitespace-only message", "Tools Called": "None", "Behaviour": "Polite refusal; no tool call."},
            {"Condition": "Order-like token fails `^ORD\\d{6}$` (e.g., `ORD00026`)", "Tools Called": "None", "Behaviour": "Polite refusal; no tool call."},
            {"Condition": "Memory key-facts question (`my name`, `which order`, `remind me`)", "Tools Called": "None", "Behaviour": "Reads `Memory.key_facts` via `.get()`, passes `[MEMORY]` chunk to `mock_llm`."},
            {"Condition": "Memory recall question (`what did I ask`, `earlier`)", "Tools Called": "None", "Behaviour": "Uses `Memory.recall(query, k=2)`, passes top recalled turn as `[MEMORY]` chunk to `mock_llm`."},
            {"Condition": "Valid `ORD######` in message OR remembered `last_order_id` on lateness/compensation query", "Tools Called": "`get_order_details` -> (if found) `check_delay_compensation`, `predict_refund_risk`", "Behaviour": "If not found, stops after `get_order_details` and refuses politely; if found, computes P01 credit and XGBoost refund risk and answers via `mock_llm`."},
            {"Condition": "Introduction/greeting only (no order ID, no care question)", "Tools Called": "None", "Behaviour": "Updates `Memory.key_facts` and greets customer via `[MEMORY]` chunk."},
            {"Condition": "Policy / care question with no order ID (any ticket class)", "Tools Called": "`search_policy`", "Behaviour": "Retrieves top-3 policies via Part D RAG and answers via `mock_llm` (refuses below `MIN_SCORE`)."},
        ]
    )

    val_df = pd.DataFrame(
        [
            {"Case": "Empty / whitespace message", "Input": "`\"   \"`", "Tools Called": "None (0 calls)", "Agent Reply": val_empty["answer"]},
            {"Case": "Malformed order ID", "Input": "`\"Where is ORD00026?\"`", "Tools Called": "None (0 calls)", "Agent Reply": val_malformed["answer"]},
            {"Case": "Unknown well-formed order ID", "Input": "`\"ORD999999 never reached me\"`", "Tools Called": "`get_order_details` (1 call only)", "Agent Reply": val_unknown["answer"]},
        ]
    )

    t12_top = turn_outputs[12]["recalled_turns"][0]

    report = f"""# Swiggy Care Agent Report (Part E)

## 1. Agent Architecture & Explicit Tool-Selection Rule Table (`src/agent.py`)
`run_agent(message, session)` executes the four stages **Perceive -> Reason -> Act -> Observe** in order and returns `answer` plus a `trace` where every step contains `thought`, `action`, `action_input`, and `observation`. All grounded answers pass through `build_prompt` and `mock_llm` (`src/llm.py`), including key facts, the guarded buffer view (`MAX_CONTEXT_TOKENS = {MAX_CONTEXT_TOKENS}`), and recalled turns.

{_df_to_markdown(rule_table_df)}

## 2. Validation & Polite Refusal Behaviour (All Three Cases)
{_df_to_markdown(val_df)}

## 3. Scripted 12-Turn Session Transcript (`src/memory.py`)
{_df_to_markdown(pd.DataFrame(transcript_rows))}

### Memory Component Attribution for Key Turns
- **Turn 3 ("Will I get any compensation for it?"):** Supplied by **`Memory.key_facts`** (`last_order_id = "ORD000266"` read via `.get()`), triggering `get_order_details`, `check_delay_compensation` (104 min delay -> INR 100 under P01), and `predict_refund_risk`.
- **Turn 11 ("Remind me which order I complained about and what is my name?"):** Older turns (including Turns 1 and 2) were already dropped from `history_for_prompt()` (`dropped_older_turns = Yes`, buffer view capped at `<= 150` tokens). Supplied by **`Memory.key_facts`** (`customer_name = "Aarav"`, `last_order_id = "ORD000266"`), placed first in Context tagged `[MEMORY]`.
- **Turn 12 ("What did I ask earlier about changing my number?"):** Supplied by **`Memory.vector_memory`** via `recall(query, k=2)`, which retrieved **Turn {t12_top['turn']}** (`"{t12_top['text']}"`) with cosine similarity **`{t12_top['score']:.4f}`**, placed first in Context tagged `[MEMORY]`.

## 4. Eight-Scenario Single-Message Evaluation (Fresh Session Each)
{_df_to_markdown(pd.DataFrame(scenario_rows))}

## 5. Single Agent or Several?
We built a **single agent** here because the entire workflow operates over four fast, deterministic local Python tools (`get_order_details`, `check_delay_compensation`, `predict_refund_risk`, `search_policy`), a small 12-policy handbook, and one shared conversation memory; a single Perceive-Reason-Act-Observe loop keeps latency low, tracing simple, and validation rules easy to audit without cross-agent coordination overhead.
We would split this into **multiple agents** when production traffic grows to require independent scaling, stricter access control (for example separating read-only policy lookup from wallet-credit issuance), or distinct LLM/tool stacks with complex multi-step approvals.
In a multi-agent design, four specialist agents would divide the work:
1. **Triage & Guardrail Agent:** Validates inputs, classifies ticket intent, and hands a structured `{{"ticket_category", "order_id", "customer_id", "intent"}}` packet to the right specialist.
2. **Order & Risk Agent:** Queries live order databases, calculates P01 delay compensation, runs the XGBoost refund-risk model, and hands `{{"order_details", "compensation_inr", "refund_probability", "is_high_risk"}}` downstream.
3. **Policy RAG Agent:** Retrieves grounded policy sections from an updated handbook store and hands `{{"cited_policies", "policy_snippets", "top_score"}}` to the responder.
4. **Response & Escalation Agent:** Combines the structured facts, policy citations, and session memory into a customer-safe reply, and hands high-risk or P12-escalated cases (with full audit trace) to a human care queue.
"""

    os.makedirs("docs", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"All Part E checks passed! Report written to {REPORT_PATH}")
    print(f"Turn 3 answer:  {turn_outputs[3]['answer']}")
    print(f"Turn 11 answer: {turn_outputs[11]['answer']} (dropped_older={turn_outputs[11]['memory_stats']['dropped_older_turns']})")
    print(f"Turn 12 answer: {turn_outputs[12]['answer']} (top recall=T{t12_top['turn']}, sim={t12_top['score']:.4f})")
    print("All 8 scenarios matched expected outcomes!")


if __name__ == "__main__":
    generate_agent_report()
