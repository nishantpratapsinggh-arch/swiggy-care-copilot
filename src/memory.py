"""Part E: Conversation buffer, key facts store, vector memory, and context-window guard."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np

from src.rag import cosine_sim
from src.text import get_embedder

MAX_CONTEXT_TOKENS = 150

_NON_NAMES = {
    "a", "an", "the", "not", "very", "still", "waiting", "trying",
    "having", "unable", "facing", "asking", "checking", "sorry", "calling",
}
_NON_CITIES = {
    "my", "the", "a", "an", "this", "that", "your", "our", "yesterday", "last",
}


class Memory:
    """Three-part agent memory: buffer, key facts (.get() safe reads), and vector recall."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS) -> None:
        self.max_context_tokens = max_context_tokens
        self.buffer: List[Dict[str, str]] = []
        self.key_facts: Dict[str, Any] = {}
        self.vector_memory: List[Dict[str, Any]] = []
        self.user_turn_count: int = 0

    @staticmethod
    def approx_tokens(text: str) -> int:
        """Approximate token count as whitespace-separated words."""
        return len(str(text).split())

    def get_fact(self, key: str, default: Any = None) -> Any:
        """Read a key fact safely using dict.get() so missing facts never raise."""
        return self.key_facts.get(key, default)

    def update_key_facts(self, user_text: str) -> None:
        """Extract customer name ('I am ' / 'My name is '), city ('from '), and valid order ID."""
        name_match = re.search(r"\b(?:i am|my name is)\s+([A-Za-z][A-Za-z'\-]*)", user_text, flags=re.IGNORECASE)
        if name_match:
            candidate = name_match.group(1).strip()
            if candidate.lower() not in _NON_NAMES:
                self.key_facts["customer_name"] = candidate

        city_match = re.search(r"\bfrom\s+([A-Za-z][A-Za-z\-]*)", user_text, flags=re.IGNORECASE)
        if city_match:
            candidate_city = city_match.group(1).strip()
            if candidate_city.lower() not in _NON_CITIES:
                self.key_facts["city"] = candidate_city

        oid_match = re.search(r"\b(ORD\d{6})\b", user_text)
        if oid_match:
            self.key_facts["last_order_id"] = oid_match.group(1)

    def add_user_turn(self, text: str) -> int:
        """Store a user turn in buffer, update key facts, and embed into vector memory."""
        self.user_turn_count += 1
        self.buffer.append({"role": "user", "text": text})
        self.update_key_facts(text)

        embedder = get_embedder()
        vec = np.asarray(embedder.encode([text], show_progress_bar=False)[0], dtype=np.float32)
        self.vector_memory.append({"turn": self.user_turn_count, "text": text, "vector": vec})
        return self.user_turn_count

    def add_ai_turn(self, text: str) -> None:
        """Store an AI response in the conversation buffer."""
        self.buffer.append({"role": "AI", "text": text})

    def recall(self, query: str, k: int = 2, exclude_turn: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return the k most similar past user turns by cosine similarity."""
        if not self.vector_memory:
            return []
        embedder = get_embedder()
        q_vec = np.asarray(embedder.encode([query], show_progress_bar=False)[0], dtype=np.float64)

        scored = []
        for item in self.vector_memory:
            if exclude_turn is not None and item["turn"] == exclude_turn:
                continue
            sim = cosine_sim(q_vec, np.asarray(item["vector"], dtype=np.float64))
            scored.append({"turn": item["turn"], "text": item["text"], "score": round(float(sim), 4)})

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self) -> List[Dict[str, str]]:
        """Return the most recent buffer turns fitting within MAX_CONTEXT_TOKENS (oldest dropped from view)."""
        selected: List[Dict[str, str]] = []
        used = 0
        for turn in reversed(self.buffer):
            toks = self.approx_tokens(turn["text"])
            if used + toks <= self.max_context_tokens:
                selected.append(turn)
                used += toks
            else:
                break
        selected.reverse()
        return selected

    def buffer_stats(self) -> Dict[str, Any]:
        """Return token counts and whether older turns were dropped from the prompt buffer view."""
        view = self.history_for_prompt()
        view_tokens = sum(self.approx_tokens(t["text"]) for t in view)
        total_tokens = sum(self.approx_tokens(t["text"]) for t in self.buffer)
        return {
            "view_tokens": view_tokens,
            "total_tokens": total_tokens,
            "view_turns": len(view),
            "total_turns": len(self.buffer),
            "dropped_older_turns": len(view) < len(self.buffer),
        }

    def format_prompt_memory(self, recalled: List[Dict[str, Any]]) -> str:
        """Format key facts, recent buffer view, and recalled turns for build_prompt(history=...)."""
        facts_str = (
            f"customer_name={self.get_fact('customer_name', 'Unknown')}, "
            f"city={self.get_fact('city', 'Unknown')}, "
            f"last_order_id={self.get_fact('last_order_id', 'None')}"
        )
        view = self.history_for_prompt()
        buf_lines = [f"{t['role']}: {t['text']}" for t in view]
        rec_lines = [f"Turn {r['turn']} (sim={r['score']:.4f}): {r['text']}" for r in recalled]

        parts = [
            f"Key Facts: {facts_str}",
            "Recent Conversation Buffer:\n" + ("\n".join(buf_lines) if buf_lines else "(empty)"),
            "Recalled Past Turns:\n" + ("\n".join(rec_lines) if rec_lines else "(none)"),
        ]
        return "\n".join(parts)
