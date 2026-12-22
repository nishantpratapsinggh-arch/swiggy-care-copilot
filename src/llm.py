"""Part D: Prompt builder, deterministic mock LLM, and grounded policy answering."""
from __future__ import annotations

import os
import re
from typing import Any, List, Optional, Sequence

SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")
MIN_SCORE = 0.30
NO_POLICY_MSG = "No policy found for this question."


def _load_static_sections() -> dict:
    """Read static Goal, Constraint, Format, and Example blocks from prompts/system_prompt.md."""
    if not os.path.exists(SYSTEM_PROMPT_PATH):
        return {
            "Goal": "Answer the customer's Swiggy care question using only the provided Context.",
            "Constraint": (
                "- Answer only from the context.\n"
                "- Cite the policy ID or [MEMORY] in square brackets.\n"
                "- Say 'No policy found for this question.' when context is insufficient.\n"
                "- Keep the answer under 80 words."
            ),
            "Format": "<Concise factual answer grounded in the first Context chunk> [<SOURCE_TAG>]",
            "Example": (
                "Example 1:\nQuestion: How long does a UPI refund take?\n"
                "Answer: UPI refunds take 2 to 3 business days after approval. [P02]\n\n"
                "Example 2:\nQuestion: What is the capital of Australia?\n"
                "Answer: No policy found for this question."
            ),
        }

    raw = open(SYSTEM_PROMPT_PATH, encoding="utf-8").read()
    sections = {}
    current = None
    buf: List[str] = []
    for line in raw.splitlines():
        m = re.match(r"^(Goal|Constraint|Format|Example):\s*$", line.strip())
        if m:
            if current is not None:
                sections[current] = "\n".join(buf).strip()
            current = m.group(1)
            buf = []
        else:
            buf.append(line)
    if current is not None:
        sections[current] = "\n".join(buf).strip()
    return sections


def _format_chunk(chunk: Any) -> str:
    """Format a chunk dict, (tag, text) tuple, or pre-tagged string with [TAG] prefix."""
    if isinstance(chunk, dict):
        tag = str(chunk.get("source_tag") or chunk.get("policy_id") or chunk.get("chunk_id") or "P00").strip("[] ")
        text = str(chunk.get("text", "")).strip()
        return f"[{tag}] {text}"
    if isinstance(chunk, (tuple, list)) and len(chunk) >= 2:
        tag = str(chunk[0]).strip("[] ")
        text = str(chunk[1]).strip()
        return f"[{tag}] {text}"
    s = str(chunk).strip()
    if re.match(r"^\[[^\]]+\]", s):
        return s
    return f"[CONTEXT] {s}"


def build_prompt(query: str, chunks: Sequence[Any], history: Optional[str] = None) -> str:
    """Build a structured prompt with Goal, Context, Constraint, Format, and Example sections."""
    static = _load_static_sections()

    if chunks:
        context_block = "\n---\n".join(_format_chunk(c) for c in chunks)
    else:
        context_block = "INSUFFICIENT_CONTEXT"

    history_block = f"\nConversation History:\n{history.strip()}\n" if history and history.strip() else ""

    prompt = (
        f"Goal:\n{static['Goal']}\n\n"
        f"Context:\n{context_block}\n\n"
        f"Constraint:\n{static['Constraint']}\n\n"
        f"Format:\n{static['Format']}\n\n"
        f"Example:\n{static['Example']}\n"
        f"{history_block}\n"
        f"Question:\n{query.strip()}\n"
    )
    return prompt


def _trim_under_80_words(text: str, tag: str) -> str:
    tag_str = f"[{tag}]"
    words = text.split()
    max_body_words = 75
    if len(words) > max_body_words:
        body = " ".join(words[:max_body_words]).rstrip(",;:") + "."
    else:
        body = " ".join(words)
    if body.endswith(tag_str):
        return body
    return f"{body} {tag_str}".strip()


def mock_llm(prompt: str) -> str:
    """Deterministic local LLM: extracts the first Context chunk and cites its [TAG], or refuses."""
    match = re.search(r"Context:\s*\n(.*?)\n\s*Constraint:", prompt, flags=re.DOTALL)
    if not match:
        return NO_POLICY_MSG

    context_section = match.group(1).strip()
    if not context_section or "INSUFFICIENT_CONTEXT" in context_section:
        return NO_POLICY_MSG

    first_chunk = context_section.split("\n---\n")[0].strip()
    tag_match = re.match(r"^\[([^\]]+)\]\s*(.*)$", first_chunk, flags=re.DOTALL)
    if not tag_match:
        return NO_POLICY_MSG

    tag = tag_match.group(1).strip()
    body = tag_match.group(2).strip()
    if not body:
        return NO_POLICY_MSG

    # Clean markdown policy heading if present (e.g. "## P02 - Refund Timelines\n...")
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if lines and lines[0].startswith("##"):
        heading = re.sub(r"^#+\s*", "", lines[0])
        rest = " ".join(lines[1:]).strip()
        cleaned = f"{heading}: {rest}" if rest else heading
    else:
        cleaned = " ".join(lines)

    return _trim_under_80_words(cleaned, tag)


def answer(query: str, k: int = 3, min_score: float = MIN_SCORE) -> str:
    """Retrieve top policy chunks, enforce MIN_SCORE threshold, build prompt, and call mock_llm."""
    from src.rag import retrieve

    hits = retrieve(query, k=k)
    if not hits or float(hits[0]["score"]) < min_score:
        prompt = build_prompt(query, chunks=[], history=None)
    else:
        prompt = build_prompt(query, chunks=hits, history=None)
    return mock_llm(prompt)


if __name__ == "__main__":
    print("In-scope test:", answer("How long does a UPI refund take?"))
    print("Out-of-scope test:", answer("What is the capital of Australia?"))
