"""A fast LLM reads the cross-encoder's top passages and puts the ones that answer the question first.

bge-reranker-base matches wording more than meaning. Measured on 53 gold questions (28 on four
papers, 12 held-out rewordings, 13 IRS): the right passage ranked first went from 18/28, 8/12 and
11/13 to 22/28, 10/12 and 11/13 with openai/gpt-oss-20b reading 250 words of each of 10 passages.
120 words hid answers late in a chunk; gpt-oss-120b was no better and slower. About 0.6 s per
question; on any failure the cross-encoder order is kept.
"""

import json
import logging
import os

from rag_pipeline.llm_generator import shared_groq_client


logger = logging.getLogger(__name__)

RERANK_PROMPT = (
    "You are a search relevance judge. Given a question and numbered passages, "
    "return a JSON object with a single key \"ranking\" containing the passage numbers "
    "that help answer the question, ordered from most useful to least useful. "
    "Reply with JSON only: {\"ranking\": [...]}"
)


def llm_rerank_enabled() -> bool:
    return os.getenv("LLM_RERANK", "true").strip().lower() == "true"


def llm_rerank_candidates() -> int:
    try:
        return max(1, int(os.getenv("LLM_RERANK_CANDIDATES", "10")))
    except ValueError:
        return 10


def _excerpt_words() -> int:
    try:
        return max(20, int(os.getenv("LLM_RERANK_WORDS", "250")))
    except ValueError:
        return 250


def _extract_json(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in LLM rerank response")
    return json.loads(text[start : end + 1])


def llm_rerank(question: str, hits: list[dict], top_k: int) -> list[dict]:
    if not llm_rerank_enabled() or not hits or top_k <= 0:
        return hits[:top_k]

    pool_size = llm_rerank_candidates()
    pool = hits[:pool_size]
    lines = []
    for i, hit in enumerate(pool):
        section_path = (hit.get("metadata") or {}).get("section_path", "")
        # The answer can sit late in a 350-word chunk; too short an excerpt hides it from the judge.
        words = (hit.get("text") or "").split()[:_excerpt_words()]
        lines.append(f"[{i}] {section_path} | {' '.join(words)}")

    model = os.getenv("LLM_RERANK_MODEL", "openai/gpt-oss-20b")
    options = {"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {}
    messages = [
        {"role": "system", "content": RERANK_PROMPT},
        {"role": "user", "content": f"Question: {question}\n\nPassages:\n" + "\n".join(lines)},
    ]

    try:
        response = shared_groq_client().chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            max_tokens=300,
            timeout=6,
            **options,
        )
        raw = (response.choices[0].message.content or "").strip()
        parsed = _extract_json(raw)
        ranking = parsed.get("ranking")
        if not isinstance(ranking, list):
            raise ValueError("Missing 'ranking' list in LLM rerank response")
    except Exception as error:
        logger.warning("LLM rerank failed (%s)", type(error).__name__)
        return hits[:top_k]

    seen: set[int] = set()
    ordered: list[dict] = []
    for idx in ranking:
        if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < len(pool) and idx not in seen:
            seen.add(idx)
            hit = dict(pool[idx])
            hit["llm_rank"] = len(ordered)
            ordered.append(hit)

    for i, hit in enumerate(hits):
        if i >= len(pool) or i not in seen:
            ordered.append(hit)

    return ordered[:top_k]
