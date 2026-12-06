"""Rewrite a follow-up question into one that stands on its own, for retrieval and answering."""

import logging
import os

from rag_pipeline.llm_generator import shared_groq_client


logger = logging.getLogger(__name__)

REWRITE_PROMPT = (
    "Rewrite only the final user question into one self-contained question. "
    "Use earlier turns only to resolve references such as pronouns, 'and for...', "
    "or 'what about...'. Preserve the user's wording, numbers, and named forms "
    "as much as possible. Do not add facts or answer the question. "
    "If the final question already stands alone, return it unchanged. "
    "Reply with the question only."
)


def rewrite_query(question: str, history: list[dict]) -> str:
    if not history or os.getenv("QUERY_REWRITE", "true").strip().lower() == "false":
        return question

    model = os.getenv("QUERY_REWRITE_MODEL", "openai/gpt-oss-20b")
    options = {"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {}
    # The conversation goes in as a transcript, not as chat turns: given real turns, the model
    # tends to answer the final question instead of rewriting it.
    transcript = "\n".join(
        f"{'User' if turn['role'] == 'user' else 'Assistant'}: {turn['content']}" for turn in history
    )
    messages = [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": f"Conversation so far:\n{transcript}\n\nFinal user question: {question}"},
    ]

    try:
        response = shared_groq_client().chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            max_tokens=200,
            **options,
        )
        standalone = (response.choices[0].message.content or "").strip().strip("\"'“”‘’").strip()
    except Exception as error:
        logger.warning("Query rewrite failed (%s)", type(error).__name__)
        return question

    if not standalone or len(standalone) > 3 * len(question) + 200:
        logger.warning("Query rewrite returned an empty or oversized question")
        return question

    if standalone != question:
        logger.info("Query rewrite: %s -> %s", question, standalone)
    return standalone
