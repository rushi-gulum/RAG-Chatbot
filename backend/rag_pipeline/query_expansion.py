"""Generate a hypothetical answer passage for search (HyDE).

Questions worded differently from the source document miss both vector and keyword search;
a short passage written in the document's style shares its vocabulary and improves recall.
"""

import logging
import os

from rag_pipeline.llm_generator import shared_groq_client


logger = logging.getLogger(__name__)

EXPANSION_PROMPT = (
    "Write a short passage (2-3 sentences) as it would appear in a technical or government "
    "document that directly answers the user's question. This is a hypothetical document used "
    "only for search, not shown to users. Use the same terminology a formal document would use. "
    "Do not use first person, and do not mention or repeat the question."
)


def expand_query(question: str) -> str | None:
    if os.getenv("QUERY_EXPANSION", "false").strip().lower() != "true":
        return None

    model = os.getenv("QUERY_EXPANSION_MODEL", "openai/gpt-oss-20b")
    options = {"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {}
    messages = [
        {"role": "system", "content": EXPANSION_PROMPT},
        {"role": "user", "content": question},
    ]

    try:
        response = shared_groq_client().chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            max_tokens=250,
            timeout=4,
            **options,
        )
        passage = (response.choices[0].message.content or "").strip()
    except Exception as error:
        logger.warning("Query expansion failed (%s)", type(error).__name__)
        return None

    if not passage or len(passage) > 1200:
        logger.warning("Query expansion returned an empty or oversized passage")
        return None

    return passage
