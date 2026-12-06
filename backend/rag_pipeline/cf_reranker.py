"""Cross-encoder reranking through Cloudflare Workers AI (bge-reranker-base).

Hybrid search finds the right passage for most questions but often ranks it 2nd to 5th. A
cross-encoder reads the question and each passage together and scores how well the passage
answers it, so the best candidates are reordered before the top few go to the model.

bge-reranker-base reads at most 512 tokens of question plus passage, and a chunk can be longer
(a table chunk especially: every amount is several tokens). So each passage is scored in
overlapping windows, each starting with the chunk's section label, and keeps its best window.

The reranker's score is not used alone. On near-identical passages, such as the wage tables for
each payroll period, it gives every one about 0.99 and cannot tell them apart, while the fused
keyword and meaning ranking can. So the final order adds a bonus for the fused rank to the
reranker's score (on the logit scale, where 0.99 and 0.999 are far apart).
"""

import logging
import math
import os
from typing import Any, Dict, List, Optional

import requests  # noqa: F401  (tests patch requests.post through this module)

from rag_pipeline import cf_accounts

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "@cf/baai/bge-reranker-base"
# About 100 words leave room in 512 tokens for a numeric table window (several tokens per
# amount), the section label and the question.
WINDOW_WORDS = 100
WINDOW_STEP = 70
BATCH_SIZE = 32
# Weight of the fused-rank bonus: the fused 1st passage gains 2.0 logits, the 2nd 1.0, the 3rd
# 0.67 and so on. Measured on the IRS gold questions against fused order and reranker alone.
DEFAULT_FUSION_WEIGHT = 2.0


def _env_number(name: str, default: float, minimum: float) -> float:
    try:
        return max(minimum, float(os.getenv(name, default)))
    except ValueError:
        logger.warning(f"Ignoring {name}={os.getenv(name)!r}: not a number")
        return default


def rerank_enabled() -> bool:
    return os.getenv("RERANK", "true").lower() != "false"


def rerank_candidates() -> int:
    return int(_env_number("RERANK_CANDIDATES", 30, 1))


def passage_windows(text: str, words: int = WINDOW_WORDS, step: int = WINDOW_STEP) -> List[str]:
    """The passage cut into overlapping windows of `words` words, each led by the chunk's
    section label ("Publication > Section | body")."""
    if words < 1 or not 1 <= step <= words:
        raise ValueError("Windows need 1 <= step <= words.")
    label, separator, body = text.partition(" | ")
    if not separator or len(label) > 300:
        label, body = "", text
    tokens = body.split()
    if not tokens:
        return [text] if text.strip() else []
    windows = []
    start = 0
    while True:
        piece = " ".join(tokens[start:start + words])
        windows.append(f"{label} | {piece}" if label else piece)
        if start + words >= len(tokens):
            break
        start += step
    return windows


def _logit(probability: float) -> float:
    p = min(max(probability, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


class CloudflareReranker:
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or os.getenv("RERANK_MODEL", DEFAULT_MODEL)
        self.timeout = _env_number("RERANK_TIMEOUT_SECONDS", 10, 1)
        self.fusion_weight = _env_number("RERANK_FUSION_WEIGHT", DEFAULT_FUSION_WEIGHT, 0)
        if not cf_accounts.has_credentials():
            raise ValueError("Reranking needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN.")

    def _score_batch(self, query: str, texts: List[str]) -> List[float]:
        response = cf_accounts.run(
            self.model_name,
            {"query": query, "contexts": [{"text": text} for text in texts]},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("success") is False:
            raise RuntimeError(f"Cloudflare reranking failed: {payload.get('errors')}")
        items = (payload.get("result") or {}).get("response")
        if not isinstance(items, list):
            raise RuntimeError("Cloudflare reranking returned no scores")
        scores: Dict[int, float] = {}
        for item in items:
            index, score = int(item["id"]), float(item["score"])
            if not 0 <= index < len(texts) or not math.isfinite(score):
                raise RuntimeError(f"Cloudflare reranking returned a bad score: {item}")
            scores[index] = score
        if len(scores) != len(texts):
            raise RuntimeError(f"Cloudflare reranking scored {len(scores)} of {len(texts)} passages")
        return [scores[i] for i in range(len(texts))]

    def _score(self, query: str, texts: List[str]) -> List[float]:
        """A relevance score (0 to 1) for each text; raises if any batch fails."""
        scores: List[float] = []
        for start in range(0, len(texts), BATCH_SIZE):
            scores += self._score_batch(query, texts[start:start + BATCH_SIZE])
        return scores

    def rerank(self, query: str, hits: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        """The `top_k` hits that best answer the query, best first.

        `hits` must be in fused order. Each returned hit carries rerank_score (the cross-encoder's
        best window, 0 to 1) and rank_score (that score with the fused-rank bonus).
        """
        if not hits:
            return []
        owners: List[int] = []
        texts: List[str] = []
        for index, hit in enumerate(hits):
            for window in passage_windows(hit.get("text") or ""):
                owners.append(index)
                texts.append(window)
        best: List[Optional[float]] = [None] * len(hits)
        if texts:
            for owner, score in zip(owners, self._score(query, texts)):
                if best[owner] is None or score > best[owner]:
                    best[owner] = score

        def rank_score(index: int) -> float:
            # A passage with no text to score keeps only its fused-rank bonus.
            base = _logit(best[index]) if best[index] is not None else _logit(0.0)
            return base + self.fusion_weight / (1 + index)

        order = sorted(range(len(hits)), key=rank_score, reverse=True)[:top_k]
        results = []
        for i in order:
            hit = dict(hits[i])
            hit["rerank_score"] = round(best[i], 6) if best[i] is not None else 0.0
            hit["rank_score"] = round(rank_score(i), 4)
            results.append(hit)
        return results
