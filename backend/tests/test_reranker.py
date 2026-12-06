import os
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from rag_pipeline.cf_reranker import (  # noqa: E402
    WINDOW_STEP,
    WINDOW_WORDS,
    CloudflareReranker,
    passage_windows,
    rerank_candidates,
    rerank_enabled,
)


def _with_env(updates, fn):
    """Run fn() with temporary os.environ overrides and restore afterwards."""
    previous = {k: os.environ.get(k) for k in updates}
    try:
        for key, value in updates.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        return fn()
    finally:
        for key, old_value in previous.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value


def test_passage_windows_short_text():
    text = "Pub > Section | a few words"
    assert passage_windows(text) == [text]


def test_passage_windows_long_body_overlaps_and_covers_end():
    label = "Pub > Section"
    words = [f"w{i}" for i in range(400)]
    text = f"{label} | {' '.join(words)}"
    windows = passage_windows(text)

    assert len(windows) > 1
    prefix = f"{label} | "
    for window in windows:
        assert window.startswith(prefix)

    # Check window size and overlap step between consecutive windows.
    bodies = [w[len(prefix):].split() for w in windows]
    assert len(bodies[0]) == WINDOW_WORDS
    assert bodies[1][:WINDOW_WORDS - WINDOW_STEP] == bodies[0][WINDOW_STEP:]

    # Together they cover the last word of the body.
    assert bodies[-1][-1] == words[-1]


def test_passage_windows_no_separator():
    words = [f"w{i}" for i in range(WINDOW_WORDS + 20)]
    windows = passage_windows(" ".join(words))
    assert len(windows) == 2
    assert not any(" | " in w for w in windows)
    assert windows[0].split()[0] == "w0"
    assert windows[-1].split()[-1] == words[-1]


def test_passage_windows_long_label_treated_as_body():
    long_label = "x" * 301
    text = f"{long_label} | short body"
    windows = passage_windows(text)
    assert len(windows) == 1
    assert windows[0] == text


def _make_fake_reranker(scorer):
    def _build():
        reranker = CloudflareReranker()
        reranker._score = scorer
        return reranker

    return _with_env(
        {"CLOUDFLARE_ACCOUNT_ID": "dummy-account", "CLOUDFLARE_API_TOKEN": "dummy-token"},
        _build,
    )


def test_rerank_orders_by_best_window_and_respects_top_k():
    def fake_score(query, texts):
        scores = []
        for text in texts:
            if "GOLD" in text:
                scores.append(0.95)
            elif "SILVER" in text:
                scores.append(0.6)
            else:
                scores.append(0.1)
        return scores

    reranker = _make_fake_reranker(fake_score)

    filler = " ".join(["pad"] * (WINDOW_WORDS * 2))
    hits = [
        {"id": "low", "text": "Pub > A | nothing special here"},
        {"id": "silver", "text": "Pub > B | SILVER is here"},
        {"id": "gold_last", "text": f"Pub > C | {filler} GOLD"},
    ]
    originals = [dict(h) for h in hits]

    results = reranker.rerank("find gold", hits, top_k=2)

    assert [r["id"] for r in results] == ["gold_last", "silver"]
    assert results[0]["rerank_score"] == 0.95
    assert results[1]["rerank_score"] == 0.6
    # Input dicts must not be modified.
    assert hits == originals
    assert all("rerank_score" not in h for h in hits)


def test_rerank_empty_hits_returns_empty_list():
    reranker = _make_fake_reranker(lambda q, texts: [])
    assert reranker.rerank("anything", [], top_k=5) == []


def test_rerank_enabled_and_candidates_env():
    def check_defaults():
        assert rerank_enabled() is True
        assert rerank_candidates() == 30

    _with_env({"RERANK": None, "RERANK_CANDIDATES": None}, check_defaults)

    def check_overrides():
        assert rerank_enabled() is False
        assert rerank_candidates() == 12

    _with_env({"RERANK": "false", "RERANK_CANDIDATES": "12"}, check_overrides)


def test_near_identical_scores_keep_the_fused_order():
    # The wage tables for each payroll period all score about 0.99; the fused order decides.
    reranker = _make_fake_reranker(lambda q, texts: [0.991, 0.992, 0.990][:len(texts)])
    hits = [{"id": "fused-1", "text": "a"}, {"id": "fused-2", "text": "b"}, {"id": "fused-3", "text": "c"}]
    assert [r["id"] for r in reranker.rerank("q", hits, top_k=3)] == ["fused-1", "fused-2", "fused-3"]


def test_an_incomplete_response_raises_so_search_falls_back():
    import rag_pipeline.cf_reranker as module

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"success": True, "result": {"response": [{"id": 1, "score": 0.5}]}}

    reranker = _make_fake_reranker(None)
    del reranker._score  # use the real scoring against the fake response
    original = module.cf_accounts.run
    module.cf_accounts.run = lambda *args, **kwargs: Response()
    try:
        try:
            reranker.rerank("q", [{"text": "a"}, {"text": "b"}], top_k=2)
        except RuntimeError as error:
            assert "1 of 2" in str(error)
        else:
            raise AssertionError("an incomplete response must raise")
    finally:
        module.cf_accounts.run = original


def _search_seen_by_reranker(vector_hits):
    """Run hybrid_search over fake vector hits (no keyword matches); return what reaches the reranker."""
    from types import SimpleNamespace
    from rag_pipeline.storage import VectorStore

    seen = []

    class FakeReranker:
        def rerank(self, query, hits, top_k):
            seen.extend(hits)
            return hits[:top_k]

    store = object.__new__(VectorStore)
    store.search_similar_chunks = lambda **kwargs: vector_hits
    store._keyword_candidates = lambda *args, **kwargs: []
    store._reranker = lambda: FakeReranker()
    embedder = SimpleNamespace(model_name="test-model", embed_query=lambda text: [0.0])
    _with_env({"RERANK_CANDIDATES": "30", "LLM_RERANK": "false"}, lambda: store.hybrid_search("zzz", embedder, top_k=5, rerank=True))
    return seen


def _hit(document, index):
    return {"chunk_id": f"{document}-{index}", "text": "qqq", "metadata": {"document_id": document}}


def test_a_small_document_outranked_by_a_big_one_still_reaches_the_reranker():
    seen = _search_seen_by_reranker([_hit("big", i) for i in range(40)] + [_hit("form", i) for i in range(10)])
    ids = [hit["chunk_id"] for hit in seen]
    assert ids[:30] == [f"big-{i}" for i in range(30)]
    assert ids[30:] == [f"form-{i}" for i in range(8)]


def test_per_document_candidates_stop_at_twice_the_candidate_count():
    seen = _search_seen_by_reranker([_hit("big", i) for i in range(30)] + [_hit(f"doc{i}", 0) for i in range(50)])
    assert len(seen) == 60
    assert [hit["chunk_id"] for hit in seen[30:]] == [f"doc{i}-0" for i in range(30)]


if __name__ == "__main__":
    import inspect
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and inspect.isfunction(f)]
    failed = 0
    for name, func in tests:
        try:
            func()
        except Exception as error:
            failed += 1
            print("FAIL", name, repr(error))
    print(len(tests) - failed, "passed", failed, "failed")
