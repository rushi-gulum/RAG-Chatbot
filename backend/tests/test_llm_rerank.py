import os
import sys
from pathlib import Path
from types import SimpleNamespace

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import rag_pipeline.llm_reranker as lr  # noqa: E402


def _fake_client(content=None, error=None):
    def _create(**kwargs):
        if error is not None:
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    return lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))


def _sample_hits(n=5):
    return [
        {"chunk_id": f"c{i}", "text": f"passage {i}", "metadata": {"section_path": f"Sec {i}"}}
        for i in range(n)
    ]


def test_llm_rerank_disabled_returns_unchanged_order():
    old_val = os.environ.get("LLM_RERANK")
    old_client = lr.shared_groq_client
    try:
        os.environ["LLM_RERANK"] = "false"
        lr.shared_groq_client = _fake_client(error=RuntimeError("should not be called"))
        hits = _sample_hits(4)
        result = lr.llm_rerank("question", hits, 3)
        assert [h["chunk_id"] for h in result] == ["c0", "c1", "c2"]
        assert all("llm_rank" not in h for h in result)
    finally:
        lr.shared_groq_client = old_client
        if old_val is None:
            os.environ.pop("LLM_RERANK", None)
        else:
            os.environ["LLM_RERANK"] = old_val


def test_llm_rerank_reorders_ignores_invalid_and_duplicates_and_appends_rest():
    old_val = os.environ.get("LLM_RERANK")
    old_cand = os.environ.get("LLM_RERANK_CANDIDATES")
    old_client = lr.shared_groq_client
    try:
        os.environ["LLM_RERANK"] = "true"
        os.environ["LLM_RERANK_CANDIDATES"] = "4"
        lr.shared_groq_client = _fake_client(content='Here is the result: {"ranking": [3, 1, 3, -1, 99, "bad", true]}')
        hits = _sample_hits(5)
        result = lr.llm_rerank("question", hits, 5)
        assert [h["chunk_id"] for h in result] == ["c3", "c1", "c0", "c2", "c4"]
        assert result[0]["llm_rank"] == 0
        assert result[1]["llm_rank"] == 1
        assert "llm_rank" not in result[2]
    finally:
        lr.shared_groq_client = old_client
        if old_val is None:
            os.environ.pop("LLM_RERANK", None)
        else:
            os.environ["LLM_RERANK"] = old_val
        if old_cand is None:
            os.environ.pop("LLM_RERANK_CANDIDATES", None)
        else:
            os.environ["LLM_RERANK_CANDIDATES"] = old_cand


def test_llm_rerank_respects_top_k():
    old_val = os.environ.get("LLM_RERANK")
    old_client = lr.shared_groq_client
    try:
        os.environ["LLM_RERANK"] = "true"
        lr.shared_groq_client = _fake_client(content='{"ranking": [2, 0, 1]}')
        hits = _sample_hits(4)
        result = lr.llm_rerank("question", hits, 2)
        assert [h["chunk_id"] for h in result] == ["c2", "c0"]
    finally:
        lr.shared_groq_client = old_client
        if old_val is None:
            os.environ.pop("LLM_RERANK", None)
        else:
            os.environ["LLM_RERANK"] = old_val


def test_llm_rerank_falls_back_on_garbage_json_and_exceptions():
    old_val = os.environ.get("LLM_RERANK")
    old_client = lr.shared_groq_client
    try:
        os.environ["LLM_RERANK"] = "true"
        hits = _sample_hits(3)

        lr.shared_groq_client = _fake_client(content="not json at all")
        assert [h["chunk_id"] for h in lr.llm_rerank("question", hits, 2)] == ["c0", "c1"]

        lr.shared_groq_client = _fake_client(error=RuntimeError("api down"))
        assert [h["chunk_id"] for h in lr.llm_rerank("question", hits, 2)] == ["c0", "c1"]
    finally:
        lr.shared_groq_client = old_client
        if old_val is None:
            os.environ.pop("LLM_RERANK", None)
        else:
            os.environ["LLM_RERANK"] = old_val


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
