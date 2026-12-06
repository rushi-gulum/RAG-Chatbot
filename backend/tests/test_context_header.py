import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from rag_pipeline.llm_generator import LLMGenerator  # noqa: E402


def test_chunk_with_page_includes_page_number():
    gen = object.__new__(LLMGenerator)
    chunks = [
        {
            "text": "Sample passage text.",
            "metadata": {"filename": "p501.pdf", "page": 3, "chunk_index": 12},
            "similarity_score": 0.0,
        }
    ]
    result = gen._prepare_context(chunks)
    assert "(From: p501.pdf, page 3)" in result
    assert "**Source 1** (From: p501.pdf, page 3):\nSample passage text.\n" == result
    assert "Relevance" not in result
    assert "Chunk:" not in result


def test_chunk_without_page_omits_page():
    gen = object.__new__(LLMGenerator)
    chunks = [
        {
            "text": "Another passage.",
            "metadata": {"filename": "p501.pdf", "chunk_index": 4},
        },
        {
            "text": "Third passage.",
            "metadata": {"filename": "p502.pdf", "page": None},
        },
    ]
    result = gen._prepare_context(chunks)
    assert "(From: p501.pdf)" in result
    assert "(From: p502.pdf)" in result
    assert "page" not in result
    assert "Relevance" not in result
    assert "Chunk:" not in result


def test_numbering_and_separator():
    gen = object.__new__(LLMGenerator)
    chunks = [
        {"text": "First", "metadata": {"filename": "a.pdf", "page": 1}},
        {"text": "Second", "metadata": {"filename": "b.pdf"}},
    ]
    result = gen._prepare_context(chunks)
    parts = result.split("\n---\n")
    assert len(parts) == 2
    assert parts[0].startswith("**Source 1** (From: a.pdf, page 1):\nFirst")
    assert parts[1].startswith("**Source 2** (From: b.pdf):\nSecond")
    assert "Relevance" not in result
    assert "Chunk:" not in result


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
