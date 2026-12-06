import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from rag_pipeline import query_rewriter  # noqa: E402


QUESTION = "And how much for other dependents?"
HISTORY = [
    {"role": "user", "content": "How much do I enter per qualifying child in Step 3 of the W-4?"},
    {"role": "assistant", "content": "Enter the per-child amount in Step 3."},
]
STANDALONE = "How much do I enter per other dependent in Step 3 of the W-4?"


def _rewrite_with_client(client_factory, history, enabled="true"):
    original_factory = query_rewriter.shared_groq_client
    original_setting = os.environ.get("QUERY_REWRITE")
    try:
        query_rewriter.shared_groq_client = client_factory
        os.environ["QUERY_REWRITE"] = enabled
        return query_rewriter.rewrite_query(QUESTION, history)
    finally:
        query_rewriter.shared_groq_client = original_factory
        if original_setting is None:
            os.environ.pop("QUERY_REWRITE", None)
        else:
            os.environ["QUERY_REWRITE"] = original_setting


def _fake_client(content):
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
    create = Mock(return_value=response)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return Mock(return_value=client), create


def test_empty_history_returns_original_without_calling_model():
    client_factory, _ = _fake_client(STANDALONE)
    assert _rewrite_with_client(client_factory, []) == QUESTION
    client_factory.assert_not_called()


def test_follow_up_is_replaced_with_standalone_question():
    client_factory, create = _fake_client(f'  "{STANDALONE}"  ')
    assert _rewrite_with_client(client_factory, HISTORY) == STANDALONE
    client_factory.assert_called_once_with()
    create.assert_called_once()
    options = create.call_args.kwargs
    # The history goes in as one transcript message, followed by the question to rewrite.
    messages = options["messages"]
    assert [message["role"] for message in messages] == ["system", "user"]
    prompt = messages[1]["content"]
    assert f"User: {HISTORY[0]['content']}" in prompt
    assert f"Assistant: {HISTORY[1]['content']}" in prompt
    assert prompt.endswith(f"Final user question: {QUESTION}")
    assert options["model"] == os.getenv("QUERY_REWRITE_MODEL", "openai/gpt-oss-20b")
    assert options["temperature"] == 0
    assert options["max_tokens"] == 200


def test_client_exception_returns_original_question():
    client_factory, create = _fake_client(STANDALONE)
    create.side_effect = RuntimeError("client unavailable")
    assert _rewrite_with_client(client_factory, HISTORY) == QUESTION
    create.assert_called_once()


def test_empty_reply_returns_original_question():
    client_factory, create = _fake_client(None)
    assert _rewrite_with_client(client_factory, HISTORY) == QUESTION
    create.assert_called_once()


def test_oversized_reply_returns_original_question():
    client_factory, create = _fake_client("x" * (3 * len(QUESTION) + 201))
    assert _rewrite_with_client(client_factory, HISTORY) == QUESTION
    create.assert_called_once()


def test_disabled_rewriting_returns_original_without_calling_model():
    client_factory, _ = _fake_client(STANDALONE)
    assert _rewrite_with_client(client_factory, HISTORY, enabled="false") == QUESTION
    client_factory.assert_not_called()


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
