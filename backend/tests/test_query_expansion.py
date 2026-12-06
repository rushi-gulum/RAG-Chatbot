import os
import sys
from pathlib import Path
from types import SimpleNamespace

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import rag_pipeline.query_expansion as qe  # noqa: E402


def _fake_client(content=None, error=None):
    def _create(**kwargs):
        if error is not None:
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    return lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))


def test_expand_query_disabled_returns_none():
    old_val = os.environ.get("QUERY_EXPANSION")
    old_client = qe.shared_groq_client
    try:
        os.environ["QUERY_EXPANSION"] = "false"
        qe.shared_groq_client = _fake_client(error=RuntimeError("should not be called"))
        assert qe.expand_query("What is the child tax credit?") is None
    finally:
        qe.shared_groq_client = old_client
        if old_val is None:
            os.environ.pop("QUERY_EXPANSION", None)
        else:
            os.environ["QUERY_EXPANSION"] = old_val


def test_expand_query_enabled_returns_stripped_passage():
    old_val = os.environ.get("QUERY_EXPANSION")
    old_client = qe.shared_groq_client
    try:
        os.environ["QUERY_EXPANSION"] = "true"
        qe.shared_groq_client = _fake_client(content="  Qualifying children under age 17 qualify for $2,200.  ")
        result = qe.expand_query("How much is the child tax credit?")
        assert result == "Qualifying children under age 17 qualify for $2,200."
    finally:
        qe.shared_groq_client = old_client
        if old_val is None:
            os.environ.pop("QUERY_EXPANSION", None)
        else:
            os.environ["QUERY_EXPANSION"] = old_val


def test_expand_query_error_falls_back_to_none():
    old_val = os.environ.get("QUERY_EXPANSION")
    old_client = qe.shared_groq_client
    try:
        os.environ["QUERY_EXPANSION"] = "true"
        qe.shared_groq_client = _fake_client(error=TimeoutError("timed out"))
        assert qe.expand_query("How much is the child tax credit?") is None
    finally:
        qe.shared_groq_client = old_client
        if old_val is None:
            os.environ.pop("QUERY_EXPANSION", None)
        else:
            os.environ["QUERY_EXPANSION"] = old_val


def test_expand_query_oversized_and_empty_fall_back_to_none():
    old_val = os.environ.get("QUERY_EXPANSION")
    old_client = qe.shared_groq_client
    try:
        os.environ["QUERY_EXPANSION"] = "true"
        qe.shared_groq_client = _fake_client(content="x" * 1201)
        assert qe.expand_query("Question?") is None

        qe.shared_groq_client = _fake_client(content="   ")
        assert qe.expand_query("Question?") is None
    finally:
        qe.shared_groq_client = old_client
        if old_val is None:
            os.environ.pop("QUERY_EXPANSION", None)
        else:
            os.environ["QUERY_EXPANSION"] = old_val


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
