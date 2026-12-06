import os
import sys
from pathlib import Path

import httpx
from groq import RateLimitError

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from rag_pipeline.llm_generator import AllKeysRateLimited, KeyRotator, _api_keys_from_env  # noqa: E402


def _limited(seconds):
    response = httpx.Response(429, headers={"retry-after": str(seconds)}, request=httpx.Request("POST", "https://api.groq.com"))
    return RateLimitError("rate limited", response=response, body=None)


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def _rotator(clients, max_wait=20.0):
    clock = FakeClock()
    return KeyRotator(clients, max_wait=max_wait, clock=clock, sleep=clock.sleep), clock


def test_requests_take_turns_across_keys():
    rotator, _ = _rotator(["a", "b", "c"])
    used = [rotator.call(lambda client: client) for _ in range(4)]
    assert used == ["a", "b", "c", "a"]


def test_a_rate_limited_key_rests_and_the_request_moves_on():
    calls = []

    def request(client):
        calls.append(client)
        if client == "a":
            raise _limited(420)
        return client

    rotator, clock = _rotator(["a", "b"])
    assert rotator.call(request) == "b"
    assert calls == ["a", "b"]
    # The next request would start on "b" anyway; the one after skips the resting "a".
    assert rotator.call(lambda client: client) == "b"
    assert rotator.call(lambda client: client) == "b"
    clock.now += 421
    assert {rotator.call(lambda client: client) for _ in range(2)} == {"a", "b"}


def test_every_key_limited_for_long_fails_fast_instead_of_waiting():
    def request(client):
        raise _limited(400)

    rotator, clock = _rotator(["a", "b"])
    try:
        rotator.call(request)
    except AllKeysRateLimited as error:
        assert 390 < error.wait_seconds <= 400
        assert "minute" in str(error)
    else:
        raise AssertionError("expected AllKeysRateLimited")
    assert clock.slept == []


def test_a_short_limit_is_waited_out():
    attempts = {"a": 0}

    def request(client):
        attempts["a"] += 1
        if attempts["a"] == 1:
            raise _limited(5)
        return "ok"

    rotator, clock = _rotator(["a"])
    assert rotator.call(request) == "ok"
    assert clock.slept == [5]


def test_keys_come_from_both_variables_once_each():
    saved = {name: os.environ.get(name) for name in ("GROQ_API_KEY", "GROQ_API_KEYS")}
    try:
        os.environ["GROQ_API_KEY"] = "k1"
        os.environ["GROQ_API_KEYS"] = "k2, k1\nk3,,"
        assert _api_keys_from_env() == ["k1", "k2", "k3"]
        del os.environ["GROQ_API_KEY"]
        os.environ["GROQ_API_KEYS"] = ""
        assert _api_keys_from_env() == []
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def test_the_app_shares_one_rotating_client():
    import rag_pipeline.llm_generator as generator

    saved = {name: os.environ.get(name) for name in ("GROQ_API_KEY", "GROQ_API_KEYS")}
    previous = generator._shared_client
    try:
        os.environ["GROQ_API_KEY"] = "gsk_test_1"
        os.environ["GROQ_API_KEYS"] = "gsk_test_2,gsk_test_3"
        generator._shared_client = None
        client = generator.shared_groq_client()
        assert client is generator.shared_groq_client()
        assert len(client.rotator.clients) == 3

        from evaluation.ragas_evaluation import RAGASEvaluator
        assert RAGASEvaluator().evaluation_llm is client
    finally:
        generator._shared_client = previous
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
