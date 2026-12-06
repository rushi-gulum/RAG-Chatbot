import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_pipeline import cf_accounts  # noqa: E402

_KEYS = ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_EXTRA_ACCOUNTS")


class _Response:
    def __init__(self, status, code=None):
        self.status_code = status
        self._code = code

    def json(self):
        if self._code is None:
            return {"success": True, "result": {}}
        return {"success": False, "errors": [{"code": self._code, "message": "limit"}]}


def _run_with(env, replies, calls_out):
    """Call cf_accounts.run with a fake requests.post; `replies` maps account id to a response."""
    previous = {key: os.environ.get(key) for key in _KEYS}
    original_post = cf_accounts.requests.post
    cf_accounts._spent.clear()
    cf_accounts._current = 0

    def post(url, headers, json, timeout):
        account = url.split("/accounts/")[1].split("/")[0]
        calls_out.append((account, headers["Authorization"]))
        return replies[account]

    try:
        for key in _KEYS:
            os.environ.pop(key, None)
        os.environ.update(env)
        cf_accounts.requests.post = post
        return cf_accounts.run("@cf/baai/bge-m3", {"text": ["x"]}, timeout=5)
    finally:
        cf_accounts.requests.post = original_post
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


_TWO = {
    "CLOUDFLARE_ACCOUNT_ID": "first",
    "CLOUDFLARE_API_TOKEN": "t1",
    "CLOUDFLARE_EXTRA_ACCOUNTS": "second:t2, first:t1",
}


def test_accounts_list_primary_first_without_duplicates():
    previous = {key: os.environ.get(key) for key in _KEYS}
    try:
        os.environ.update(_TWO)
        assert cf_accounts.accounts() == [("first", "t1"), ("second", "t2")]
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_spent_account_hands_over_to_the_next_and_is_skipped_afterwards():
    calls = []
    response = _run_with(_TWO, {"first": _Response(429, 4006), "second": _Response(200)}, calls)
    assert response.status_code == 200
    assert calls == [("first", "Bearer t1"), ("second", "Bearer t2")]
    assert cf_accounts._spent == {"first": cf_accounts._today()}
    # The next request goes straight to the account that worked.
    calls.clear()
    original_post = cf_accounts.requests.post
    try:
        os.environ.update(_TWO)
        cf_accounts.requests.post = lambda url, headers, json, timeout: (
            calls.append(url.split("/accounts/")[1].split("/")[0]) or _Response(200))
        cf_accounts.run("@cf/baai/bge-m3", {"text": ["x"]}, timeout=5)
    finally:
        cf_accounts.requests.post = original_post
        for key in _KEYS:
            os.environ.pop(key, None)
    assert calls == ["second"]


def test_other_errors_are_returned_without_switching_accounts():
    calls = []
    response = _run_with(_TWO, {"first": _Response(500), "second": _Response(200)}, calls)
    assert response.status_code == 500
    assert [account for account, _ in calls] == ["first"]
    assert not cf_accounts._spent


def test_every_account_spent_returns_the_last_429():
    calls = []
    response = _run_with(_TWO, {"first": _Response(429, 4006), "second": _Response(429, 4006)}, calls)
    assert response.status_code == 429
    assert [account for account, _ in calls] == ["first", "second"]


def test_no_credentials_raises():
    try:
        _run_with({}, {}, [])
    except ValueError:
        pass
    else:
        raise AssertionError("missing credentials must raise")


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
