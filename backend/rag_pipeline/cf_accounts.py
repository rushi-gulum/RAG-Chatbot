"""Cloudflare Workers AI accounts, used in turn.

The free plan gives each account 10,000 neurons a day (reset at 00:00 UTC). Indexing a few
long PDFs with figure descriptions can use that up, and then embeddings, reranking and vision
all fail with HTTP 429 (error code 4006) until the next day. With more than one account, a
request that hits that limit is sent again with the next account, and the spent account is
skipped until the UTC date changes.

Accounts: CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN first, then CLOUDFLARE_EXTRA_ACCOUNTS
as "account_id:token,account_id:token".
"""

import logging
import os
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

logger = logging.getLogger(__name__)

_API = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"
_DAILY_LIMIT_CODE = 4006

_lock = threading.Lock()
_spent: Dict[str, str] = {}  # account id -> UTC date its daily allocation ran out
_current = 0


def accounts() -> List[Tuple[str, str]]:
    """(account_id, token) pairs in the order they are tried, without duplicates."""
    pairs: List[Tuple[str, str]] = []
    primary = (os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip(), os.getenv("CLOUDFLARE_API_TOKEN", "").strip())
    if all(primary):
        pairs.append(primary)
    for item in os.getenv("CLOUDFLARE_EXTRA_ACCOUNTS", "").split(","):
        account, _, token = item.strip().partition(":")
        pair = (account.strip(), token.strip())
        if all(pair) and pair not in pairs:
            pairs.append(pair)
    return pairs


def has_credentials() -> bool:
    return bool(accounts())


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _daily_limit_reached(response) -> bool:
    if getattr(response, "status_code", 200) != 429:
        return False
    try:
        errors = response.json().get("errors") or []
    except Exception:
        return False
    return any(isinstance(e, dict) and e.get("code") == _DAILY_LIMIT_CODE for e in errors)


def run(model: str, payload: Dict[str, Any], *, timeout: float) -> requests.Response:
    """POST `payload` to a Workers AI model, moving to the next account when one is spent.

    Returns the response of the first account that is not over its daily limit (the caller
    checks its status as before). If every account is spent, returns the last 429 response.
    """
    global _current
    pairs = accounts()
    if not pairs:
        raise ValueError("Cloudflare Workers AI needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN.")
    today = _today()
    with _lock:
        start = _current % len(pairs)
    order = pairs[start:] + pairs[:start]
    fresh = [pair for pair in order if _spent.get(pair[0]) != today]
    # When every account is marked spent, try them all once more: the day may have turned.
    response: Optional[requests.Response] = None
    for account, token in fresh or order:
        response = requests.post(
            _API.format(account=account, model=model),
            headers={"Authorization": f"Bearer {token}"},
            json=payload,
            timeout=timeout,
        )
        if not _daily_limit_reached(response):
            with _lock:
                _spent.pop(account, None)
                _current = pairs.index((account, token))
            return response
        with _lock:
            if _spent.get(account) != today:
                logger.warning(
                    "Cloudflare account ...%s used its daily free allocation; trying the next one",
                    account[-4:],
                )
            _spent[account] = today
    return response
