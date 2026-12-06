"""On-disk cache for vision-model results.

Vision-model calls (for describing figures or OCR-ing PDF pages) consume
paid/limited Cloudflare quota, while results for the same image, model, and
prompt do not change. Caching them on disk avoids paying again on re-indexing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

_DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / ".vision_cache"


def _is_disabled() -> bool:
    return os.environ.get("VISION_CACHE", "").strip().lower() == "false"


def _cache_dir() -> Path:
    env_dir = os.environ.get("VISION_CACHE_DIR", "").strip()
    return Path(env_dir) if env_dir else _DEFAULT_CACHE_DIR


def _entry_path(key: str) -> Path:
    return _cache_dir() / key[:2] / f"{key}.json"


def cache_key(image_bytes: bytes, model: str, prompt: str) -> str:
    """Return the SHA-256 hex digest for (model, prompt, image_bytes)."""
    hasher = hashlib.sha256()
    hasher.update(f"{model}\n{prompt}\n".encode("utf-8"))
    hasher.update(image_bytes)
    return hasher.hexdigest()


def get(key: str) -> str | None:
    """Return cached text for *key*, or None on miss, disabled cache, or error."""
    if _is_disabled() or not key or len(key) < 2:
        return None
    path = _entry_path(key)
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        text = data.get("text")
        return text if isinstance(text, str) and text else None
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.warning("Vision cache read failed for %s: %s", path, exc)
        return None


def put(key: str, text: str, model: str = "") -> None:
    """Atomically store *text* for *key*. Never raises; ignores empty text."""
    if _is_disabled() or not key or len(key) < 2 or not text:
        return
    path = _entry_path(key)
    payload = {
        "text": text,
        "model": model,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp_path: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{key}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            json.dump(payload, tmp_file)
        os.replace(tmp_path, path)
        tmp_path = None
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("Vision cache write failed for %s: %s", path, exc)
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
