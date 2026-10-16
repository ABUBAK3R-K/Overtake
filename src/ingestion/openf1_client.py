"""Throttled, cached, resumable client for the OpenF1 free tier.

Free-tier limits: 3 requests/second and 30 requests/minute. We stay under both with a
fixed minimum spacing between requests (``MIN_INTERVAL``), back off on HTTP 429, and
cache every response on disk (``data/cache/openf1/``). A cached response never touches
the network again, so a re-run (or a crash and restart) re-requests nothing it already has.

Historical data only; there is no live mode.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import requests

from src.ingestion.session import CACHE_DIR

log = logging.getLogger("overtake.ingestion.openf1")

BASE_URL = "https://api.openf1.org/v1"
CACHE = CACHE_DIR / "openf1"
MIN_INTERVAL = 2.2  # seconds between network requests: 27/min, under the 30/min cap
MAX_RETRIES = 6
TIMEOUT = 90

_last_request = 0.0


def _cache_path(endpoint: str, params: dict[str, Any]) -> Path:
    key = json.dumps(sorted((k, str(v)) for k, v in params.items()))
    digest = hashlib.sha1(key.encode()).hexdigest()[:16]
    return CACHE / f"{endpoint}_{digest}.json"


def get(endpoint: str, **params: Any) -> list[dict[str, Any]]:
    """GET ``/v1/<endpoint>`` with query ``params``; filter operators go in the key
    (``**{"date>": "2025-03-16T05:00:00"}``). Returns the parsed JSON list."""
    global _last_request
    path = _cache_path(endpoint, params)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    CACHE.mkdir(parents=True, exist_ok=True)
    for attempt in range(MAX_RETRIES):
        wait = MIN_INTERVAL - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        try:
            resp = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=TIMEOUT)
        except requests.RequestException as exc:
            log.warning("openf1 %s: %s (attempt %d/%d)", endpoint, type(exc).__name__, attempt + 1, MAX_RETRIES)
            time.sleep(5 * (attempt + 1))
            continue
        if resp.status_code == 429:
            sleep = float(resp.headers.get("Retry-After", 20)) + 5 * attempt
            log.warning("openf1 rate limit hit on %s, sleeping %.0fs", endpoint, sleep)
            time.sleep(sleep)
            continue
        if resp.status_code == 404:  # OpenF1 answers 404 for "no rows match"
            data: list[dict[str, Any]] = []
        elif resp.status_code >= 500:
            log.warning("openf1 %s: HTTP %d (attempt %d/%d)", endpoint, resp.status_code, attempt + 1, MAX_RETRIES)
            time.sleep(5 * (attempt + 1))
            continue
        else:
            resp.raise_for_status()
            data = resp.json()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)  # atomic: a crash never leaves a half-written cache file
        return data
    raise RuntimeError(f"openf1 {endpoint} {params}: gave up after {MAX_RETRIES} attempts")
