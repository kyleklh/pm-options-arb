"""Shared HTTP helper for the public market data APIs.

All three venues (Deribit, Polymarket, Kalshi) are queried through `get_json`
and `post_json`. They add three things on top of plain `requests`:

1. A timeout on every call, so a hung connection cannot stall the logger.
2. Automatic retries with exponential backoff on rate limits (HTTP 429) and
   temporary server errors (HTTP 5xx), plus network errors. "Exponential
   backoff" means waiting 1s, then 2s, then 4s, and so on between tries, which
   is what all three venues' docs ask clients to do.
3. A single `FetchError` type, so callers only need one `except` clause.

Rate limits as documented (checked November 2026):
- Deribit: public calls are limited per IP. `public/get_instruments` is the
  most expensive method (about 1 request per second sustained).
- Polymarket Gamma: about 300 to 500 requests per 10 seconds per endpoint.
  Polymarket CLOB `/books`: 500 requests per 10 seconds.
- Kalshi: unauthenticated limits are not published; docs say back off on 429.
We make only a handful of calls per snapshot, far below all of these.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import requests

log = logging.getLogger(__name__)

# A generic client name. We deliberately do not put any personal contact
# details in the User-Agent.
USER_AGENT = "pm-options-arb-research/0.1"
DEFAULT_TIMEOUT = 20  # seconds
RETRY_STATUS = {429, 500, 502, 503, 504}


class FetchError(RuntimeError):
    """Raised when a request still fails after all retries."""


_session: requests.Session | None = None


def session() -> requests.Session:
    """Return one shared Session (reuses TCP connections across calls)."""
    global _session
    if _session is None:
        s = requests.Session()
        # requests sends "Accept-Encoding: gzip, deflate" by default, which
        # Polymarket requires for large /events pages.
        s.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
        _session = s
    return _session


def _request(
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: Any = None,
    retries: int = 4,
    backoff: float = 1.0,
    timeout: float = DEFAULT_TIMEOUT,
) -> Any:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = session().request(
                method, url, params=params, json=json_body, timeout=timeout
            )
            if resp.status_code in RETRY_STATUS:
                # Honor the server's Retry-After header if it sends one.
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else backoff * 2**attempt
                last_err = FetchError(f"HTTP {resp.status_code} from {url}")
                if attempt < retries:
                    log.warning("%s, retrying in %.1fs", last_err, wait)
                    time.sleep(wait)
                    continue
                break
            resp.raise_for_status()
            return resp.json()
        except (requests.ConnectionError, requests.Timeout) as e:
            last_err = e
            if attempt < retries:
                wait = backoff * 2**attempt
                log.warning("Network error on %s (%s), retrying in %.1fs", url, e, wait)
                time.sleep(wait)
                continue
        except (requests.HTTPError, ValueError) as e:
            # 4xx other than 429, or a body that is not JSON: retrying will
            # not help, so fail immediately.
            raise FetchError(f"{method} {url} failed: {e}") from e
    raise FetchError(f"{method} {url} failed after {retries + 1} attempts: {last_err}")


def get_json(url: str, params: dict[str, Any] | None = None, **kw: Any) -> Any:
    return _request("GET", url, params=params, **kw)


def post_json(url: str, body: Any, **kw: Any) -> Any:
    return _request("POST", url, json_body=body, **kw)
