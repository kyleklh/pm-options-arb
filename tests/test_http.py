"""Tests for the retry logic in the shared HTTP helper (no network)."""

import pytest
import requests

from pm_options_arb import http


class FakeResp:
    def __init__(self, status, body=None, headers=None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def request(self, *a, **k):
        self.calls += 1
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(http.time, "sleep", lambda s: None)


def use(monkeypatch, responses):
    fake = FakeSession(responses)
    monkeypatch.setattr(http, "session", lambda: fake)
    return fake


def test_retries_rate_limit_then_succeeds(monkeypatch):
    fake = use(monkeypatch, [FakeResp(429), FakeResp(503), FakeResp(200, {"ok": 1})])
    assert http.get_json("https://x") == {"ok": 1}
    assert fake.calls == 3


def test_retries_network_error(monkeypatch):
    use(monkeypatch, [requests.ConnectionError("reset"), FakeResp(200, [1])])
    assert http.get_json("https://x") == [1]


def test_gives_up_after_retries(monkeypatch):
    use(monkeypatch, [FakeResp(429)] * 3)
    with pytest.raises(http.FetchError):
        http.get_json("https://x", retries=2)


def test_client_error_fails_fast(monkeypatch):
    fake = use(monkeypatch, [FakeResp(404), FakeResp(200, {})])
    with pytest.raises(http.FetchError):
        http.get_json("https://x")
    assert fake.calls == 1
