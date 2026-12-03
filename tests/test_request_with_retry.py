"""_request_with_retry のリトライ・即時失敗・APIキー秘匿のテスト."""

from __future__ import annotations

from typing import List

import pytest
import requests

from core.steam_client import SteamAPIError, _mask_api_key, _request_with_retry
from tests.conftest import FakeResponse, FakeSession

URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
SECRET = "ABCDEF0123456789SECRET"
OK_BODY = {"response": {"reviews": []}}


# ---------------------------------------------------------------------------
# リトライして成功するケース
# ---------------------------------------------------------------------------
def test_429_then_success_uses_retry_after(sleep_calls: List[float]) -> None:
    session = FakeSession([
        FakeResponse(429, headers={"Retry-After": "2"}),
        FakeResponse(200, OK_BODY),
    ])
    assert _request_with_retry(session, URL, params={}) == OK_BODY  # type: ignore[arg-type]
    assert len(session.calls) == 2
    assert sleep_calls == [2.0]


@pytest.mark.parametrize("status", [500, 502, 503])
def test_5xx_then_success(status: int, sleep_calls: List[float]) -> None:
    session = FakeSession([FakeResponse(status), FakeResponse(200, OK_BODY)])
    assert _request_with_retry(session, URL, params={}) == OK_BODY  # type: ignore[arg-type]
    assert len(session.calls) == 2
    assert len(sleep_calls) == 1


def test_connection_error_then_success() -> None:
    session = FakeSession([requests.ConnectionError("reset"), FakeResponse(200, OK_BODY)])
    assert _request_with_retry(session, URL, params={}) == OK_BODY  # type: ignore[arg-type]
    assert len(session.calls) == 2


def test_5xx_exhausts_retries() -> None:
    session = FakeSession([FakeResponse(503)] * 3)
    with pytest.raises(SteamAPIError, match="HTTP 503"):
        _request_with_retry(session, URL, params={}, max_retries=2)  # type: ignore[arg-type]
    assert len(session.calls) == 3


# ---------------------------------------------------------------------------
# 空レスポンス・非JSON
# ---------------------------------------------------------------------------
def test_empty_response_retried_then_success() -> None:
    session = FakeSession([FakeResponse(200, ""), FakeResponse(200, OK_BODY)])
    assert _request_with_retry(session, URL, params={}) == OK_BODY  # type: ignore[arg-type]
    assert len(session.calls) == 2


def test_empty_response_exhausts_retries() -> None:
    session = FakeSession([FakeResponse(200, "   ")] * 3)
    with pytest.raises(SteamAPIError, match="空のレスポンス"):
        _request_with_retry(session, URL, params={}, max_retries=2)  # type: ignore[arg-type]
    assert len(session.calls) == 3


def test_non_json_retried_then_success() -> None:
    session = FakeSession([
        FakeResponse(200, "<html>maintenance</html>", headers={"Content-Type": "text/html"}),
        FakeResponse(200, OK_BODY),
    ])
    assert _request_with_retry(session, URL, params={}) == OK_BODY  # type: ignore[arg-type]
    assert len(session.calls) == 2


def test_non_json_exhausts_retries() -> None:
    session = FakeSession([FakeResponse(200, "<html></html>")] * 2)
    with pytest.raises(SteamAPIError, match="JSON以外"):
        _request_with_retry(session, URL, params={}, max_retries=1)  # type: ignore[arg-type]


def test_json_but_not_object_fails() -> None:
    session = FakeSession([FakeResponse(200, [1, 2, 3])])
    with pytest.raises(SteamAPIError, match="想定外のJSON形式"):
        _request_with_retry(session, URL, params={})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 429以外の4xxは即失敗
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_4xx_fails_immediately(status: int, sleep_calls: List[float]) -> None:
    session = FakeSession([FakeResponse(status)])
    with pytest.raises(SteamAPIError, match=f"HTTP {status}"):
        _request_with_retry(session, URL, params={})  # type: ignore[arg-type]
    assert len(session.calls) == 1
    assert sleep_calls == []


def test_403_with_api_key_suggests_checking_key() -> None:
    session = FakeSession([FakeResponse(403)])
    with pytest.raises(SteamAPIError) as exc_info:
        _request_with_retry(session, URL, params={"key": SECRET})  # type: ignore[arg-type]
    assert "STEAM_API_KEY が正しいか確認" in str(exc_info.value)


# ---------------------------------------------------------------------------
# APIキーの秘匿
# ---------------------------------------------------------------------------
def test_mask_api_key() -> None:
    text = f"error for url: {URL}?input_json=%7B%7D&key={SECRET}&x=1"
    masked = _mask_api_key(text)
    assert SECRET not in masked
    assert "key=***&x=1" in masked
    assert _mask_api_key(f"{URL}?key={SECRET}") == f"{URL}?key=***"


def test_connection_error_message_hides_api_key() -> None:
    leaked_url = f"{URL}?input_json=%7B%7D&key={SECRET}"
    session = FakeSession([
        requests.ConnectionError(f"Max retries exceeded with url: {leaked_url}")
    ] * 2)
    with pytest.raises(SteamAPIError) as exc_info:
        _request_with_retry(session, URL, params={"key": SECRET}, max_retries=1)  # type: ignore[arg-type]
    err = exc_info.value
    assert SECRET not in str(err)
    assert "key=***" in str(err)
    # 元例外を __cause__ / __context__ に残すとトレースバックでキーが漏れる
    assert err.__cause__ is None
    assert err.__suppress_context__ is True


def test_http_error_message_hides_api_key() -> None:
    """requests 由来の HTTPError でも例外文字列中のキーを伏せる."""
    leaked_url = f"{URL}?key={SECRET}"
    session = FakeSession([requests.HTTPError(f"418 Client Error for url: {leaked_url}")] * 2)
    with pytest.raises(SteamAPIError) as exc_info:
        _request_with_retry(session, URL, params={"key": SECRET}, max_retries=1)  # type: ignore[arg-type]
    assert SECRET not in str(exc_info.value)


@pytest.mark.parametrize("status", [403, 429, 500])
def test_status_error_messages_hide_api_key(status: int) -> None:
    session = FakeSession([FakeResponse(status, url=f"{URL}?key={SECRET}")])
    with pytest.raises(SteamAPIError) as exc_info:
        _request_with_retry(session, URL, params={"key": SECRET}, max_retries=0)  # type: ignore[arg-type]
    assert SECRET not in str(exc_info.value)
