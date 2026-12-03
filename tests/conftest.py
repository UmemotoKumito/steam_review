"""テスト共通のフィクスチャとフェイクHTTPオブジェクト.

ネットワークには一切出ず、time.sleep も待たないようにする。
"""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import pytest
import requests

from core import steam_client

ROOT_DIR = Path(__file__).resolve().parent.parent
FIXTURE_DIR = ROOT_DIR / "tests" / "fixtures"


# ---------------------------------------------------------------------------
# フェイクHTTPオブジェクト
# ---------------------------------------------------------------------------
class FakeResponse:
    """requests.Response の必要な部分だけを模したオブジェクト."""

    def __init__(
        self,
        status_code: int = 200,
        body: Union[str, Dict[str, Any], List[Any], None] = None,
        headers: Optional[Dict[str, str]] = None,
        url: str = "https://example.invalid/",
    ) -> None:
        self.status_code = status_code
        if body is None:
            self.text = ""
        elif isinstance(body, str):
            self.text = body
        else:
            self.text = json.dumps(body)
        self.headers = headers or {}
        self.url = url

    def json(self) -> Any:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(
                f"{self.status_code} Error for url: {self.url}", response=self  # type: ignore[arg-type]
            )


ResponseOrError = Union[FakeResponse, Exception]


class FakeSession:
    """session.get の呼び出しを記録し、用意した応答を返すフェイクSession.

    Args:
        responses: 呼び出し順に返す応答（例外を入れると送出する）のリスト。
        handler: (url, params) を受け取って応答を返す関数。responses より優先する。
    """

    def __init__(
        self,
        responses: Optional[List[ResponseOrError]] = None,
        handler: Optional[Callable[[str, Dict[str, Any]], ResponseOrError]] = None,
    ) -> None:
        self._responses = list(responses or [])
        self._handler = handler
        self.calls: List[Dict[str, Any]] = []

    def get(self, url: str, params: Optional[Dict[str, Any]] = None, timeout: float = 0) -> FakeResponse:
        params = params or {}
        self.calls.append({"url": url, "params": params})
        if self._handler is not None:
            result = self._handler(url, params)
        else:
            if not self._responses:
                raise AssertionError("FakeSession: 想定より多くリクエストが送られました")
            result = self._responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None


# ---------------------------------------------------------------------------
# フィクスチャ
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """本物のHTTP通信が発生したら即座に失敗させる."""

    def _blocked(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("テスト中に実ネットワークへアクセスしようとしました")

    monkeypatch.setattr(requests.Session, "request", _blocked)


@pytest.fixture(autouse=True)
def sleep_calls(monkeypatch: pytest.MonkeyPatch) -> List[float]:
    """steam_client 内の time.sleep を記録のみのダミーに置き換え、待ち時間をなくす.

    標準の time モジュール自体（time.sleep）を書き換えるとプロセス全体に効いてしまい、
    Streamlit の AppTest など他スレッドの待機処理が空回りするため、
    steam_client が参照する `time` だけを差し替える。
    """
    calls: List[float] = []
    fake_time = types.SimpleNamespace(sleep=lambda sec: calls.append(sec))
    monkeypatch.setattr(steam_client, "time", fake_time)
    return calls


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """開発者の環境変数 STEAM_API_KEY がテスト結果に影響しないようにする."""
    monkeypatch.delenv("STEAM_API_KEY", raising=False)


@pytest.fixture
def call_counts(monkeypatch: pytest.MonkeyPatch) -> Iterator[Dict[str, int]]:
    """app_live.py の Steam API 呼び出しと書き出し処理をフェイクに置き換え、呼び出し回数を数える.

    レビューは tests/fixtures/get_app_reviews_2246340_recent5.json の5件を返す。
    app_live.py は実行のたびに `from core.xxx import ...` するため、モジュール属性の差し替えが効く。
    """
    import streamlit as st

    from core import export

    with open(FIXTURE_DIR / "get_app_reviews_2246340_recent5.json", encoding="utf-8") as f:
        payload = json.load(f)["response"]
    reviews = [steam_client.normalize_review(r) for r in payload["reviews"]]
    counts = {"fetch_reviews": 0, "fetch_app_details": 0, "build_export_files": 0}

    def fake_fetch_reviews(**kwargs: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        counts["fetch_reviews"] += 1
        return reviews, payload["query_summary"]

    def fake_fetch_app_details(app_id: str, language: str = "japanese") -> Dict[str, Any]:
        counts["fetch_app_details"] += 1
        return {
            "app_id": app_id, "name": "モンスターハンターワイルズ", "header_image": "",
            "short_description": "", "developers": [], "release_date": "不明",
            "store_url": f"https://store.steampowered.com/app/{app_id}/",
            "review_score_desc": "Mostly Negative", "total_reviews": 19985,
            "positive_rate": 31.3,
        }

    real_build = export.build_export_files

    def counting_build(*args: Any, **kwargs: Any) -> Any:
        counts["build_export_files"] += 1
        return real_build(*args, **kwargs)

    monkeypatch.setattr(steam_client, "fetch_reviews", fake_fetch_reviews)
    monkeypatch.setattr(steam_client, "fetch_app_details", fake_fetch_app_details)
    monkeypatch.setattr(export, "build_export_files", counting_build)
    # st.cache_resource（生成済み要約のキーの記録など）も消し、テスト同士が影響しないようにする
    st.cache_data.clear()
    st.cache_resource.clear()
    yield counts
    st.cache_data.clear()
    st.cache_resource.clear()


def run_app(app_id: str = "2246340") -> Any:
    """app_live.py を AppTest で1回実行し、例外がないことを確認して返す."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT_DIR / "app_live.py"), default_timeout=60)
    at.session_state["active_target"] = app_id
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.fixture
def use_fake_session(monkeypatch: pytest.MonkeyPatch) -> Callable[[FakeSession], FakeSession]:
    """steam_client._create_session がフェイクSessionを返すよう差し替える."""

    def _install(session: FakeSession) -> FakeSession:
        monkeypatch.setattr(steam_client, "_create_session", lambda: session)
        return session

    return _install
