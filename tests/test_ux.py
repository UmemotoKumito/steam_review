"""使い勝手まわりのテスト.

- core/memory_cache.py（期限付きキャッシュ）
- core/steam_client.search_store（ゲーム名検索）と fetch_reviews の進捗通知
- メインページ: ゲーム名検索 → 候補選択、URL共有（?app_id=）、取得中の進捗表示、キャッシュ時の即時表示
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable, Dict, List

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from core import steam_client
from core.memory_cache import TTLCache
from core.steam_client import STEAM_STORE_SEARCH_URL, fetch_reviews, normalize_review, search_store
from tests.conftest import FIXTURE_DIR, ROOT_DIR, FakeResponse, FakeSession


# ---------------------------------------------------------------------------
# 期限付きキャッシュ
# ---------------------------------------------------------------------------
class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_ttl_cache_expires() -> None:
    clock = FakeClock()
    cache: TTLCache[str] = TTLCache(ttl_sec=10, clock=clock)
    cache.put("a", "x")
    assert cache.get("a") == "x" and "a" in cache
    clock.now = 10.5
    assert cache.get("a") is None and len(cache) == 0


def test_ttl_cache_evicts_least_recently_used() -> None:
    cache: TTLCache[int] = TTLCache(max_entries=2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.get("a")                 # a を最近使った
    cache.put("c", 3)              # b が捨てられる
    assert cache.get("b") is None and cache.get("a") == 1 and cache.get("c") == 3


def test_get_or_compute_runs_once_for_concurrent_callers() -> None:
    cache: TTLCache[int] = TTLCache()
    calls: List[int] = []
    gate = threading.Event()

    def compute() -> int:
        calls.append(1)
        gate.wait(1)
        return 42

    results: List[int] = []
    threads = [threading.Thread(target=lambda: results.append(cache.get_or_compute("k", compute))) for _ in range(4)]
    for t in threads:
        t.start()
    time.sleep(0.05)
    gate.set()
    for t in threads:
        t.join()
    assert results == [42] * 4 and len(calls) == 1


def test_get_or_compute_does_not_cache_failures() -> None:
    cache: TTLCache[int] = TTLCache()

    def boom() -> int:
        raise RuntimeError("fail")

    with pytest.raises(RuntimeError):
        cache.get_or_compute("k", boom)
    assert cache.get_or_compute("k", lambda: 7) == 7
    cache.clear()
    assert cache.get("k") is None


# ---------------------------------------------------------------------------
# ゲーム名検索・進捗通知
# ---------------------------------------------------------------------------
SEARCH_BODY = {
    "total": 4,
    "items": [
        {"type": "app", "id": 2246340, "name": "モンスターハンターワイルズ", "tiny_image": "https://img/1.jpg",
         "price": {"currency": "JPY", "initial": 499000, "final": 499000}},
        {"type": "sub", "id": 999, "name": "パッケージ"},                    # ゲーム本体ではない
        {"type": "app", "id": 582010, "name": "モンスターハンター：ワールド", "tiny_image": "https://img/2.jpg"},
        {"type": "app", "id": 1446780, "name": "MONSTER HUNTER RISE",
         "price": {"currency": "USD", "initial": 3999, "final": 1999}},
    ],
}


def test_search_store(use_fake_session: Callable[[FakeSession], FakeSession]) -> None:
    session = use_fake_session(FakeSession([FakeResponse(200, SEARCH_BODY)]))
    results = search_store("モンスターハンター")
    assert session.calls[0]["url"] == STEAM_STORE_SEARCH_URL
    assert session.calls[0]["params"] == {"term": "モンスターハンター", "l": "japanese", "cc": "JP"}
    assert [r["app_id"] for r in results] == ["2246340", "582010", "1446780"]
    first = results[0]
    assert first["name"] == "モンスターハンターワイルズ"
    assert first["price"] == "4,990 JPY"
    assert first["header_image"].endswith("/2246340/header.jpg")
    assert results[1]["price"] == "無料 / 価格情報なし"
    assert results[2]["price"] == "19.99 USD"


def test_search_store_limit_and_empty(use_fake_session: Callable[[FakeSession], FakeSession]) -> None:
    session = use_fake_session(FakeSession([FakeResponse(200, SEARCH_BODY), FakeResponse(200, {"total": 0, "items": []})]))
    assert len(search_store("Monster Hunter", limit=2)) == 2
    assert search_store("zzzz") == []
    assert search_store("   ") == [] and len(session.calls) == 2   # 空の検索語はリクエストしない


def test_search_store_uses_retry(use_fake_session: Callable[[FakeSession], FakeSession]) -> None:
    session = use_fake_session(FakeSession([FakeResponse(503), FakeResponse(200, SEARCH_BODY)]))
    assert len(search_store("Monster Hunter")) == 3
    assert len(session.calls) == 2                                  # _request_with_retry 経由で再試行


def test_fetch_reviews_reports_progress_per_page(use_fake_session: Callable[[FakeSession], FakeSession]) -> None:
    def page(start: int, cursor: str) -> FakeResponse:
        reviews = [{"recommendationid": str(i), "review": "x", "voted_up": True} for i in range(start, start + 100)]
        return FakeResponse(200, {"response": {"reviews": reviews, "cursor": cursor}})

    use_fake_session(FakeSession([page(0, "c1"), page(100, "c2"), page(200, "c3")]))
    progress: List[tuple] = []
    partial_sizes: List[int] = []
    reviews, _ = fetch_reviews("1", max_reviews=300, progress_callback=lambda a, b: progress.append((a, b)),
                               partial_callback=lambda rs: partial_sizes.append(len(rs)))
    assert len(reviews) == 300
    assert progress == [(100, 300), (200, 300), (300, 300)]        # 100件ごと
    assert partial_sizes == [100, 200, 300]


# ---------------------------------------------------------------------------
# メインページ
# ---------------------------------------------------------------------------
@pytest.fixture
def fake_backend(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    """検索・取得をフェイクにする。取得は3ページに分けて進捗・途中結果を通知する."""
    with open(FIXTURE_DIR / "get_app_reviews_2246340_recent5.json", encoding="utf-8") as f:
        payload = json.load(f)["response"]
    base = [normalize_review(r) for r in payload["reviews"]]
    state: Dict[str, Any] = {"fetch": 0, "search": 0, "partials": [], "progress": []}

    def fake_fetch_reviews(app_id: str, max_reviews: int = 1500, progress_callback=None, partial_callback=None, **kw):
        state["fetch"] += 1
        reviews = [dict(r, recommendationid=f"{app_id}-{i}-{r['recommendationid']}") for i in range(3) for r in base]
        for n in (5, 10, 15):
            if progress_callback:
                progress_callback(n, max_reviews)
                state["progress"].append(n)
            if partial_callback:
                partial_callback(reviews[:n])
                state["partials"].append(n)
        return reviews, payload["query_summary"]

    def fake_search(term: str, **kw) -> List[Dict[str, Any]]:
        state["search"] += 1
        if term == "zzzz":
            return []
        return [
            {"app_id": "2246340", "name": "モンスターハンターワイルズ", "image": "", "price": "4,990 JPY",
             "header_image": "https://example.invalid/2246340/header.jpg"},
            {"app_id": "582010", "name": "モンスターハンター：ワールド", "image": "", "price": "2,990 JPY",
             "header_image": "https://example.invalid/582010/header.jpg"},
        ]

    def fake_details(app_id: str, language: str = "japanese") -> Dict[str, Any]:
        return {"app_id": app_id, "name": {"2246340": "モンスターハンターワイルズ", "582010": "モンスターハンター：ワールド"}.get(app_id, "x"),
                "header_image": "", "short_description": "", "developers": [], "release_date": "-",
                "store_url": "", "review_score_desc": "Mixed", "total_reviews": 1, "positive_rate": 50.0}

    monkeypatch.setattr(steam_client, "fetch_reviews", fake_fetch_reviews)
    monkeypatch.setattr(steam_client, "search_store", fake_search)
    monkeypatch.setattr(steam_client, "fetch_app_details", fake_details)
    st.cache_data.clear()
    st.cache_resource.clear()
    yield state
    st.cache_data.clear()
    st.cache_resource.clear()


def _app() -> AppTest:
    return AppTest.from_file(str(ROOT_DIR / "app_live.py"), default_timeout=60)


def _submit(at: AppTest, text: str) -> None:
    at.text_input(key="main_input").input(text)
    next(b for b in at.button if b.label == "分析する").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_search_by_game_name_and_select(fake_backend: Dict[str, Any]) -> None:
    at = _app()
    at.run()
    _submit(at, "モンスターハンター")
    assert fake_backend["search"] == 1 and fake_backend["fetch"] == 0   # 候補を出すだけで取得しない
    assert any("「モンスターハンター」の検索結果" in m.value for m in at.markdown)
    assert len(at.get("image")) >= 2                                    # ヘッダー画像
    buttons = [b for b in at.button if b.label == "このゲームを分析"]
    assert len(buttons) == 2

    next(b for b in at.button if b.key == "select_game_582010").click()
    at.run()
    assert not at.exception
    assert fake_backend["fetch"] == 1
    assert any("モンスターハンター：ワールド (AppID: 582010)" in s.value for s in at.subheader)
    assert at.query_params["app_id"] == "582010"                      # URLで共有できる
    assert at.text_input(key="main_input").value.endswith("/app/582010/")


def test_search_with_english_name_and_no_result(fake_backend: Dict[str, Any]) -> None:
    at = _app()
    at.run()
    _submit(at, "Monster Hunter")
    assert len([b for b in at.button if b.label == "このゲームを分析"]) == 2
    _submit(at, "zzzz")
    assert any("一致するゲームが見つかりませんでした" in w.value for w in at.warning)


def test_open_shared_url(fake_backend: Dict[str, Any]) -> None:
    at = _app()
    at.query_params["app_id"] = "2246340"
    at.query_params["lang"] = "english"
    at.query_params["max"] = "500"
    at.run()
    assert not at.exception
    assert any("(AppID: 2246340)" in s.value for s in at.subheader)
    assert at.selectbox(key="sidebar_language").value == "英語のみ (english)"
    assert at.slider(key="sidebar_max_reviews").value == 500


def test_progress_is_shown_while_fetching_and_cache_is_instant(fake_backend: Dict[str, Any]) -> None:
    at = _app()
    at.session_state["active_target"] = "2246340"
    at.run()
    assert not at.exception
    # 取得中: ページごとに進捗バーと暫定グラフのコールバックが呼ばれ（描き直しの間引きはアプリ側）、最後に完了表示
    assert fake_backend["progress"] == [5, 10, 15] and fake_backend["partials"] == [5, 10, 15]
    progress = at.get("progress")
    assert progress and "15 件を取得しました" in progress[-1].proto.text
    assert any(s.label.startswith("取得完了") for s in at.status)

    # 2回目（キャッシュあり）: 取得も進捗表示もなく、すぐに表示する
    at2 = _app()
    at2.session_state["active_target"] = "2246340"
    started = time.time()
    at2.run()
    assert not at2.exception
    assert fake_backend["fetch"] == 1
    assert not at2.get("progress") and not at2.status
    assert time.time() - started < 10


def test_pickup_limit_change_does_not_refetch(fake_backend: Dict[str, Any]) -> None:
    at = _app()
    at.session_state["active_target"] = "2246340"
    at.run()
    at.selectbox(key="pickup_limit").set_value(10)
    at.run()
    at.radio(key="pickup_sort").set_value("新しい順")
    at.run()
    assert not at.exception
    assert fake_backend["fetch"] == 1
    assert any("上位10件・新しい順" in m.value for m in at.markdown)
