"""core/compare.py（並列実行・比較表）と比較ページのテスト."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from core import steam_client
from core.aggregator import aggregate
from core.compare import (
    MAX_PARALLEL_TITLES,
    TitleAnalysis,
    build_aspect_table,
    build_overview_table,
    comparison_caveats,
    parse_title_inputs,
    run_parallel,
    unique_labels,
)
from core.keyword_classifier import ASPECT_DEFINITIONS, classify_reviews
from core.steam_client import SteamAPIError, extract_app_id, normalize_review
from tests.conftest import FIXTURE_DIR, ROOT_DIR


# ---------------------------------------------------------------------------
# 並列実行
# ---------------------------------------------------------------------------
def test_run_parallel_limits_concurrency_and_keeps_order() -> None:
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    def work(x: int) -> int:
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        time.sleep(0.05)
        with lock:
            state["active"] -= 1
        return x * 10

    outcomes = run_parallel(list(range(8)), work, max_workers=10)   # 10 を指定しても上限は3
    assert [o.value for o in outcomes] == [x * 10 for x in range(8)]   # 入力順を保つ
    assert state["peak"] <= MAX_PARALLEL_TITLES
    assert state["peak"] >= 2                                          # 実際に並列で動いている


def test_run_parallel_isolates_failures() -> None:
    done: List[Any] = []

    def work(x: str) -> str:
        if x == "bad":
            raise SteamAPIError("取得失敗")
        return x.upper()

    outcomes = run_parallel(["a", "bad", "c"], work, max_workers=2, on_done=done.append)
    assert [o.ok for o in outcomes] == [True, False, True]
    assert outcomes[0].value == "A" and outcomes[2].value == "C"
    assert isinstance(outcomes[1].error, SteamAPIError)
    assert len(done) == 3                                              # 失敗も進捗に通知する


def test_run_parallel_empty() -> None:
    assert run_parallel([], lambda x: x) == []


def test_parse_title_inputs() -> None:
    text = (
        "https://store.steampowered.com/app/2246340/Monster_Hunter_Wilds/\n"
        "582010, 2246340\n"
        "\n"
        "not a url\n"
    )
    ids, invalid, dup = parse_title_inputs(text, extract_app_id)
    assert ids == ["2246340", "582010"]
    assert invalid == ["not a url"]
    assert dup == ["2246340"]


# ---------------------------------------------------------------------------
# 比較表
# ---------------------------------------------------------------------------
def _title(app_id: str, name: str, reviews: List[Dict[str, Any]]) -> TitleAnalysis:
    mentions, _ = classify_reviews(reviews, ASPECT_DEFINITIONS)
    agg = aggregate(pd.DataFrame(reviews), mentions, ASPECT_DEFINITIONS)
    return TitleAnalysis(app_id=app_id, name=name, language="japanese", aggregation=agg, reviews=reviews)


def _reviews(n: int, start_ts: int, step: int, up_every: int = 2) -> List[Dict[str, Any]]:
    return [
        normalize_review({"recommendationid": f"{start_ts}-{i}", "review": "fpsが低い" if i % 3 == 0 else "楽しい",
                          "voted_up": i % up_every == 0, "timestamp_created": start_ts + i * step})
        for i in range(n)
    ]


def test_overview_and_aspect_tables() -> None:
    day = 86400
    a = _title("1", "新作", _reviews(10, 1_780_000_000, day))           # 10日間
    b = _title("2", "旧作", _reviews(4, 1_600_000_000, 30 * day, 4))   # 約3か月
    overview = build_overview_table([a, b]).set_index("app_id")
    assert overview.loc["1", "fetched_count"] == 10 and overview.loc["2", "fetched_count"] == 4
    assert overview.loc["1", "positive_rate"] == 50.0 and overview.loc["2", "positive_rate"] == 25.0
    assert overview.loc["1", "ci_lower"] < 50.0 < overview.loc["1", "ci_upper"]
    assert overview.loc["1", "period_days"] == 10
    assert overview.loc["2", "period_days"] == 91

    aspects = build_aspect_table([a, b])
    assert len(aspects) == 2 * len(ASPECT_DEFINITIONS)
    assert set(aspects["title"]) == {"新作", "旧作"}
    assert {"diff_from_overall", "ci_lower", "is_reference", "overall_positive_rate"} <= set(aspects.columns)

    notes = comparison_caveats(build_overview_table([a, b]))
    assert any("取得件数がタイトルごとに異なります" in n for n in notes)
    assert any("取得期間の長さが大きく異なります" in n for n in notes)


def test_unique_labels_for_same_name() -> None:
    a = _title("1", "Game", _reviews(2, 1_780_000_000, 60))
    b = _title("2", "Game", _reviews(2, 1_780_000_000, 60))
    c = _title("3", "Other", _reviews(2, 1_780_000_000, 60))
    assert unique_labels([a, b, c]) == ["Game（1）", "Game（2）", "Other"]


# ---------------------------------------------------------------------------
# 比較ページ（AppTest）
# ---------------------------------------------------------------------------
@pytest.fixture
def fake_titles(monkeypatch: pytest.MonkeyPatch) -> Dict[str, int]:
    """2246340・582010 は取得でき、999 は API エラー、123 はレビュー0件になるフェイク."""
    with open(FIXTURE_DIR / "get_app_reviews_2246340_recent5.json", encoding="utf-8") as f:
        payload = json.load(f)["response"]
    base = [normalize_review(r) for r in payload["reviews"]]
    calls: Dict[str, int] = {}
    lock = threading.Lock()

    def fake_fetch_reviews(app_id: str, **kwargs: Any):
        with lock:
            calls[app_id] = calls.get(app_id, 0) + 1
        if app_id == "999":
            raise SteamAPIError("Steam APIがエラーを返しました (HTTP 500)")
        if app_id == "123":
            return [], {}
        # タイトルごとに別のレビューIDにする
        return [dict(r, recommendationid=f"{app_id}-{r['recommendationid']}") for r in base], {"total_reviews": 100}

    def fake_fetch_app_details(app_id: str, language: str = "japanese") -> Dict[str, Any]:
        return {"name": {"2246340": "モンスターハンターワイルズ", "582010": "モンスターハンター：ワールド"}.get(
            app_id, f"Steam App {app_id}")}

    monkeypatch.setattr(steam_client, "fetch_reviews", fake_fetch_reviews)
    monkeypatch.setattr(steam_client, "fetch_app_details", fake_fetch_app_details)
    # 取得結果のキャッシュは st.cache_resource 上にあるので、両方消す
    st.cache_data.clear()
    st.cache_resource.clear()
    yield calls
    st.cache_data.clear()
    st.cache_resource.clear()


def _compare_page(text: str) -> AppTest:
    at = AppTest.from_file(str(ROOT_DIR / "pages" / "compare.py"), default_timeout=60)
    at.run()
    at.text_area(key="compare_input").input(text)
    next(b for b in at.button if b.label == "比較する").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_compare_page_two_titles(fake_titles: Dict[str, int]) -> None:
    at = _compare_page("2246340\n582010")
    overview = next(d.value for d in at.dataframe if "全体好評率 (%)" in d.value.columns)
    assert overview["タイトル"].tolist() == ["モンスターハンターワイルズ", "モンスターハンター：ワールド"]
    figs = [json.loads(c.proto.spec) for c in at.get("plotly_chart")]
    bar = next(f for f in figs if f["layout"]["title"]["text"].startswith("項目別好評率の比較"))
    assert bar["layout"]["barmode"] == "group" and len(bar["data"]) == 2
    assert all("error_y" in t for t in bar["data"])
    heat = next(f for f in figs if f["layout"]["title"]["text"].startswith("項目別「全体好評率との差」"))
    assert heat["data"][0]["type"] == "heatmap"
    assert any("比較するときの注意" in w.value for w in at.warning)
    assert [b.proto.label for b in at.get("download_button")] == [
        "📦 一式（ZIP・メタデータ付き）", "全体の比較（CSV）", "項目別の比較（CSV）"]
    assert fake_titles == {"2246340": 1, "582010": 1}


def test_compare_page_continues_when_some_titles_fail(fake_titles: Dict[str, int]) -> None:
    at = _compare_page("2246340\n999\n582010\n123\nnot-a-url")
    warnings = " ".join(w.value for w in at.warning)
    assert "「not-a-url」からAppIDを読み取れなかった" in warnings
    assert "AppID 999 は取得できなかった" in warnings and "HTTP 500" in warnings
    assert "AppID 123 は取得できなかった" in warnings and "レビューが見つかりませんでした" in warnings
    overview = next(d.value for d in at.dataframe if "全体好評率 (%)" in d.value.columns)
    assert overview["AppID"].tolist() == ["2246340", "582010"]           # 成功した2本で比較を続ける


def test_compare_page_validates_title_count(fake_titles: Dict[str, int]) -> None:
    at = _compare_page("2246340")
    assert any("2本以上" in e.value for e in at.error)
    at = _compare_page("\n".join(str(i) for i in range(1, 7)))
    assert any("5本まで" in e.value for e in at.error)
    assert fake_titles == {}                                             # 本数が不正なら取得しない


def test_compare_rerun_does_not_refetch(fake_titles: Dict[str, int]) -> None:
    at = _compare_page("2246340\n582010")
    at.run()
    at.run()
    assert fake_titles == {"2246340": 1, "582010": 1}
