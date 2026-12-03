"""時系列・セグメント比較・絞り込みの画面テスト（Streamlit AppTest で実際にスクリプトを実行）.

フェイクの Steam API（call_counts フィクスチャ）は tests/conftest.py にある。
フィクスチャの5件は、2026年11月の数日に投稿された日本語レビュー。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest

from core import export
from core.segments import PURCHASE_STEAM
from tests.conftest import run_app


def _figures(at) -> List[Dict[str, Any]]:
    return [json.loads(c.proto.spec) for c in at.get("plotly_chart")]


def _titles(at) -> List[str]:
    return [f["layout"]["title"]["text"] for f in _figures(at)]


@pytest.fixture
def exported(monkeypatch: pytest.MonkeyPatch, call_counts: Dict[str, int]) -> List[Any]:
    """書き出しに渡されたメタデータを記録する（call_counts の差し替えの上からさらに包む）."""
    calls: List[Any] = []
    inner = export.build_export_files

    def recording(reviews_df, summary_df, metadata, basename):
        calls.append(metadata)
        return inner(reviews_df, summary_df, metadata, basename)

    monkeypatch.setattr(export, "build_export_files", recording)
    return calls


def test_timeseries_and_segment_sections_are_shown(call_counts: Dict[str, int]) -> None:
    at = run_app()
    titles = _titles(at)
    assert "全体（レビュー数・好評率）の推移（週ごと）" in titles
    assert "セグメント別の好評率（項目別）" in titles
    assert any(t.startswith("セグメント別の言及率") for t in titles)

    ts = next(f for f in _figures(at) if "推移" in f["layout"]["title"]["text"])
    assert [d["type"] for d in ts["data"]] == ["bar", "scatter"]          # 件数は棒、好評率は線
    assert ts["data"][1]["yaxis"] == "y2"                                  # 好評率は右軸
    assert any("取得データの始点" in a["text"] for a in ts["layout"]["annotations"])

    # 前後比較の表（全体の行 + 6項目）
    table = next(d.value for d in at.dataframe if "差（後−前, pt）" in d.value.columns)
    assert len(table) == 7 and table["評価項目"].iloc[0].startswith("全体")


def test_filter_changes_do_not_refetch(call_counts: Dict[str, int]) -> None:
    at = run_app()
    assert call_counts["fetch_reviews"] == 1
    metric = lambda: {m.label: m.value for m in at.metric}["分析対象レビュー数"]  # noqa: E731
    assert metric() == "5 件"

    # 購入形態で絞り込む（フィクスチャ5件はすべて Steam 購入）
    at.multiselect(key="filter_purchase").set_value([PURCHASE_STEAM])
    at.run()
    assert not at.exception
    assert metric() == "5 件"

    # プレイ時間で絞り込む（区切りを変えて、短時間の区分だけにする）
    at.text_input(key="filter_playtime_bins").input("100")
    at.run()
    at.multiselect(key="filter_playtime_100").set_value(["100時間未満"])
    at.run()
    assert not at.exception
    analyzed = int(metric().split()[0])
    assert 0 < analyzed < 5
    assert any("絞り込み中" in c.value for c in at.caption)

    # 粒度・表示対象（fragment 内の操作）
    at.radio(key="ts_freq").set_value("D")
    at.run()
    at.selectbox(key="ts_target").set_value("performance")
    at.run()
    assert not at.exception
    assert "動作性能・バグの推移（日ごと）" in _titles(at)

    # 何度操作しても API の再取得は走らない
    assert call_counts["fetch_reviews"] == 1
    assert call_counts["fetch_app_details"] == 1


def test_filter_conditions_are_recorded_in_export_metadata(exported: List[Any]) -> None:
    at = run_app()
    assert exported[-1].filters["purchase_categories"] is None             # 絞り込みなし
    assert exported[-1].analyzed_count == exported[-1].fetched_count == 5

    at.text_input(key="filter_playtime_bins").input("100")
    at.run()
    at.multiselect(key="filter_playtime_100").set_value(["100時間未満"])
    at.run()
    meta = exported[-1]
    assert meta.filters["playtime_segments"] == ["100時間未満"]
    assert meta.filters["playtime_bins_hours"] == [100.0]
    assert meta.fetched_count == 5 and meta.analyzed_count < 5
    assert meta.schema_version == "2"


def test_filter_with_no_match_shows_warning(call_counts: Dict[str, int]) -> None:
    at = run_app()
    at.multiselect(key="filter_purchase").set_value([])
    at.run()
    assert not at.exception
    assert any("絞り込み条件に合うレビューがありません" in w.value for w in at.warning)
    assert call_counts["fetch_reviews"] == 1


def test_segment_kind_switch(call_counts: Dict[str, int]) -> None:
    at = run_app()
    options = at.radio(key="segment_kind").options
    assert "プレイ時間" in options and "購入形態" in options
    at.radio(key="segment_kind").set_value("purchase")
    at.run()
    assert not at.exception
    # フィクスチャはすべて Steam 購入なので、比較できない旨を出す
    assert any("1種類しかない" in i.value for i in at.info)
