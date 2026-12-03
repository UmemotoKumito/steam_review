"""app_live.py の項目別指標の表示テスト（Streamlit AppTest で実際にスクリプトを実行）.

フェイクの Steam API（call_counts フィクスチャ）は tests/conftest.py にある。
フィクスチャの5件では全項目の言及数が30件未満になるため、参考値の表示も確認できる。
"""

from __future__ import annotations

import json
from typing import Dict

from core.aggregator import MIN_RELIABLE_MENTIONS
from tests.conftest import run_app


def _figures(at) -> list:
    return [json.loads(c.proto.spec) for c in at.get("plotly_chart")]


def test_existing_charts_are_kept_and_ci_chart_added(call_counts: Dict[str, int]) -> None:
    at = run_app()
    titles = [f["layout"]["title"]["text"] for f in _figures(at)]
    # 既存の2つ（棒・円）の後に信頼区間グラフ。その後に時系列・セグメントのグラフが続く
    assert titles[:3] == [
        "項目別の言及件数（好評 / 不評）",
        "好評・不評の項目別内訳 (%)",
        "項目別好評率（95%信頼区間）",
    ]


def test_ci_chart_has_error_bars_overall_line_and_pale_reference(call_counts: Dict[str, int]) -> None:
    at = run_app()
    fig = next(f for f in _figures(at) if f["layout"]["title"]["text"].startswith("項目別好評率"))
    bar = fig["data"][0]
    assert bar["error_y"]["symmetric"] is False
    assert len(bar["error_y"]["array"]) == len(bar["x"]) > 0
    # 全体好評率の横線（フィクスチャの5件は全件好評 = 100%）
    shapes = fig["layout"]["shapes"]
    assert any(s["y0"] == 100.0 and s["y1"] == 100.0 for s in shapes)
    # 5件しかないので全項目が参考値 → 全バーが薄い色で、項目名に ※
    assert all(label.endswith("※") for label in bar["x"])
    assert all(c.startswith("rgba(46, 134, 193, 0.3") for c in bar["marker"]["color"])


def test_reference_note_and_metric_guide(call_counts: Dict[str, int]) -> None:
    at = run_app()
    captions = " ".join(c.value for c in at.caption)
    assert "参考値" in captions and f"{MIN_RELIABLE_MENTIONS} 件未満" in captions
    assert any(e.label == "📖 指標の見方" for e in at.expander)
    guide = " ".join(m.value for m in at.markdown if "Wilsonスコア区間" in m.value)
    assert "全体好評率との差" in guide and "不評レビュー中の言及率" in guide


def test_coverage_metrics(call_counts: Dict[str, int]) -> None:
    at = run_app()
    metrics = {m.label: m for m in at.metric}
    assert metrics["全体好評率（比較の基準）"].value == "100.0%"  # フィクスチャ5件は全件好評
    uncovered = metrics["どの項目にも分類されなかったレビュー"]
    assert uncovered.value.endswith("件")
    # キーワード方式は文単位の値なし
    assert metrics["どの項目にも分類されなかった文"].value == "-"


def test_negative_driver_table_sorted_by_ratio(call_counts: Dict[str, int]) -> None:
    at = run_app()
    tables = [d.value for d in at.dataframe if "比（不評÷好評）" in getattr(d.value, "columns", [])]
    assert tables, "不評要因の表が表示されていない"
    ratios = tables[0]["比（不評÷好評）"].dropna().tolist()
    assert ratios == sorted(ratios, reverse=True)
