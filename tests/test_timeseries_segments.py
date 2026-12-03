"""時系列・前後比較（core/aggregator.py）とセグメント・フィルタ（core/segments.py）のテスト."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import pytest

from core.aggregator import (
    OVERALL_ROW_ID,
    aggregate_timeseries,
    compare_before_after,
    period_starts,
    to_jst_dates,
)
from core.dataset import JST
from core.segments import (
    PLAYTIME_SOURCE_AT_REVIEW,
    PLAYTIME_SOURCE_FOREVER,
    PURCHASE_FREE,
    PURCHASE_OTHER,
    PURCHASE_STEAM,
    ReviewFilter,
    apply_filter,
    assign_playtime_segments,
    assign_purchase_category,
    available_segments,
    boolean_segment,
    parse_playtime_bins,
    playtime_hours,
    playtime_labels,
    segment_comparison,
)

ASPECTS = [{"id": "a", "name": "項目A"}, {"id": "b", "name": "項目B"}]


def ts_jst(y: int, m: int, d: int, h: int = 12, mi: int = 0) -> int:
    """日本時間の日時 → UNIX秒."""
    return int(datetime(y, m, d, h, mi, tzinfo=JST).timestamp())


def ts_utc(y: int, m: int, d: int, h: int, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=timezone.utc).timestamp())


def make_reviews(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """rid, up, ts と任意の属性列からレビュー表を作る."""
    df = pd.DataFrame(rows)
    return df.rename(columns={"rid": "recommendationid", "up": "voted_up", "ts": "timestamp_created"})


def norm(values) -> list:
    """pandas の欠損（NaN / None）を None にそろえたリストにする."""
    return [None if pd.isna(v) else v for v in values]


def mentions_of(pairs) -> pd.DataFrame:
    return pd.DataFrame(pairs, columns=["recommendationid", "aspect_id"])


# ---------------------------------------------------------------------------
# 日付・期間
# ---------------------------------------------------------------------------
def test_jst_date_boundary() -> None:
    dates = to_jst_dates(pd.Series([
        ts_utc(2025, 12, 31, 14, 59),   # JST 2025-12-31 23:59
        ts_utc(2025, 12, 31, 15, 0),    # JST 2026-01-01 00:00
        ts_utc(2025, 12, 31, 15, 30),   # JST 2026-01-01 00:30
        0, None,
    ]))
    assert dates.tolist() == [date(2025, 12, 31), date(2026, 1, 1), date(2026, 1, 1), None, None]


def test_period_starts() -> None:
    dates = pd.Series([date(2026, 1, 1), date(2026, 1, 4), date(2026, 1, 5), date(2026, 2, 28)])
    weeks = period_starts(dates, "W").dt.date.tolist()
    # 2026-01-01(木)・01-04(日) → 2025-12-29(月)、01-05(月) → 01-05
    assert weeks == [date(2025, 12, 29), date(2025, 12, 29), date(2026, 1, 5), date(2026, 2, 23)]
    months = period_starts(dates, "M").dt.date.tolist()
    assert months == [date(2026, 1, 1), date(2026, 1, 1), date(2026, 1, 1), date(2026, 2, 1)]
    with pytest.raises(ValueError):
        period_starts(dates, "Y")


# ---------------------------------------------------------------------------
# 時系列
# ---------------------------------------------------------------------------
def _ts_reviews() -> pd.DataFrame:
    # 1/1 に3件（うち UTC では 12/31 の1件を含む）、1/2 は0件、1/3 に2件
    return make_reviews([
        {"rid": "1", "up": True, "ts": ts_utc(2025, 12, 31, 15, 30)},  # JST 1/1 00:30
        {"rid": "2", "up": True, "ts": ts_jst(2026, 1, 1, 12)},
        {"rid": "3", "up": False, "ts": ts_jst(2026, 1, 1, 23, 59)},
        {"rid": "4", "up": False, "ts": ts_jst(2026, 1, 3, 0, 0)},
        {"rid": "5", "up": True, "ts": ts_jst(2026, 1, 3, 9)},
    ])


def test_timeseries_daily_with_empty_period() -> None:
    mentions = mentions_of([("1", "a"), ("3", "a"), ("4", "b"), ("5", "a")])
    result = aggregate_timeseries(_ts_reviews(), mentions, ASPECTS, freq="D", min_reliable=1)
    overall = result.overall
    assert overall["period_start"].dt.date.tolist() == [date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 3)]
    assert overall["review_count"].tolist() == [3, 0, 2]          # 空の期間も0件の行で残る
    assert overall["positive"].tolist() == [2, 0, 1]
    assert overall["positive_rate"].tolist()[0] == pytest.approx(66.7)
    assert pd.isna(overall["positive_rate"].tolist()[1])          # 0件の期間は好評率なし
    assert overall["positive_rate"].tolist()[2] == 50.0

    a = result.by_aspect[result.by_aspect["aspect_id"] == "a"]
    assert a["total"].tolist() == [2, 0, 1]
    assert a["positive"].tolist() == [1, 0, 1]
    b = result.by_aspect[result.by_aspect["aspect_id"] == "b"]
    assert b["total"].tolist() == [0, 0, 1]


def test_timeseries_hides_rate_below_threshold() -> None:
    result = aggregate_timeseries(_ts_reviews(), mentions_of([]), ASPECTS, freq="D", min_reliable=3)
    assert result.overall["positive_rate"].tolist()[0] == pytest.approx(66.7)   # 3件
    assert pd.isna(result.overall["positive_rate"].tolist()[2])                 # 2件 < 3
    assert result.overall["is_reference"].tolist() == [False, True, True]
    # 既定（30件）ではどの期間も出さない
    default = aggregate_timeseries(_ts_reviews(), mentions_of([]), ASPECTS, freq="D")
    assert all(pd.isna(v) for v in default.overall["positive_rate"])


def test_timeseries_weekly_and_monthly() -> None:
    weekly = aggregate_timeseries(_ts_reviews(), mentions_of([]), ASPECTS, freq="W", min_reliable=1)
    assert weekly.overall["period_start"].dt.date.tolist() == [date(2025, 12, 29)]
    assert weekly.overall["review_count"].tolist() == [5]
    monthly = aggregate_timeseries(_ts_reviews(), mentions_of([]), ASPECTS, freq="M", min_reliable=1)
    # UTC では 12/31 のレビューも、日本時間では 1月に入る
    assert monthly.overall["period_start"].dt.date.tolist() == [date(2026, 1, 1)]


def test_timeseries_fills_empty_weeks() -> None:
    reviews = make_reviews([
        {"rid": "1", "up": True, "ts": ts_jst(2026, 1, 5)},
        {"rid": "2", "up": True, "ts": ts_jst(2026, 1, 26)},
    ])
    result = aggregate_timeseries(reviews, mentions_of([]), ASPECTS, freq="W", min_reliable=1)
    assert result.overall["period_start"].dt.date.tolist() == [
        date(2026, 1, 5), date(2026, 1, 12), date(2026, 1, 19), date(2026, 1, 26)]
    assert result.overall["review_count"].tolist() == [1, 0, 0, 1]
    assert len(result.by_aspect) == 4 * len(ASPECTS)


def test_timeseries_empty_input() -> None:
    empty = make_reviews([]).reindex(columns=["recommendationid", "voted_up", "timestamp_created"])
    result = aggregate_timeseries(empty, mentions_of([]), ASPECTS)
    assert result.overall.empty and result.by_aspect.empty


# ---------------------------------------------------------------------------
# 前後比較
# ---------------------------------------------------------------------------
def _before_after_reviews() -> pd.DataFrame:
    rows = []
    # 前（1/1〜1/14）: 4件中1件好評、すべて項目a
    for i, up in enumerate([True, False, False, False]):
        rows.append({"rid": f"b{i}", "up": up, "ts": ts_jst(2026, 1, 10 + i)})
    # 後（1/15〜1/28）: 4件中3件好評。配信日当日 1/15 0:00 の1件を含む
    rows.append({"rid": "a0", "up": True, "ts": ts_jst(2026, 1, 15, 0, 0)})
    for i, up in enumerate([True, True, False]):
        rows.append({"rid": f"a{i + 1}", "up": up, "ts": ts_jst(2026, 1, 20 + i)})
    # 範囲外（1/29）
    rows.append({"rid": "late", "up": False, "ts": ts_jst(2026, 1, 29)})
    return make_reviews(rows)


def test_compare_before_after() -> None:
    reviews = _before_after_reviews()
    mentions = mentions_of([(r, "a") for r in reviews["recommendationid"]])
    res = compare_before_after(reviews, mentions, ASPECTS, pivot=date(2026, 1, 15), window_days=14, min_reliable=4)
    assert (res.before_start, res.before_end) == (date(2026, 1, 1), date(2026, 1, 14))
    assert (res.after_start, res.after_end) == (date(2026, 1, 15), date(2026, 1, 28))

    table = res.table.set_index("id")
    overall = table.loc[OVERALL_ROW_ID]
    assert (overall["before_total"], overall["before_positive"]) == (4, 1)
    assert (overall["after_total"], overall["after_positive"]) == (4, 3)   # 1/15 0:00 は「後」、1/29 は範囲外
    assert (overall["before_rate"], overall["after_rate"], overall["diff"]) == (25.0, 75.0, 50.0)
    assert overall["before_ci_lower"] < 25.0 < overall["before_ci_upper"]
    assert bool(overall["is_reference"]) is False

    a = table.loc["a"]
    assert (a["before_total"], a["after_total"], a["diff"]) == (4, 4, 50.0)
    b = table.loc["b"]                                     # 言及0件
    assert pd.isna(b["before_rate"]) and pd.isna(b["after_rate"]) and pd.isna(b["diff"])
    assert bool(b["is_reference"]) is True


def test_compare_before_after_truncation_flags() -> None:
    reviews = _before_after_reviews()
    # 取得データの最古は 1/10 → 前の期間（1/1〜）は一部しか取得できていない
    res = compare_before_after(reviews, mentions_of([]), ASPECTS, pivot=date(2026, 1, 15), window_days=14)
    assert res.data_start == date(2026, 1, 10)
    assert res.before_truncated is True
    assert res.after_truncated is False                     # 最新は 1/29 ≥ 1/28
    res2 = compare_before_after(reviews, mentions_of([]), ASPECTS, pivot=date(2026, 1, 20), window_days=3)
    assert res2.before_truncated is False
    with pytest.raises(ValueError):
        compare_before_after(reviews, mentions_of([]), ASPECTS, pivot=date(2026, 1, 15), window_days=0)


# ---------------------------------------------------------------------------
# プレイ時間の区分
# ---------------------------------------------------------------------------
def test_parse_playtime_bins() -> None:
    assert parse_playtime_bins("2, 10, 50") == (2.0, 10.0, 50.0)
    assert parse_playtime_bins("1.5 5、20") == (1.5, 5.0, 20.0)
    for bad in ["", "a, b", "0, 10", "10, 2", "2, 2"]:
        with pytest.raises(ValueError):
            parse_playtime_bins(bad)


def test_playtime_labels() -> None:
    assert playtime_labels((2, 10, 50)) == ["2時間未満", "2〜10時間", "10〜50時間", "50時間以上"]
    assert playtime_labels((1.5,)) == ["1.5時間未満", "1.5時間以上"]


def test_assign_playtime_segments_boundaries_and_fallback() -> None:
    df = pd.DataFrame({
        "playtime_at_review_hours": [1.99, 2.0, 9.9, 10.0, 50.0, None, None],
        "playtime_forever_hours": [100, 100, 100, 100, 100, 1.0, None],
    })
    segs = norm(assign_playtime_segments(df, (2, 10, 50)))
    assert segs == ["2時間未満", "2〜10時間", "2〜10時間", "10〜50時間", "50時間以上", "2時間未満", None]
    _, source = playtime_hours(df)
    assert norm(source) == [PLAYTIME_SOURCE_AT_REVIEW] * 5 + [PLAYTIME_SOURCE_FOREVER, None]


# ---------------------------------------------------------------------------
# 購入形態・その他の属性
# ---------------------------------------------------------------------------
def test_assign_purchase_category() -> None:
    df = pd.DataFrame({
        "steam_purchase": [True, False, True, None, False],
        "received_for_free": [False, False, True, None, None],
    })
    assert norm(assign_purchase_category(df)) == [
        PURCHASE_STEAM, PURCHASE_OTHER, PURCHASE_FREE, None, PURCHASE_OTHER,
    ]


def test_boolean_segment_and_available_segments() -> None:
    df = pd.DataFrame({
        "playtime_at_review_hours": [1.0, 20.0],
        "playtime_forever_hours": [1.0, 20.0],
        "steam_purchase": [True, False],
        "received_for_free": [False, False],
        "written_during_early_access": [None, None],      # 取得できていない
        "primarily_steam_deck": [True, False],
    })
    assert boolean_segment(df, "primarily_steam_deck", "Deck", "他").tolist() == ["Deck", "他"]
    assert norm(boolean_segment(df, "no_such_column", "x", "y")) == [None, None]
    keys = [s.key for s in available_segments(df)]
    assert keys == ["playtime", "purchase", "steam_deck"]   # 値が無い早期アクセスは出さない


# ---------------------------------------------------------------------------
# セグメント比較
# ---------------------------------------------------------------------------
def test_segment_comparison_with_empty_segment() -> None:
    reviews = make_reviews([
        {"rid": "1", "up": True, "ts": 1, "playtime_at_review_hours": 1.0, "playtime_forever_hours": 1.0},
        {"rid": "2", "up": False, "ts": 1, "playtime_at_review_hours": 1.5, "playtime_forever_hours": 1.5},
        {"rid": "3", "up": True, "ts": 1, "playtime_at_review_hours": 60.0, "playtime_forever_hours": 60.0},
        {"rid": "4", "up": True, "ts": 1, "playtime_at_review_hours": None, "playtime_forever_hours": None},
    ])
    mentions = mentions_of([("1", "a"), ("2", "a"), ("3", "b")])
    bins = (2, 10, 50)
    segs = assign_playtime_segments(reviews, bins)
    result = segment_comparison(reviews, mentions, ASPECTS, segs, playtime_labels(bins), min_reliable=1)

    summary = result.summary.set_index("segment")
    assert summary["n_reviews"].tolist() == [2, 0, 0, 1]
    assert summary.loc["2時間未満", "positive_rate"] == 50.0
    assert pd.isna(summary.loc["2〜10時間", "positive_rate"])         # 0件のセグメント
    assert result.unassigned == 1                                       # プレイ時間なし

    rows = result.by_aspect.set_index(["segment", "aspect_id"])
    short_a = rows.loc[("2時間未満", "a")]
    assert (short_a["total"], short_a["positive"], short_a["positive_rate"], short_a["mention_rate"]) == (2, 1, 50.0, 100.0)
    assert rows.loc[("2時間未満", "b"), "mention_rate"] == 0.0
    empty = rows.loc[("2〜10時間", "a")]
    assert empty["total"] == 0 and pd.isna(empty["mention_rate"]) and pd.isna(empty["positive_rate"])
    assert rows.loc[("50時間以上", "b"), "mention_rate"] == 100.0


def test_segment_rates_hidden_below_threshold() -> None:
    reviews = make_reviews([{"rid": str(i), "up": True, "ts": 1, "steam_purchase": True,
                             "received_for_free": False} for i in range(5)])
    segs = assign_purchase_category(reviews)
    result = segment_comparison(reviews, mentions_of([("0", "a")]), ASPECTS, segs,
                                [PURCHASE_STEAM, PURCHASE_FREE])
    assert pd.isna(result.summary.set_index("segment").loc[PURCHASE_STEAM, "positive_rate"])  # 5件 < 30
    row = result.by_aspect.set_index(["segment", "aspect_id"]).loc[(PURCHASE_STEAM, "a")]
    assert row["mention_rate"] == 20.0 and bool(row["is_reference"]) is True


# ---------------------------------------------------------------------------
# フィルタ
# ---------------------------------------------------------------------------
def _filter_reviews() -> pd.DataFrame:
    return make_reviews([
        {"rid": "1", "up": True, "ts": ts_utc(2025, 12, 31, 15, 30), "playtime_at_review_hours": 1.0,
         "playtime_forever_hours": 1.0, "steam_purchase": True, "received_for_free": False},
        {"rid": "2", "up": True, "ts": ts_jst(2026, 1, 10), "playtime_at_review_hours": 30.0,
         "playtime_forever_hours": 30.0, "steam_purchase": False, "received_for_free": False},
        {"rid": "3", "up": False, "ts": ts_jst(2026, 1, 20), "playtime_at_review_hours": 80.0,
         "playtime_forever_hours": 80.0, "steam_purchase": True, "received_for_free": True},
        {"rid": "4", "up": False, "ts": ts_jst(2026, 1, 31, 23, 59), "playtime_at_review_hours": None,
         "playtime_forever_hours": 5.0, "steam_purchase": None, "received_for_free": None},
    ])


def _ids(df: pd.DataFrame) -> List[str]:
    return df["recommendationid"].tolist()


def test_filter_by_jst_date_range_inclusive() -> None:
    df = _filter_reviews()
    assert _ids(apply_filter(df, ReviewFilter(date(2026, 1, 1), date(2026, 1, 31)))) == ["1", "2", "3", "4"]
    assert _ids(apply_filter(df, ReviewFilter(date(2026, 1, 2), date(2026, 1, 30)))) == ["2", "3"]
    assert _ids(apply_filter(df, ReviewFilter(None, date(2025, 12, 31)))) == []    # 空の結果


def test_filter_by_playtime_and_purchase() -> None:
    df = _filter_reviews()
    bins = (2, 10, 50)
    flt = ReviewFilter(playtime_segments=("2時間未満", "2〜10時間"), playtime_bins=bins)
    assert _ids(apply_filter(df, flt)) == ["1", "4"]          # 4 は playtime_forever で代用して 5時間
    assert _ids(apply_filter(df, ReviewFilter(purchase_categories=(PURCHASE_STEAM,)))) == ["1"]
    assert _ids(apply_filter(df, ReviewFilter(purchase_categories=(PURCHASE_FREE, PURCHASE_OTHER)))) == ["2", "3"]
    assert _ids(apply_filter(df, ReviewFilter())) == ["1", "2", "3", "4"]


def test_filter_to_dict_for_metadata() -> None:
    flt = ReviewFilter(date(2026, 1, 1), date(2026, 1, 31), ("2時間未満",), (PURCHASE_STEAM,), (2.0, 10.0))
    d = flt.to_dict()
    assert d["start_date_jst"] == "2026-01-01" and d["end_date_jst"] == "2026-01-31"
    assert d["playtime_segments"] == ["2時間未満"] and d["playtime_bins_hours"] == [2.0, 10.0]
    assert d["purchase_categories"] == [PURCHASE_STEAM]
    assert ReviewFilter().to_dict()["playtime_segments"] is None
    assert flt.cache_key() != ReviewFilter().cache_key()
