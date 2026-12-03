"""core/aggregator.py のテスト（小さな既知データで手計算と一致することを確認する）."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import pytest

from core.aggregator import (
    MIN_RELIABLE_MENTIONS,
    SUMMARY_COLUMNS,
    UNASSIGNED_ASPECT_ID,
    aggregate,
    rank_by_negative_mentions,
    wilson_interval,
)

ASPECTS: List[Dict[str, Any]] = [
    {"id": "a", "name": "項目A"},
    {"id": "b", "name": "項目B"},
    {"id": "c", "name": "項目C"},
]


def _reviews() -> pd.DataFrame:
    """r1〜r6 が好評、r7〜r10 が不評（全体好評率 60%）."""
    return pd.DataFrame({
        "recommendationid": [f"r{i}" for i in range(1, 11)],
        "voted_up": [True] * 6 + [False] * 4,
    })


def _keyword_mentions() -> pd.DataFrame:
    """キーワード方式の形式（レビュー×項目ごとに1行、極性列なし）.

    項目A: r1 r2 r3（好評） r7（不評）
    項目B: r1（好評） r7 r8 r9（不評）
    項目C: 言及なし
    どの項目にも該当しない: r4 r5 r6 r10
    """
    rows = [("r1", "a"), ("r2", "a"), ("r3", "a"), ("r7", "a"),
            ("r1", "b"), ("r7", "b"), ("r8", "b"), ("r9", "b")]
    return pd.DataFrame(rows, columns=["recommendationid", "aspect_id"])


@pytest.fixture
def result():
    return aggregate(_reviews(), _keyword_mentions(), ASPECTS)


def _row(summary: pd.DataFrame, aspect_id: str) -> pd.Series:
    return summary.set_index("id").loc[aspect_id]


# ---------------------------------------------------------------------------
# Wilson スコア区間
# ---------------------------------------------------------------------------
def test_wilson_known_values() -> None:
    # 手計算: p=0.75, n=4, z=1.96
    #   center = (0.75 + 3.8416/8) / (1 + 3.8416/4) = 1.2302 / 1.9604 = 0.62753
    #   half   = 1.96 * sqrt(0.1875/4 + 3.8416/64) / 1.9604 = 0.32689
    lower, upper = wilson_interval(3, 4)
    assert lower == pytest.approx(0.30064, abs=1e-4)
    assert upper == pytest.approx(0.95442, abs=1e-4)
    # 1/4 は 3/4 と対称
    lower1, upper1 = wilson_interval(1, 4)
    assert lower1 == pytest.approx(1 - upper, abs=1e-12)
    assert upper1 == pytest.approx(1 - lower, abs=1e-12)


def test_wilson_zero_count() -> None:
    assert wilson_interval(0, 0) == (None, None)


@pytest.mark.parametrize("n", [1, 10, 100])
def test_wilson_all_positive(n: int) -> None:
    # p=1 のとき 下限 = n/(n+z²), 上限 = 1
    lower, upper = wilson_interval(n, n)
    assert lower == pytest.approx(n / (n + 1.96 ** 2))
    assert upper == 1.0


@pytest.mark.parametrize("n", [1, 10, 100])
def test_wilson_all_negative(n: int) -> None:
    # p=0 のとき 下限 = 0, 上限 = z²/(n+z²)
    lower, upper = wilson_interval(0, n)
    assert lower == 0.0
    assert upper == pytest.approx(1.96 ** 2 / (n + 1.96 ** 2))


def test_wilson_stays_in_unit_interval_and_narrows() -> None:
    widths = []
    for n in (5, 50, 500):
        lower, upper = wilson_interval(round(n * 0.9), n)
        assert 0.0 <= lower <= upper <= 1.0
        widths.append(upper - lower)
    assert widths[0] > widths[1] > widths[2]


def test_wilson_invalid_input() -> None:
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


# ---------------------------------------------------------------------------
# 項目別指標（手計算との一致）
# ---------------------------------------------------------------------------
def test_overall_counts(result) -> None:
    assert result.review_count == 10
    assert result.positive_reviews == 6
    assert result.negative_reviews == 4
    assert result.overall_positive_rate == 60.0


def test_summary_columns_and_order(result) -> None:
    assert list(result.summary.columns) == SUMMARY_COLUMNS
    assert result.summary["id"].tolist() == ["a", "b", "c"]
    assert result.summary["name"].tolist() == ["項目A", "項目B", "項目C"]


def test_aspect_a(result) -> None:
    a = _row(result.summary, "a")
    assert (a["total"], a["positive"], a["negative"]) == (4, 3, 1)
    assert a["positive_rate"] == 75.0
    assert (a["ci_lower"], a["ci_upper"]) == (30.1, 95.4)
    assert a["diff_from_overall"] == 15.0               # 75 - 60
    assert a["neg_review_mention_rate"] == 25.0         # 不評4件中 r7 の1件
    assert a["pos_review_mention_rate"] == 50.0         # 好評6件中 r1 r2 r3 の3件
    assert a["neg_pos_mention_ratio"] == 0.5            # 25 / 50
    assert bool(a["is_reference"]) is True              # 4件 < 30件


def test_aspect_b(result) -> None:
    b = _row(result.summary, "b")
    assert (b["total"], b["positive"], b["negative"]) == (4, 1, 3)
    assert b["positive_rate"] == 25.0
    assert (b["ci_lower"], b["ci_upper"]) == (4.6, 69.9)
    assert b["diff_from_overall"] == -35.0              # 25 - 60
    assert b["neg_review_mention_rate"] == 75.0         # 不評4件中 r7 r8 r9 の3件
    assert b["pos_review_mention_rate"] == 16.7         # 好評6件中 r1 の1件 = 16.67%
    assert b["neg_pos_mention_ratio"] == 4.5            # 75 / 16.67


def test_aspect_without_mentions(result) -> None:
    c = _row(result.summary, "c")
    assert (c["total"], c["positive"], c["negative"]) == (0, 0, 0)
    for col in ("positive_rate", "ci_lower", "ci_upper", "diff_from_overall", "neg_pos_mention_ratio"):
        assert pd.isna(c[col]), col
    assert c["neg_review_mention_rate"] == 0.0
    assert c["pos_review_mention_rate"] == 0.0
    assert bool(c["is_reference"]) is True


def test_review_coverage(result) -> None:
    cov = result.coverage
    assert cov.review_count == 10
    assert cov.unclassified_reviews == 4                # r4 r5 r6 r10
    assert cov.unclassified_review_rate == 40.0
    # キーワード方式（文番号なし）では文単位のカバレッジは出さない
    assert cov.sentence_count is None and cov.unclassified_sentence_rate is None


def test_reference_flag_threshold() -> None:
    reviews = pd.DataFrame({"recommendationid": [str(i) for i in range(40)], "voted_up": [True] * 40})
    mentions = pd.DataFrame({
        "recommendationid": [str(i) for i in range(MIN_RELIABLE_MENTIONS - 1)] + [str(i) for i in range(MIN_RELIABLE_MENTIONS)],
        "aspect_id": ["a"] * (MIN_RELIABLE_MENTIONS - 1) + ["b"] * MIN_RELIABLE_MENTIONS,
    })
    summary = aggregate(reviews, mentions, ASPECTS[:2]).summary.set_index("id")
    assert bool(summary.loc["a", "is_reference"]) is True    # 29件
    assert bool(summary.loc["b", "is_reference"]) is False   # 30件
    # 閾値は引数で変えられる
    summary10 = aggregate(reviews, mentions, ASPECTS[:2], min_reliable_mentions=10).summary
    assert not summary10["is_reference"].any()


def test_duplicate_mentions_count_once_per_review() -> None:
    mentions = pd.concat([_keyword_mentions(), _keyword_mentions()])
    summary = aggregate(_reviews(), mentions, ASPECTS).summary.set_index("id")
    assert summary.loc["a", "total"] == 4


def test_mentions_for_unknown_reviews_are_ignored() -> None:
    mentions = pd.concat([
        _keyword_mentions(),
        pd.DataFrame({"recommendationid": ["zzz"], "aspect_id": ["a"]}),
    ])
    summary = aggregate(_reviews(), mentions, ASPECTS).summary.set_index("id")
    assert summary.loc["a", "total"] == 4


def test_ratio_none_when_no_positive_reviews() -> None:
    reviews = pd.DataFrame({"recommendationid": ["1", "2"], "voted_up": [False, False]})
    mentions = pd.DataFrame({"recommendationid": ["1"], "aspect_id": ["a"]})
    result = aggregate(reviews, mentions, ASPECTS[:1])
    a = _row(result.summary, "a")
    assert a["neg_review_mention_rate"] == 50.0
    assert pd.isna(a["pos_review_mention_rate"])
    assert pd.isna(a["neg_pos_mention_ratio"])
    assert result.overall_positive_rate == 0.0


def test_empty_inputs() -> None:
    empty_reviews = pd.DataFrame(columns=["recommendationid", "voted_up"])
    empty_mentions = pd.DataFrame(columns=["recommendationid", "aspect_id"])
    result = aggregate(empty_reviews, empty_mentions, ASPECTS)
    assert result.review_count == 0
    assert result.overall_positive_rate is None
    assert result.summary["total"].tolist() == [0, 0, 0]
    assert result.coverage.unclassified_review_rate is None


# ---------------------------------------------------------------------------
# 文単位分類の形式（分類方式に依存しないこと）
# ---------------------------------------------------------------------------
def test_sentence_level_polarity_and_coverage() -> None:
    """「バグは多いが神ゲー」型: 好評レビュー内の不評文は、その項目では不評として数える."""
    reviews = pd.DataFrame({"recommendationid": ["r1", "r2", "r3"], "voted_up": [True, False, True]})
    mentions = pd.DataFrame([
        # r1（好評レビュー）: 「バグは多い」→ 動作性能・不評 / 「でも神ゲー」→ ゲーム性・好評
        ("r1", 0, "a", "negative"),
        ("r1", 1, "b", "positive"),
        # r2（不評レビュー）: 該当なしの文 + 動作性能・不評
        ("r2", 0, UNASSIGNED_ASPECT_ID, None),
        ("r2", 1, "a", "negative"),
        # r3（好評レビュー）: どの文も該当なし
        ("r3", 0, UNASSIGNED_ASPECT_ID, None),
        ("r3", 1, None, None),
    ], columns=["recommendationid", "sentence_index", "aspect_id", "polarity"])

    result = aggregate(reviews, mentions, ASPECTS)
    a, b = _row(result.summary, "a"), _row(result.summary, "b")
    assert (a["total"], a["positive"], a["negative"]) == (2, 0, 2)
    assert (b["total"], b["positive"], b["negative"]) == (1, 1, 0)
    # 言及率は文の極性ではなくレビュー全体の voted_up で分ける（r1 は好評レビュー）
    assert a["pos_review_mention_rate"] == 50.0       # 好評レビュー2件中 r1
    assert a["neg_review_mention_rate"] == 100.0      # 不評レビュー1件中 r2

    cov = result.coverage
    assert cov.unclassified_reviews == 1              # r3
    assert cov.sentence_count == 6
    assert cov.unclassified_sentences == 3            # r2-0, r3-0, r3-1
    assert cov.unclassified_sentence_rate == 50.0


def test_sentence_level_majority_and_tie() -> None:
    reviews = pd.DataFrame({"recommendationid": ["r1", "r2"], "voted_up": [False, True]})
    mentions = pd.DataFrame([
        # r1: 好評2文・不評1文 → 好評（レビュー自体は不評でも、この項目については好評）
        ("r1", 0, "a", "positive"), ("r1", 1, "a", "positive"), ("r1", 2, "a", "negative"),
        # r2: 好評1文・不評1文の同数 → レビュー全体の voted_up（好評）
        ("r2", 0, "a", True), ("r2", 1, "a", False),
    ], columns=["recommendationid", "sentence_index", "aspect_id", "polarity"])
    a = _row(aggregate(reviews, mentions, ASPECTS).summary, "a")
    assert (a["total"], a["positive"], a["negative"]) == (2, 2, 0)


def test_missing_polarity_falls_back_to_voted_up() -> None:
    reviews = pd.DataFrame({"recommendationid": ["r1", "r2"], "voted_up": [True, False]})
    mentions = pd.DataFrame({
        "recommendationid": ["r1", "r2"], "aspect_id": ["a", "a"], "polarity": [None, None],
    })
    a = _row(aggregate(reviews, mentions, ASPECTS).summary, "a")
    assert (a["positive"], a["negative"]) == (1, 1)


# ---------------------------------------------------------------------------
# 不評レビューで多く語られている項目
# ---------------------------------------------------------------------------
def test_rank_by_negative_mentions(result) -> None:
    ranked = rank_by_negative_mentions(result.summary)
    assert ranked["id"].tolist() == ["b", "a", "c"]   # 比 4.5 > 0.5 > 計算不能
