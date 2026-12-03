"""分類結果から項目別の集計指標を計算するモジュール.

分類方式（キーワード方式・文単位の埋め込み方式など）に依存しないよう、
入力は次の共通形式の DataFrame とする。UI（Streamlit等）には依存しない。

分類結果（mentions）:
    1行 = 「あるレビュー（またはその中の1文）が、ある項目に言及した」ことを表す縦長の表。

    - recommendationid (必須): レビューID
    - aspect_id (必須): 項目ID。None / NaN / UNASSIGNED_ASPECT_ID は「どの項目にも該当しない」
    - polarity (任意): その言及の極性。"positive" / "negative" または True / False。
      無い・欠損の場合は、そのレビュー全体の voted_up を使う
    - sentence_index (任意): 文単位分類のときの文番号。あれば文単位のカバレッジも計算する

    キーワード方式なら「レビュー×当てはまった項目」ごとに1行、
    文単位分類なら「文」ごとに1行（該当なしの文は aspect_id=UNASSIGNED_ASPECT_ID）になる。

レビュー一覧（reviews）:
    分母（全体好評率・言及率・カバレッジ）に使う。
    - recommendationid (必須), voted_up (必須)
    - timestamp_created（時系列・前後比較で必須）: 投稿日時のUNIX秒
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from core.dataset import JST

# 言及数がこれ未満の項目は「参考値」とする（信頼区間が広く、好評率が大きくぶれるため）
MIN_RELIABLE_MENTIONS = 30
# 95% 信頼区間に対応する標準正規分布の分位点
CONFIDENCE_Z = 1.96
# 文単位分類で「どの項目にも該当しない」ことを表す aspect_id
UNASSIGNED_ASPECT_ID = "other"

SUMMARY_COLUMNS = [
    "id", "name", "total", "positive", "negative", "positive_rate",
    "ci_lower", "ci_upper", "diff_from_overall",
    "neg_review_mention_rate", "pos_review_mention_rate", "neg_pos_mention_ratio",
    "is_reference",
]


# ---------------------------------------------------------------------------
# 結果の型
# ---------------------------------------------------------------------------
@dataclass
class Coverage:
    """どの項目にも分類されなかったレビュー（と文）の件数・割合.

    文単位の値は、分類結果に sentence_index がある場合だけ入る（キーワード方式では None）。
    割合は % 表記（0〜100）。
    """

    review_count: int
    unclassified_reviews: int
    unclassified_review_rate: Optional[float]
    sentence_count: Optional[int] = None
    unclassified_sentences: Optional[int] = None
    unclassified_sentence_rate: Optional[float] = None


@dataclass
class AggregationResult:
    """集計結果一式."""

    summary: pd.DataFrame
    overall_positive_rate: Optional[float]
    review_count: int
    positive_reviews: int
    negative_reviews: int
    coverage: Coverage
    min_reliable_mentions: int = MIN_RELIABLE_MENTIONS


# ---------------------------------------------------------------------------
# 統計関数
# ---------------------------------------------------------------------------
def wilson_interval(
    successes: int, n: int, z: float = CONFIDENCE_Z,
) -> Tuple[Optional[float], Optional[float]]:
    """二項比率の Wilson スコア信頼区間を返す（0〜1 の比率）.

    正規近似（p ± z√(p(1-p)/n)）と違い、件数が少ないときや比率が 0 / 1 に近いときも
    区間が [0, 1] からはみ出さず、0件好評・全件好評でも幅のある区間になる。

        center = (p + z²/2n) / (1 + z²/n)
        half   = z √( p(1-p)/n + z²/4n² ) / (1 + z²/n)

    Args:
        successes: 成功（好評）件数。
        n: 試行（言及）件数。
        z: 分位点（既定 1.96 = 95%）。

    Returns:
        (下限, 上限)。n=0 のときは (None, None)。
    """
    if n <= 0:
        return None, None
    if not 0 <= successes <= n:
        raise ValueError(f"successes は 0〜n の範囲で指定してください: {successes=}, {n=}")
    p = successes / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    lower, upper = center - half, center + half
    # 全件不評なら下限、全件好評なら上限は数学的にちょうど 0 / 1 になる。
    # 浮動小数点誤差で 0.9999999999999999 などにならないよう厳密な値を返す
    if successes == 0:
        lower = 0.0
    if successes == n:
        upper = 1.0
    return max(0.0, lower), min(1.0, upper)


def _pct(numerator: int, denominator: int) -> Optional[float]:
    """割合を % で返す。分母0なら None."""
    if denominator <= 0:
        return None
    return numerator / denominator * 100


def _round(value: Optional[float], digits: int = 1) -> Optional[float]:
    return None if value is None else round(value, digits)


# ---------------------------------------------------------------------------
# 入力の正規化
# ---------------------------------------------------------------------------
def _normalize_polarity(value: Any) -> Optional[bool]:
    """極性を True(好評) / False(不評) / None(不明) に揃える."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if value is pd.NA:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("positive", "pos", "true", "1"):
            return True
        if text in ("negative", "neg", "false", "0"):
            return False
        return None
    return bool(value)


def _is_assigned(aspect_id: Any) -> bool:
    if aspect_id is None or aspect_id is pd.NA:
        return False
    if isinstance(aspect_id, float) and math.isnan(aspect_id):
        return False
    return str(aspect_id) != UNASSIGNED_ASPECT_ID


def _review_aspect_polarity(
    mentions: pd.DataFrame, voted_up: Dict[str, bool],
) -> pd.DataFrame:
    """(レビュー, 項目) ごとに1行へまとめ、そのレビューにおける項目の極性を決める.

    同じレビュー内で同じ項目に複数回言及している場合（文単位分類）は、
    好評の文と不評の文の多い方を採る。同数・極性不明のときはレビュー全体の voted_up を使う。
    """
    df = mentions.copy()
    df["_pol"] = df["polarity"].map(_normalize_polarity) if "polarity" in df.columns else None
    review_vote = df["recommendationid"].map(voted_up)
    df["_pol"] = df["_pol"].where(df["_pol"].notna(), review_vote)

    # 好評・不評の文の数を数える（Python の関数でグループごとに処理すると遅いため、ベクトル演算で数える）
    df["_pos"] = (df["_pol"] == True).astype(int)  # noqa: E712  (object型の True / None を区別する)
    df["_neg"] = (df["_pol"] == False).astype(int)  # noqa: E712
    grouped = (
        df.groupby(["recommendationid", "aspect_id"], sort=False)[["_pos", "_neg"]].sum().reset_index()
    )
    if grouped.empty:
        return pd.DataFrame(columns=["recommendationid", "aspect_id", "is_positive"])
    # 多い方を採り、同数ならレビュー全体の voted_up
    tie_break = grouped["recommendationid"].map(voted_up).fillna(False).astype(bool)
    grouped["is_positive"] = (grouped["_pos"] > grouped["_neg"]) | (
        (grouped["_pos"] == grouped["_neg"]) & tie_break
    )
    return grouped[["recommendationid", "aspect_id", "is_positive"]]


def review_aspect_table(reviews: pd.DataFrame, mentions: pd.DataFrame) -> pd.DataFrame:
    """分類結果を「レビュー×項目」ごとに1行へまとめ、その項目での好評/不評を決める.

    aggregate() と時系列集計で共通に使う。reviews にないレビューの言及と、
    「どの項目にも該当しない」行は除く。

    Args:
        reviews: レビュー一覧（recommendationid, voted_up）。
        mentions: 分類結果（モジュールdocstringの共通形式）。

    Returns:
        recommendationid, aspect_id, is_positive 列のDataFrame。
    """
    rev = reviews[["recommendationid", "voted_up"]].copy()
    rev["recommendationid"] = rev["recommendationid"].astype(str)
    voted_up: Dict[str, bool] = dict(zip(rev["recommendationid"], rev["voted_up"].astype(bool)))

    m = mentions.copy()
    if m.empty:
        return pd.DataFrame(columns=["recommendationid", "aspect_id", "is_positive"])
    m["recommendationid"] = m["recommendationid"].astype(str)
    # レビュー一覧にないレビューの言及は分母と整合しないので除外する
    m = m[m["recommendationid"].isin(voted_up)]
    assigned = m[m["aspect_id"].map(_is_assigned)] if not m.empty else m
    if assigned.empty:
        return pd.DataFrame(columns=["recommendationid", "aspect_id", "is_positive"])
    return _review_aspect_polarity(assigned, voted_up)


# ---------------------------------------------------------------------------
# 集計
# ---------------------------------------------------------------------------
def aggregate(
    reviews: pd.DataFrame,
    mentions: pd.DataFrame,
    aspects: Iterable[Dict[str, Any]],
    min_reliable_mentions: int = MIN_RELIABLE_MENTIONS,
    z: float = CONFIDENCE_Z,
) -> AggregationResult:
    """分類結果から項目別の指標とカバレッジを計算する.

    各項目の件数は「その項目に言及したレビュー数」（1レビューは1項目につき最大1回）。

    Args:
        reviews: レビュー一覧（recommendationid, voted_up）。
        mentions: 分類結果（モジュールdocstringの共通形式）。
        aspects: 項目定義（id, name を持つ dict）。この順で行を並べる。
        min_reliable_mentions: これ未満の言及数の項目を参考値とする（既定 30）。
        z: 信頼区間の分位点（既定 1.96 = 95%）。

    Returns:
        AggregationResult。summary の列は SUMMARY_COLUMNS。
        比率・差・信頼区間は % / ポイント表記で小数第1位、比は小数第2位に丸める。
        計算できない値（言及0件の好評率など）は None。
    """
    aspects = list(aspects)
    rev = reviews[["recommendationid", "voted_up"]].copy()
    rev["recommendationid"] = rev["recommendationid"].astype(str)
    rev = rev.drop_duplicates("recommendationid")
    voted_up: Dict[str, bool] = dict(zip(rev["recommendationid"], rev["voted_up"].astype(bool)))

    review_count = len(rev)
    positive_reviews = int(rev["voted_up"].astype(bool).sum())
    negative_reviews = review_count - positive_reviews
    overall = _pct(positive_reviews, review_count)

    m = mentions.copy()
    if m.empty:
        m = pd.DataFrame(columns=["recommendationid", "aspect_id"])
    m["recommendationid"] = m["recommendationid"].astype(str)
    # レビュー一覧にないレビューの言及は分母と整合しないので除外する（文単位のカバレッジ用）
    m = m[m["recommendationid"].isin(voted_up)]

    per_review = review_aspect_table(rev, mentions)

    rows: List[Dict[str, Any]] = []
    for aspect in aspects:
        sub = per_review[per_review["aspect_id"] == aspect["id"]]
        total = int(len(sub))
        positive = int(sub["is_positive"].astype(bool).sum()) if total else 0
        negative = total - positive
        rate = _pct(positive, total)
        lower, upper = wilson_interval(positive, total, z)

        # 「不評レビュー中の言及率」は、極性ではなくレビュー全体の voted_up で分ける
        mentioned_votes = sub["recommendationid"].map(voted_up)
        in_neg = int((mentioned_votes == False).sum())  # noqa: E712
        in_pos = int((mentioned_votes == True).sum())  # noqa: E712
        neg_rate = _pct(in_neg, negative_reviews)
        pos_rate = _pct(in_pos, positive_reviews)
        ratio = neg_rate / pos_rate if neg_rate is not None and pos_rate else None

        rows.append({
            "id": aspect["id"],
            "name": aspect.get("name", aspect["id"]),
            "total": total,
            "positive": positive,
            "negative": negative,
            "positive_rate": _round(rate),
            "ci_lower": _round(lower * 100) if lower is not None else None,
            "ci_upper": _round(upper * 100) if upper is not None else None,
            "diff_from_overall": _round(rate - overall) if rate is not None and overall is not None else None,
            "neg_review_mention_rate": _round(neg_rate),
            "pos_review_mention_rate": _round(pos_rate),
            "neg_pos_mention_ratio": _round(ratio, 2),
            "is_reference": total < min_reliable_mentions,
        })

    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)

    # ---- カバレッジ ----
    classified_reviews = set(per_review["recommendationid"])
    unclassified_reviews = review_count - len(classified_reviews & set(voted_up))
    coverage = Coverage(
        review_count=review_count,
        unclassified_reviews=unclassified_reviews,
        unclassified_review_rate=_round(_pct(unclassified_reviews, review_count)),
    )
    if "sentence_index" in m.columns and not m.empty:
        sent = m.assign(_assigned=m["aspect_id"].map(_is_assigned))
        per_sentence = sent.groupby(["recommendationid", "sentence_index"])["_assigned"].any()
        sentence_count = int(len(per_sentence))
        unclassified_sentences = int((~per_sentence).sum())
        coverage.sentence_count = sentence_count
        coverage.unclassified_sentences = unclassified_sentences
        coverage.unclassified_sentence_rate = _round(_pct(unclassified_sentences, sentence_count))

    return AggregationResult(
        summary=summary,
        overall_positive_rate=_round(overall),
        review_count=review_count,
        positive_reviews=positive_reviews,
        negative_reviews=negative_reviews,
        coverage=coverage,
        min_reliable_mentions=min_reliable_mentions,
    )


def rank_by_negative_mentions(summary: pd.DataFrame) -> pd.DataFrame:
    """「不評レビューで多く語られている項目」順に並べ替える.

    不評レビュー中の言及率 / 好評レビュー中の言及率 の比が大きい順。
    比が計算できない項目（どちらかのレビューが0件など）は末尾に回す。
    """
    return summary.sort_values(
        by=["neg_pos_mention_ratio", "neg_review_mention_rate"],
        ascending=[False, False],
        na_position="last",
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 時系列
# ---------------------------------------------------------------------------
# 集計の粒度（pandas の頻度 → 表示名）。週は月曜始まり
FREQ_LABELS: Dict[str, str] = {"D": "日", "W": "週", "M": "月"}
_DATE_RANGE_FREQ = {"D": "D", "W": "W-MON", "M": "MS"}


@dataclass
class TimeSeriesResult:
    """時系列集計の結果.

    overall: period_start, review_count, positive, negative, positive_rate, ci_lower, ci_upper, is_reference
    by_aspect: period_start, aspect_id, name, total, positive, negative, positive_rate, ci_lower, ci_upper, is_reference
    いずれも期間の抜けなく（0件の期間も行として）並ぶ。件数が min_reliable 未満の期間は好評率と信頼区間を None にする。
    """

    freq: str
    overall: pd.DataFrame
    by_aspect: pd.DataFrame
    min_reliable: int


def to_jst_dates(timestamps: pd.Series) -> pd.Series:
    """UNIX秒（UTC）を日本時間の日付（datetime.date）にする。0・欠損は None.

    例: 2025-12-31T15:30:00Z は日本時間 2026-01-01 00:30 なので 2026-01-01 になる。
    """
    seconds = pd.to_numeric(timestamps, errors="coerce")
    seconds = seconds.where(seconds > 0)
    local = pd.to_datetime(seconds, unit="s", utc=True).dt.tz_convert(JST)
    return local.dt.date.where(local.notna(), None)


def period_starts(dates: pd.Series, freq: str) -> pd.Series:
    """日付を、その日を含む期間（日/週/月）の初日（Timestamp, 時刻なし）にする.

    週は月曜始まり、月は1日始まり。
    """
    if freq not in FREQ_LABELS:
        raise ValueError(f"freq は {list(FREQ_LABELS)} のいずれかを指定してください: {freq!r}")
    d = pd.to_datetime(pd.Series(dates, dtype="object"))
    if freq == "D":
        start = d
    elif freq == "W":
        start = d - pd.to_timedelta(d.dt.weekday, unit="D")
    else:
        start = d.dt.to_period("M").dt.start_time
    return start.dt.normalize()


def _rate_columns(positive: pd.Series, total: pd.Series, min_reliable: int, z: float) -> pd.DataFrame:
    """好評率（%）と Wilson 信頼区間を計算する。件数が min_reliable 未満なら None."""
    rows = []
    for pos, n in zip(positive.astype(int), total.astype(int)):
        if n <= 0 or n < min_reliable:
            rows.append((None, None, None))
            continue
        lower, upper = wilson_interval(pos, n, z)
        rows.append((_round(pos / n * 100), _round(lower * 100), _round(upper * 100)))
    return pd.DataFrame(rows, columns=["positive_rate", "ci_lower", "ci_upper"], index=positive.index)


def aggregate_timeseries(
    reviews: pd.DataFrame,
    mentions: pd.DataFrame,
    aspects: Iterable[Dict[str, Any]],
    freq: str = "W",
    min_reliable: int = MIN_RELIABLE_MENTIONS,
    z: float = CONFIDENCE_Z,
) -> TimeSeriesResult:
    """日本時間の日/週/月ごとに、レビュー数・好評率と項目別の言及数・好評率を集計する.

    最初の期間から最後の期間まで、レビューが0件の期間も行として含める（グラフで空白が分かるように）。
    件数が min_reliable 未満の期間は、好評率を出さない（None）。

    Args:
        reviews: レビュー一覧（recommendationid, voted_up, timestamp_created）。
        mentions: 分類結果（共通形式）。
        aspects: 項目定義（id, name）。
        freq: "D"（日）/ "W"（週・月曜始まり）/ "M"（月）。
        min_reliable: 好評率を出す最小件数（既定 30。項目別集計の参考値の基準と共通）。
        z: 信頼区間の分位点。

    Returns:
        TimeSeriesResult。
    """
    aspects = list(aspects)
    overall_cols = ["period_start", "review_count", "positive", "negative",
                    "positive_rate", "ci_lower", "ci_upper", "is_reference"]
    aspect_cols = ["period_start", "aspect_id", "name", "total", "positive", "negative",
                   "positive_rate", "ci_lower", "ci_upper", "is_reference"]

    rev = reviews[["recommendationid", "voted_up", "timestamp_created"]].copy()
    rev["recommendationid"] = rev["recommendationid"].astype(str)
    rev["date"] = to_jst_dates(rev["timestamp_created"])
    rev = rev[rev["date"].notna()]
    if rev.empty:
        return TimeSeriesResult(freq, pd.DataFrame(columns=overall_cols),
                                pd.DataFrame(columns=aspect_cols), min_reliable)

    rev["period_start"] = period_starts(rev["date"], freq).to_numpy()
    periods = pd.date_range(rev["period_start"].min(), rev["period_start"].max(),
                            freq=_DATE_RANGE_FREQ[freq], name="period_start")

    # ---- 全体 ----
    grouped = rev.groupby("period_start")["voted_up"].agg(review_count="size", positive="sum")
    overall = grouped.reindex(periods, fill_value=0).astype(int).reset_index()
    overall["negative"] = overall["review_count"] - overall["positive"]
    overall = overall.join(_rate_columns(overall["positive"], overall["review_count"], min_reliable, z))
    overall["is_reference"] = overall["review_count"] < min_reliable

    # ---- 項目別 ----
    per_review = review_aspect_table(rev, mentions).merge(
        rev[["recommendationid", "period_start"]], on="recommendationid"
    )
    counts = (
        per_review.groupby(["period_start", "aspect_id"])["is_positive"]
        .agg(total="size", positive="sum")
        if not per_review.empty
        else pd.DataFrame(columns=["total", "positive"])
    )
    index = pd.MultiIndex.from_product([periods, [a["id"] for a in aspects]],
                                       names=["period_start", "aspect_id"])
    by_aspect = counts.reindex(index, fill_value=0).astype(int).reset_index()
    by_aspect["negative"] = by_aspect["total"] - by_aspect["positive"]
    by_aspect["name"] = by_aspect["aspect_id"].map({a["id"]: a.get("name", a["id"]) for a in aspects})
    by_aspect = by_aspect.join(_rate_columns(by_aspect["positive"], by_aspect["total"], min_reliable, z))
    by_aspect["is_reference"] = by_aspect["total"] < min_reliable

    return TimeSeriesResult(freq, overall[overall_cols], by_aspect[aspect_cols], min_reliable)


# ---------------------------------------------------------------------------
# 指定日の前後比較
# ---------------------------------------------------------------------------
OVERALL_ROW_ID = "__overall__"


@dataclass
class BeforeAfterResult:
    """指定日の前後比較の結果.

    table: id, name, before_total, before_positive, before_rate, before_ci_lower, before_ci_upper,
           after_total, after_positive, after_rate, after_ci_lower, after_ci_upper,
           diff（後 − 前, ポイント）, is_reference（前後どちらかが min_reliable 未満）
           先頭行は全体（id=OVERALL_ROW_ID, 件数はレビュー数）。
    """

    pivot: date
    window_days: int
    before_start: date
    before_end: date
    after_start: date
    after_end: date
    data_start: Optional[date]
    data_end: Optional[date]
    before_truncated: bool
    after_truncated: bool
    table: pd.DataFrame


def compare_before_after(
    reviews: pd.DataFrame,
    mentions: pd.DataFrame,
    aspects: Iterable[Dict[str, Any]],
    pivot: date,
    window_days: int = 14,
    min_reliable: int = MIN_RELIABLE_MENTIONS,
    z: float = CONFIDENCE_Z,
) -> BeforeAfterResult:
    """指定日（例: パッチ配信日）の前後 N 日で、全体と項目別の好評率を比べる.

    - 前: pivot の N 日前 〜 pivot の前日（日本時間）
    - 後: pivot 当日 〜 pivot の N−1 日後（日本時間）。配信日当日は「後」に含める

    取得データが「最新N件」のため、前の期間の一部が取得範囲より古いことがある。
    その場合は before_truncated=True になる（後の期間が取得範囲より新しい場合も同様）。

    Args:
        reviews: レビュー一覧（recommendationid, voted_up, timestamp_created）。
        mentions: 分類結果（共通形式）。
        aspects: 項目定義（id, name）。
        pivot: 比較の基準日（日本時間）。
        window_days: 前後それぞれの日数（1以上）。
        min_reliable: これ未満の件数を参考値とする（既定 30）。
        z: 信頼区間の分位点。

    Returns:
        BeforeAfterResult。
    """
    if window_days < 1:
        raise ValueError("window_days は1以上を指定してください")
    aspects = list(aspects)
    rev = reviews.copy()
    rev["recommendationid"] = rev["recommendationid"].astype(str)
    rev["date"] = to_jst_dates(rev["timestamp_created"])
    rev = rev[rev["date"].notna()]

    before_start, before_end = pivot - timedelta(days=window_days), pivot - timedelta(days=1)
    after_start, after_end = pivot, pivot + timedelta(days=window_days - 1)
    data_start = min(rev["date"]) if not rev.empty else None
    data_end = max(rev["date"]) if not rev.empty else None

    before = rev[(rev["date"] >= before_start) & (rev["date"] <= before_end)]
    after = rev[(rev["date"] >= after_start) & (rev["date"] <= after_end)]
    res_b = aggregate(before, mentions, aspects, min_reliable, z)
    res_a = aggregate(after, mentions, aspects, min_reliable, z)

    def side(pos: int, n: int) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        if n <= 0:
            return None, None, None
        lower, upper = wilson_interval(pos, n, z)
        return _round(pos / n * 100), _round(lower * 100), _round(upper * 100)

    rows: List[Dict[str, Any]] = []
    entries = [(OVERALL_ROW_ID, "全体（レビュー数）",
                (res_b.positive_reviews, res_b.review_count), (res_a.positive_reviews, res_a.review_count))]
    sb, sa = res_b.summary.set_index("id"), res_a.summary.set_index("id")
    for aspect in aspects:
        aid = aspect["id"]
        entries.append((aid, aspect.get("name", aid),
                        (int(sb.loc[aid, "positive"]), int(sb.loc[aid, "total"])),
                        (int(sa.loc[aid, "positive"]), int(sa.loc[aid, "total"]))))
    for aid, name, (bp, bn), (ap, an) in entries:
        b_rate, b_lo, b_hi = side(bp, bn)
        a_rate, a_lo, a_hi = side(ap, an)
        rows.append({
            "id": aid, "name": name,
            "before_total": bn, "before_positive": bp,
            "before_rate": b_rate, "before_ci_lower": b_lo, "before_ci_upper": b_hi,
            "after_total": an, "after_positive": ap,
            "after_rate": a_rate, "after_ci_lower": a_lo, "after_ci_upper": a_hi,
            "diff": _round(a_rate - b_rate) if a_rate is not None and b_rate is not None else None,
            "is_reference": bn < min_reliable or an < min_reliable,
        })

    return BeforeAfterResult(
        pivot=pivot, window_days=window_days,
        before_start=before_start, before_end=before_end,
        after_start=after_start, after_end=after_end,
        data_start=data_start, data_end=data_end,
        before_truncated=data_start is None or data_start > before_start,
        after_truncated=data_end is None or data_end < after_end,
        table=pd.DataFrame(rows),
    )
