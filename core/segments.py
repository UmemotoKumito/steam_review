"""プレイヤー属性によるセグメント分けと、取得済みレビューの絞り込み（フィルタ）.

プレイ時間の区分・購入形態・早期アクセス・Steam Deck でレビューを分け、
セグメントごとの項目別好評率・言及率を集計する。UI（Streamlit等）に依存しない。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from core.aggregator import MIN_RELIABLE_MENTIONS, aggregate, to_jst_dates

# Steam の返金目安（2時間）を最初の区切りにする
DEFAULT_PLAYTIME_BINS: Tuple[float, ...] = (2.0, 10.0, 50.0)

PURCHASE_STEAM = "Steam購入"
PURCHASE_OTHER = "Steam以外で購入（キー等）"
PURCHASE_FREE = "無料入手"
PURCHASE_CATEGORIES: Tuple[str, ...] = (PURCHASE_STEAM, PURCHASE_OTHER, PURCHASE_FREE)

PLAYTIME_SOURCE_AT_REVIEW = "playtime_at_review"
PLAYTIME_SOURCE_FOREVER = "playtime_forever"


# ---------------------------------------------------------------------------
# プレイ時間
# ---------------------------------------------------------------------------
def parse_playtime_bins(text: str) -> Tuple[float, ...]:
    """"2, 10, 50" のような文字列を区切り（時間）のタプルにする.

    Raises:
        ValueError: 数値でない・0以下・重複・昇順でない場合。
    """
    parts = [p for p in re.split(r"[,\s、，]+", (text or "").strip()) if p]
    if not parts:
        raise ValueError("区切りを1つ以上、カンマ区切りで入力してください（例: 2, 10, 50）。")
    try:
        values = tuple(float(p) for p in parts)
    except ValueError as exc:
        raise ValueError("区切りは数値（時間）で入力してください（例: 2, 10, 50）。") from exc
    if any(v <= 0 for v in values):
        raise ValueError("区切りは0より大きい値にしてください。")
    if list(values) != sorted(set(values)):
        raise ValueError("区切りは小さい順に、重複なく入力してください。")
    return values


def _fmt_hours(value: float) -> str:
    return f"{value:g}"


def playtime_labels(bins: Sequence[float]) -> List[str]:
    """区切りから区分名を作る（例: [2, 10] → 2時間未満 / 2〜10時間 / 10時間以上）."""
    bins = list(bins)
    labels = [f"{_fmt_hours(bins[0])}時間未満"]
    labels += [f"{_fmt_hours(lo)}〜{_fmt_hours(hi)}時間" for lo, hi in zip(bins, bins[1:])]
    labels.append(f"{_fmt_hours(bins[-1])}時間以上")
    return labels


def playtime_hours(reviews: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """区分に使うプレイ時間（時間）と、その出どころを返す.

    レビュー時点のプレイ時間（playtime_at_review_hours）を使い、取得できない行だけ
    累計プレイ時間（playtime_forever_hours）で代用する。

    Returns:
        (プレイ時間, 出どころ "playtime_at_review" / "playtime_forever" / None)
    """
    at_review = (
        pd.to_numeric(reviews["playtime_at_review_hours"], errors="coerce")
        if "playtime_at_review_hours" in reviews.columns
        else pd.Series(float("nan"), index=reviews.index)
    )
    forever = (
        pd.to_numeric(reviews["playtime_forever_hours"], errors="coerce")
        if "playtime_forever_hours" in reviews.columns
        else pd.Series(float("nan"), index=reviews.index)
    )
    hours = at_review.where(at_review.notna(), forever)
    source = pd.Series(None, index=reviews.index, dtype="object")
    source[at_review.notna()] = PLAYTIME_SOURCE_AT_REVIEW
    source[at_review.isna() & forever.notna()] = PLAYTIME_SOURCE_FOREVER
    return hours, source


def assign_playtime_segments(
    reviews: pd.DataFrame, bins: Sequence[float] = DEFAULT_PLAYTIME_BINS,
) -> pd.Series:
    """各レビューをプレイ時間の区分に割り当てる（区切りの値ちょうどは上の区分に入れる）.

    例: bins=(2, 10, 50) なら 1.9時間 → 2時間未満、2.0時間 → 2〜10時間、50時間 → 50時間以上。
    プレイ時間が取得できない行は None。
    """
    hours, _ = playtime_hours(reviews)
    labels = playtime_labels(bins)
    edges = [float("-inf")] + list(bins) + [float("inf")]
    segments = pd.cut(hours, bins=edges, labels=labels, right=False)
    return segments.astype("object").where(hours.notna(), None)


# ---------------------------------------------------------------------------
# 購入形態・その他の属性
# ---------------------------------------------------------------------------
def assign_purchase_category(reviews: pd.DataFrame) -> pd.Series:
    """購入形態を「Steam購入 / Steam以外で購入 / 無料入手」に分ける（無料入手を優先）.

    steam_purchase・received_for_free が取得できない行は None。
    """
    def pick(row: pd.Series) -> Optional[str]:
        free = row.get("received_for_free")
        steam = row.get("steam_purchase")
        if free is True or free == 1:
            return PURCHASE_FREE
        if steam is None or pd.isna(steam):
            return None
        return PURCHASE_STEAM if bool(steam) else PURCHASE_OTHER

    if reviews.empty:
        return pd.Series(dtype="object")
    return reviews.apply(pick, axis=1).astype("object")


def boolean_segment(
    reviews: pd.DataFrame, column: str, true_label: str, false_label: str,
) -> pd.Series:
    """真偽値の列を2つの区分名にする。列が無い・欠損の行は None."""
    if column not in reviews.columns:
        return pd.Series(None, index=reviews.index, dtype="object")
    values = reviews[column]
    out = pd.Series(None, index=reviews.index, dtype="object")
    known = values.notna()
    out[known] = values[known].map(lambda v: true_label if bool(v) else false_label)
    return out


@dataclass
class SegmentDefinition:
    """セグメントの種類（UIの選択肢）."""

    key: str
    label: str
    order: List[str]
    values: pd.Series


def available_segments(
    reviews: pd.DataFrame, playtime_bins: Sequence[float] = DEFAULT_PLAYTIME_BINS,
) -> List[SegmentDefinition]:
    """データに値があるセグメントの種類だけを返す（P1-1 で取得できたものだけ）."""
    candidates = [
        SegmentDefinition("playtime", "プレイ時間", playtime_labels(playtime_bins),
                          assign_playtime_segments(reviews, playtime_bins)),
        SegmentDefinition("purchase", "購入形態", list(PURCHASE_CATEGORIES),
                          assign_purchase_category(reviews)),
        SegmentDefinition("early_access", "早期アクセス", ["早期アクセス中のレビュー", "正式リリース後のレビュー"],
                          boolean_segment(reviews, "written_during_early_access",
                                          "早期アクセス中のレビュー", "正式リリース後のレビュー")),
        SegmentDefinition("steam_deck", "Steam Deck", ["Steam Deck 主体", "それ以外"],
                          boolean_segment(reviews, "primarily_steam_deck", "Steam Deck 主体", "それ以外")),
    ]
    return [c for c in candidates if c.values.notna().any()]


# ---------------------------------------------------------------------------
# セグメント比較
# ---------------------------------------------------------------------------
@dataclass
class SegmentResult:
    """セグメント比較の結果.

    summary: segment, n_reviews, positive, positive_rate（件数不足なら None）
    by_aspect: segment, aspect_id, name, n_reviews, total, positive, positive_rate（件数不足なら None）,
               mention_rate（セグメント内のレビューのうちその項目に言及した割合 %）, is_reference
    行はセグメントの order 順。0件のセグメントも行として残す。
    """

    summary: pd.DataFrame
    by_aspect: pd.DataFrame
    unassigned: int


def segment_comparison(
    reviews: pd.DataFrame,
    mentions: pd.DataFrame,
    aspects: Iterable[Dict[str, Any]],
    segments: pd.Series,
    order: Sequence[str],
    min_reliable: int = MIN_RELIABLE_MENTIONS,
) -> SegmentResult:
    """セグメントごとに、全体好評率と項目別の好評率・言及率を集計する.

    Args:
        reviews: レビュー一覧（recommendationid, voted_up）。
        mentions: 分類結果（共通形式）。
        aspects: 項目定義（id, name）。
        segments: reviews と同じ index の区分名（None は「区分なし」として除外）。
        order: 表示するセグメントの順。データに無いセグメントも0件の行として出す。
        min_reliable: 好評率を出す最小件数（既定 30）。

    Returns:
        SegmentResult。unassigned は区分が決まらず除外したレビュー数。
    """
    aspects = list(aspects)
    summary_rows: List[Dict[str, Any]] = []
    aspect_rows: List[Dict[str, Any]] = []
    for segment in order:
        sub = reviews[segments == segment]
        result = aggregate(sub, mentions, aspects, min_reliable)
        n = result.review_count
        summary_rows.append({
            "segment": segment,
            "n_reviews": n,
            "positive": result.positive_reviews,
            "positive_rate": result.overall_positive_rate if n >= min_reliable else None,
        })
        for _, row in result.summary.iterrows():
            total = int(row["total"])
            aspect_rows.append({
                "segment": segment,
                "aspect_id": row["id"],
                "name": row["name"],
                "n_reviews": n,
                "total": total,
                "positive": int(row["positive"]),
                "positive_rate": row["positive_rate"] if total >= min_reliable else None,
                "mention_rate": round(total / n * 100, 1) if n > 0 else None,
                "is_reference": total < min_reliable,
            })
    return SegmentResult(
        summary=pd.DataFrame(summary_rows, columns=["segment", "n_reviews", "positive", "positive_rate"]),
        by_aspect=pd.DataFrame(aspect_rows, columns=[
            "segment", "aspect_id", "name", "n_reviews", "total", "positive",
            "positive_rate", "mention_rate", "is_reference",
        ]),
        unassigned=int(segments.isna().sum()),
    )


# ---------------------------------------------------------------------------
# フィルタ
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReviewFilter:
    """取得済みレビューの絞り込み条件（None は「絞り込まない」）.

    期間は日本時間の日付で、開始日・終了日とも含む。
    """

    start_date: Optional[date] = None
    end_date: Optional[date] = None
    playtime_segments: Optional[Tuple[str, ...]] = None
    purchase_categories: Optional[Tuple[str, ...]] = None
    playtime_bins: Tuple[float, ...] = DEFAULT_PLAYTIME_BINS

    def to_dict(self) -> Dict[str, Any]:
        """メタデータ（JSON）に記録する形にする."""
        return {
            "start_date_jst": self.start_date.isoformat() if self.start_date else None,
            "end_date_jst": self.end_date.isoformat() if self.end_date else None,
            "playtime_segments": list(self.playtime_segments) if self.playtime_segments is not None else None,
            "playtime_bins_hours": list(self.playtime_bins),
            "playtime_basis": "playtime_at_review（取得できない行は playtime_forever）",
            "purchase_categories": list(self.purchase_categories) if self.purchase_categories is not None else None,
        }

    def cache_key(self) -> str:
        """キャッシュのキーに使う文字列."""
        import json

        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)


def apply_filter(reviews: pd.DataFrame, flt: ReviewFilter) -> pd.DataFrame:
    """条件に合うレビューだけを返す（取得済みデータを絞り込むだけで、APIは呼ばない）.

    プレイ時間・購入形態で絞り込む場合、その値が取得できないレビューは除外する。
    """
    mask = pd.Series(True, index=reviews.index)
    if flt.start_date is not None or flt.end_date is not None:
        dates = to_jst_dates(reviews["timestamp_created"])
        if flt.start_date is not None:
            mask &= dates.map(lambda d: d is not None and d >= flt.start_date)
        if flt.end_date is not None:
            mask &= dates.map(lambda d: d is not None and d <= flt.end_date)
    if flt.playtime_segments is not None:
        segs = assign_playtime_segments(reviews, flt.playtime_bins)
        mask &= segs.isin(flt.playtime_segments)
    if flt.purchase_categories is not None:
        mask &= assign_purchase_category(reviews).isin(flt.purchase_categories)
    return reviews[mask.astype(bool)]
