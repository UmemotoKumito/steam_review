"""複数タイトルの比較（並列取得の実行と、比較表の組み立て）.

取得は AppID ごとに独立している（cursor がタイトルごとに別）ため、タイトル単位で並列に取得する。
UI（Streamlit等）に依存しない純粋なロジック層として設計している。

並列化の方式:
    concurrent.futures のスレッドで十分と判断した。待ち時間の大半は、各タイトル内で意図的に入れている
    リクエスト間隔（0.5秒）と Steam の応答待ち（I/O）で、CPU処理ではない。同時実行数を2〜3に絞れば
    全体でも毎秒3リクエスト程度に収まる。asyncio/aiohttp に移ると _request_with_retry の書き直しと
    依存の追加が必要になる一方、この規模では速度上の利点がない。
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Dict, Generic, List, Optional, Sequence, TypeVar

import pandas as pd

from core.aggregator import AggregationResult, to_jst_dates, wilson_interval

# 同時に取得するタイトル数の上限（Steam API への負荷を抑えるため小さくする）
MAX_PARALLEL_TITLES = 3
MIN_TITLES = 2
MAX_TITLES = 5

T = TypeVar("T")
R = TypeVar("R")


# ---------------------------------------------------------------------------
# 並列実行
# ---------------------------------------------------------------------------
@dataclass
class Outcome(Generic[T, R]):
    """1件分の実行結果。成功なら value、失敗なら error が入る."""

    item: T
    value: Optional[R] = None
    error: Optional[BaseException] = None

    @property
    def ok(self) -> bool:
        return self.error is None


def run_parallel(
    items: Sequence[T],
    fn: Callable[[T], R],
    max_workers: int = MAX_PARALLEL_TITLES,
    on_done: Optional[Callable[[Outcome[T, R]], None]] = None,
) -> List[Outcome[T, R]]:
    """items それぞれに fn を並列に実行する。1件が例外を出しても、他の件は続ける.

    Args:
        items: 処理対象（AppID など）。
        fn: 1件を処理する関数。
        max_workers: 同時実行数の上限（1〜MAX_PARALLEL_TITLES に丸める）。
        on_done: 1件終わるごとに呼ぶ関数（進捗表示用。呼び出し元のスレッドで実行する）。

    Returns:
        items と同じ順の Outcome のリスト。
    """
    workers = max(1, min(int(max_workers), MAX_PARALLEL_TITLES, max(len(items), 1)))
    outcomes: List[Optional[Outcome[T, R]]] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="title-fetch") as pool:
        futures = {pool.submit(fn, item): i for i, item in enumerate(items)}
        pending = set(futures)
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                i = futures[future]
                try:
                    outcome = Outcome(items[i], value=future.result())
                except Exception as exc:  # noqa: BLE001  1件の失敗で全体を止めない
                    outcome = Outcome(items[i], error=exc)
                outcomes[i] = outcome
                if on_done is not None:
                    on_done(outcome)
    return [o for o in outcomes if o is not None]


def parse_title_inputs(
    text: str, extract: Callable[[str], Optional[str]],
) -> tuple[List[str], List[str], List[str]]:
    """改行・カンマ区切りの入力を AppID のリストにする.

    Returns:
        (AppID のリスト（重複を除き入力順）, 読み取れなかった入力, 重複して除いた AppID)
    """
    app_ids: List[str] = []
    invalid: List[str] = []
    duplicates: List[str] = []
    for raw in [p.strip() for p in text.replace(",", "\n").splitlines()]:
        if not raw:
            continue
        app_id = extract(raw)
        if not app_id:
            invalid.append(raw)
        elif app_id in app_ids:
            duplicates.append(app_id)
        else:
            app_ids.append(app_id)
    return app_ids, invalid, duplicates


# ---------------------------------------------------------------------------
# タイトルごとの結果
# ---------------------------------------------------------------------------
@dataclass
class TitleAnalysis:
    """1タイトルの取得・集計結果."""

    app_id: str
    name: str
    language: str
    aggregation: AggregationResult
    reviews: List[Dict[str, Any]] = field(repr=False)
    total_reviews_on_steam: Optional[int] = None
    metadata: Any = None

    @property
    def fetched_count(self) -> int:
        return len(self.reviews)

    def date_range(self) -> tuple[Optional[date], Optional[date]]:
        """取得したレビューの投稿日（日本時間）の最古・最新."""
        dates = [d for d in to_jst_dates(pd.Series([r.get("timestamp_created") for r in self.reviews]))
                 if d is not None and not pd.isna(d)]
        return (min(dates), max(dates)) if dates else (None, None)


def unique_labels(titles: Sequence[TitleAnalysis]) -> List[str]:
    """グラフの凡例用のタイトル名（同名があれば AppID を付けて区別する）."""
    names = [t.name for t in titles]
    return [f"{t.name}（{t.app_id}）" if names.count(t.name) > 1 else t.name for t in titles]


def build_overview_table(titles: Sequence[TitleAnalysis]) -> pd.DataFrame:
    """全体好評率・取得件数・取得期間の比較表.

    Returns:
        title, app_id, language, fetched_count, total_reviews_on_steam, positive_reviews,
        positive_rate, ci_lower, ci_upper, oldest_date, newest_date, period_days 列のDataFrame。
    """
    rows = []
    for label, t in zip(unique_labels(titles), titles):
        agg = t.aggregation
        lower, upper = wilson_interval(agg.positive_reviews, agg.review_count) if agg.review_count else (None, None)
        oldest, newest = t.date_range()
        rows.append({
            "title": label,
            "app_id": t.app_id,
            "language": t.language,
            "fetched_count": t.fetched_count,
            "total_reviews_on_steam": t.total_reviews_on_steam,
            "positive_reviews": agg.positive_reviews,
            "positive_rate": agg.overall_positive_rate,
            "ci_lower": round(lower * 100, 1) if lower is not None else None,
            "ci_upper": round(upper * 100, 1) if upper is not None else None,
            "oldest_date": oldest.isoformat() if oldest else None,
            "newest_date": newest.isoformat() if newest else None,
            "period_days": (newest - oldest).days + 1 if oldest and newest else None,
        })
    return pd.DataFrame(rows)


def build_aspect_table(titles: Sequence[TitleAnalysis]) -> pd.DataFrame:
    """タイトル×項目の縦長の表（core.aggregator の summary を並べたもの）.

    Returns:
        title, app_id, overall_positive_rate と、aggregator.SUMMARY_COLUMNS の列を持つDataFrame。
    """
    frames = []
    for label, t in zip(unique_labels(titles), titles):
        s = t.aggregation.summary.copy()
        s.insert(0, "overall_positive_rate", t.aggregation.overall_positive_rate)
        s.insert(0, "app_id", t.app_id)
        s.insert(0, "title", label)
        frames.append(s)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def comparison_caveats(overview: pd.DataFrame) -> List[str]:
    """タイトル間で取得条件が揃っていないことの注意書きを作る."""
    notes: List[str] = []
    if overview.empty:
        return notes
    counts = overview["fetched_count"]
    if counts.nunique() > 1:
        notes.append(
            f"取得件数がタイトルごとに異なります（{counts.min():,}〜{counts.max():,} 件）。"
            "件数が少ないタイトルほど信頼区間が広くなります。"
        )
    spans = overview["period_days"].dropna()
    if not spans.empty and spans.max() > 0 and spans.min() / spans.max() < 0.5:
        notes.append(
            f"取得期間の長さが大きく異なります（{int(spans.min()):,}〜{int(spans.max()):,} 日）。"
            "どのタイトルも「最新N件」のため、レビューの多い新作ほど短い期間、旧作ほど長い期間のレビューになります。"
        )
    if overview["oldest_date"].nunique() > 1 or overview["newest_date"].nunique() > 1:
        notes.append(
            "取得期間が重なっていない場合、発売直後と発売から数年後のように、時期の違うレビュー同士の比較になります。"
        )
    return notes
