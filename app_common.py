"""複数ページ（app_live.py / pages/*.py）で共有するStreamlit層の部品.

st.cache_data は関数の定義場所ごとにキャッシュが分かれるため、
各ページが同じ取得結果を使えるよう、キャッシュ付きの取得関数はここに1つだけ定義する。
（ページから app_live を import すると別の関数として扱われ、同じゲームを再取得してしまう）
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from core import steam_client
from core.aggregator import AggregationResult, aggregate
from core.annotation import NONE_ASPECT
from core.evaluation import PredictFn
from core.keyword_classifier import ASPECT_DEFINITIONS, classify_reviews, predict_sentences
from core.memory_cache import TTLCache
from core.steam_client import FILTER_RECENT, PURCHASE_TYPE_ALL, REVIEW_TYPE_ALL

# レビュー取得条件（APIへの指定とメタデータの記録に同じ値を使う）
REVIEW_FILTER = FILTER_RECENT
REVIEW_TYPE = REVIEW_TYPE_ALL
PURCHASE_TYPE = PURCHASE_TYPE_ALL

# 取得時刻はサーバーのローカル時刻（Streamlit CloudではUTC）に依存させず日本時間で記録する
JST = ZoneInfo("Asia/Tokyo")

# メインページで最後に分析した条件（他のページの既定値に使う）
LAST_ANALYSIS_KEY = "last_analysis"

LANGUAGE_OPTIONS: Dict[str, str] = {
    "日本語のみ (japanese)": "japanese",
    "全言語 (all)": "all",
    "英語のみ (english)": "english",
}

# ラベル付け・評価ページで共有する session_state のキー
LABELS_KEY = "annotation_labels"

# 評価ページで比較する分類器（表示名 → 予測関数）。
# 予測関数は sample_id, sentence, review_voted_up 列のDataFrameを受け取り、
# sample_id, pred_aspects, pred_polarity 列のDataFrameを返す（core.evaluation の形式）。
# 埋め込み方式（ロードマップ1）を実装したら、ここに1行追加すれば同じラベルで比較できる。
EVALUATION_CLASSIFIERS: Dict[str, PredictFn] = {
    "キーワード方式 (keyword-v0)": predict_sentences,
}

POLARITY_JA: Dict[str, str] = {"positive": "好評", "negative": "不評", "neutral": "中立"}

_ASPECT_NAMES: Dict[str, str] = {a["id"]: a["name"] for a in ASPECT_DEFINITIONS}


def get_gemini_api_key() -> Optional[str]:
    """Gemini の APIキーを st.secrets["GEMINI_API_KEY"]、なければ環境変数 GEMINI_API_KEY から読む.

    どちらにもなければ None（AI要約だけを止め、アプリの他の部分はそのまま動かす）。
    """
    try:
        value = st.secrets.get("GEMINI_API_KEY")
    except Exception:  # noqa: BLE001  secrets.toml が無い環境では例外になる
        value = None
    value = value or os.environ.get("GEMINI_API_KEY")
    return value.strip() if isinstance(value, str) and value.strip() else None


def analyze_reviews_keyword_mode(
    reviews: List[Dict[str, Any]],
) -> Tuple[AggregationResult, Dict[str, pd.DataFrame], pd.DataFrame]:
    """キーワード方式で分類し、core.aggregator で項目別の指標を集計する（メイン・比較ページで共通）.

    Args:
        reviews: normalize_review() 済みのレビューのリスト。

    Returns:
        (集計結果, 項目ID → 該当レビューのDataFrame, 分類結果（core.aggregator の共通形式）)。
    """
    mentions, matched_by_aspect = classify_reviews(reviews, ASPECT_DEFINITIONS)
    review_index = (
        pd.DataFrame(reviews)[["recommendationid", "voted_up"]]
        if reviews
        else pd.DataFrame(columns=["recommendationid", "voted_up"])
    )
    return aggregate(review_index, mentions, ASPECT_DEFINITIONS), matched_by_aspect, mentions


def aspect_name(aspect_id: str) -> str:
    """項目IDを表示名にする（"none" は「該当なし」、平均の行も日本語にする）."""
    if aspect_id == NONE_ASPECT:
        return "該当なし"
    return {"macro": "マクロ平均", "micro": "マイクロ平均"}.get(
        aspect_id, _ASPECT_NAMES.get(aspect_id, aspect_id)
    )


# ---------------------------------------------------------------------------
# キャッシュ層（Supabase導入時はここを core/cache.py の呼び出しへ差し替え）
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def cached_fetch_app_details(app_id: str, language: str = "japanese") -> Dict[str, Any]:
    """ゲーム基本情報を1時間キャッシュ付きで取得する."""
    # テストで差し替えられるよう、関数はモジュール属性として参照する
    return steam_client.fetch_app_details(app_id=app_id, language=language)


FetchResult = Tuple[List[Dict[str, Any]], Dict[str, Any], datetime, datetime]
REVIEW_CACHE_TTL_SEC = 3600


@st.cache_resource
def _review_cache() -> TTLCache:
    """取得結果のキャッシュ（プロセス内で1つ。全セッション・全ページで共有）.

    st.cache_data の関数の中からは進捗を表示できず、外からキャッシュの有無も調べられないため、
    取得結果は TTLCache で明示的に持つ。キャッシュにあれば即座に返し、なければ進捗を表示しながら取得する。
    """
    return TTLCache(ttl_sec=REVIEW_CACHE_TTL_SEC, max_entries=20)


def _review_cache_key(app_id: str, language: str, max_reviews: int) -> Tuple[str, str, int]:
    return (str(app_id), language, int(max_reviews))


def is_reviews_cached(app_id: str, language: str = "japanese", max_reviews: int = 1500) -> bool:
    """取得結果がキャッシュにあるか（あれば進捗表示を出さずにすぐ表示できる）."""
    return _review_cache_key(app_id, language, max_reviews) in _review_cache()


def cached_fetch_reviews(
    app_id: str,
    language: str = "japanese",
    max_reviews: int = 1500,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    partial_callback: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
) -> FetchResult:
    """最新レビューを1時間キャッシュ付きで取得する.

    キャッシュにあれば即座に返す（コールバックは呼ばない）。なければ取得し、1ページ（最大100件）ごとに
    progress_callback(取得件数, 上限) と partial_callback(取得済みのレビュー) を呼ぶ。
    同じ条件の取得が別のスレッド・セッションで同時に走らないよう、キーごとにロックする。

    Returns:
        (レビューのリスト, query_summary, 取得開始時刻, 取得終了時刻)。時刻はUTCのタイムゾーン付き。
        レビューは呼び出し側が書き換えてもキャッシュに影響しないよう、各レビューの辞書をコピーして返す。
    """

    def fetch() -> FetchResult:
        started_at = datetime.now(timezone.utc)
        # テストで差し替えられるよう、関数はモジュール属性として参照する
        reviews, summary = steam_client.fetch_reviews(
            app_id=app_id,
            language=language,
            max_reviews=max_reviews,
            interval_sec=0.5,
            progress_callback=progress_callback,
            partial_callback=partial_callback,
            review_filter=REVIEW_FILTER,
            review_type=REVIEW_TYPE,
            purchase_type=PURCHASE_TYPE,
        )
        finished_at = datetime.now(timezone.utc)
        return reviews, summary, started_at, finished_at

    reviews, summary, started_at, finished_at = _review_cache().get_or_compute(
        _review_cache_key(app_id, language, max_reviews), fetch,
    )
    return [dict(r) for r in reviews], dict(summary), started_at, finished_at


@st.cache_data(ttl=3600, show_spinner=False)
def cached_search_store(term: str) -> List[Dict[str, Any]]:
    """ゲーム名でSteamストアを検索する（同じ検索語は1時間キャッシュ）."""
    return steam_client.search_store(term)


def clear_all_caches() -> None:
    """取得結果・検索結果・集計など、すべてのキャッシュを捨てる."""
    st.cache_data.clear()
    _review_cache().clear()


# ---------------------------------------------------------------------------
# ページ間の受け渡し
# ---------------------------------------------------------------------------
def remember_last_analysis(app_id: str, language: str, max_reviews: int) -> None:
    """メインページで分析した条件を session_state に残す（他のページの既定値にする）."""
    st.session_state[LAST_ANALYSIS_KEY] = {
        "app_id": app_id,
        "language": language,
        "max_reviews": int(max_reviews),
    }


def get_last_analysis() -> Optional[Dict[str, Any]]:
    """メインページで最後に分析した条件を返す。まだ分析していなければ None."""
    return st.session_state.get(LAST_ANALYSIS_KEY)
