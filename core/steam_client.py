from __future__ import annotations

"""Steam Store / Review API クライアントモジュール.

URLからのAppID抽出、ゲーム基本情報の取得、最新レビューの逐次取得を担当する。
UI（Streamlit等）に依存しない純粋なロジック層として設計している。

Note:
    2026年10月22日に従来の store.steampowered.com/appreviews/{appid}?json=1 が廃止されたため、
    レビュー取得には公式後継APIである IUserReviewsService/GetAppReviews/v1/ を使用する。
"""


import html
import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

STEAM_APPDETAILS_URL = "https://store.steampowered.com/api/appdetails"
<<<<<<< HEAD
# ストアの検索API（2026-11 に実際に呼び出して確認）:
#   GET ?term=<検索語>&l=<言語>&cc=<国>  →  {"total": n, "items": [{"type": "app", "id", "name", "tiny_image", ...}]}
#   1回で最大10件。l=japanese, cc=JP なら日本語名・英語名・略称（例: モンハン）のどれでも候補が返る
=======
>>>>>>> 439e9bcf01b3b1cf14e191660259bebba5a285b8
STEAM_STORE_SEARCH_URL = "https://store.steampowered.com/api/storesearch/"
STEAM_REVIEWS_API_URL = (
    "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
)
STEAM_HEADER_CDN_URL = (
    "https://shared.fastly.steamstatic.com/store_item_assets/steam/apps/{app_id}/header.jpg"
)

# IUserReviewsService Enum 定数
FILTER_HELPFUL = 0
FILTER_RECENT = 1
FILTER_UPDATED = 2
FILTER_FUNNY = 3

REVIEW_TYPE_ALL = 0
REVIEW_TYPE_POSITIVE = 1
REVIEW_TYPE_NEGATIVE = 2

PURCHASE_TYPE_STEAM = 0
PURCHASE_TYPE_ALL = 1
PURCHASE_TYPE_NON_STEAM = 2

# データセットのメタデータに残すための、Enum値→名前の対応
REVIEW_FILTER_NAMES = {
    FILTER_HELPFUL: "helpful",
    FILTER_RECENT: "recent",
    FILTER_UPDATED: "updated",
    FILTER_FUNNY: "funny",
}
REVIEW_TYPE_NAMES = {
    REVIEW_TYPE_ALL: "all",
    REVIEW_TYPE_POSITIVE: "positive",
    REVIEW_TYPE_NEGATIVE: "negative",
}
PURCHASE_TYPE_NAMES = {
    PURCHASE_TYPE_STEAM: "steam",
    PURCHASE_TYPE_ALL: "all",
    PURCHASE_TYPE_NON_STEAM: "non_steam",
}

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
}

# ストア詳細APIで年齢確認ページに飛ばされるのを防ぐCookie
AGE_GATE_COOKIES = {
    "birthtime": "568022401",
    "lastagecheckage": "1-0-1988",
    "mature_content": "1",
    "wants_mature_content": "1",
}

# /app/12345/ や /agecheck/app/12345/、数字のみの入力に対応
_APP_ID_URL_PATTERN = re.compile(r"/app/(\d+)(?:/|\?|$)")
_APP_ID_DIGITS_PATTERN = re.compile(r"^\d+$")

# 例外メッセージ・ログに出るURLから APIキー（key=...）を伏せるためのパターン
_API_KEY_QUERY_PATTERN = re.compile(r"([?&]key=)[^&\s'\"#]+", re.IGNORECASE)


class SteamAPIError(Exception):
    """Steam APIへのリクエスト失敗時に送出する例外."""


def _mask_api_key(text: str) -> str:
    """文字列中のURLクエリに含まれる key パラメータの値を *** に置き換える.

    Args:
        text: 例外メッセージなど、クエリ付きURLを含み得る文字列。

    Returns:
        key の値をマスクした文字列。
    """
    return _API_KEY_QUERY_PATTERN.sub(r"\1***", text)


def _build_client_error_message(status_code: int, url: str, uses_api_key: bool) -> str:
    """429以外の4xxエラーに対し、次の対処が分かるメッセージを組み立てる.

    Args:
        status_code: HTTPステータスコード（400〜499、429を除く）。
        url: リクエスト先URL（クエリなし）。
        uses_api_key: リクエストに STEAM_API_KEY を付与していたかどうか。

    Returns:
        UIにそのまま表示できる日本語のエラーメッセージ。
    """
    base = f"Steam APIがエラーを返しました (HTTP {status_code}, URL: {url})。"
    if status_code in (401, 403):
        if uses_api_key:
            return (
                base + "アクセスが拒否されました。環境変数 STEAM_API_KEY が正しいか確認するか、"
                "STEAM_API_KEY を外して匿名で再度お試しください。"
            )
        return base + "アクセスが拒否されました。時間をおいて再度お試しください。"
    if status_code == 404:
        return base + "指定したAppIDのデータが見つかりません。URLまたはAppIDを確認してください。"
    return base + "リクエスト内容（AppID・言語設定など）を確認してから再度お試しください。"


def _create_session() -> requests.Session:
    """年齢確認Cookieと共通ヘッダーを設定したSessionを生成する."""
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    session.cookies.update(AGE_GATE_COOKIES)
    return session


def extract_app_id(url_or_id: str) -> Optional[str]:
    """SteamストアURLまたは数字文字列からAppIDを抽出する.

    対応形式:
        - https://store.steampowered.com/app/2246340/Monster_Hunter_Wilds/
        - https://store.steampowered.com/agecheck/app/2246340/
        - https://store.steampowered.com/app/2246340
        - 2246340

    Args:
        url_or_id: ストアページURLまたはAppID文字列。

    Returns:
        抽出できたAppID文字列。抽出できない場合はNone。
    """
    if not url_or_id:
        return None

    text = url_or_id.strip()
    if _APP_ID_DIGITS_PATTERN.match(text):
        return text

    match = _APP_ID_URL_PATTERN.search(text)
    if match:
        return match.group(1)

    return None


def search_store(
    term: str,
    language: str = "japanese",
    country: str = "JP",
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """ゲーム名でSteamストアを検索し、候補を返す（日本語名・英語名どちらでも可）.

    Args:
        term: 検索語（ゲーム名）。
        language: 表示言語（既定 "japanese"。候補名がこの言語で返る）。
        country: 国コード（価格表示の地域。既定 "JP"）。
        limit: 返す最大件数（API の上限は10件）。

    Returns:
        {"app_id", "name", "image", "header_image", "price"} の辞書のリスト。
        ゲーム本体（type="app"）だけを返す。該当なしなら空リスト。

    Raises:
        SteamAPIError: 検索APIの呼び出しに失敗した場合。
    """
    term = (term or "").strip()
    if not term:
        return []
    with _create_session() as session:
        data = _request_with_retry(
            session,
            STEAM_STORE_SEARCH_URL,
            params={"term": term, "l": language, "cc": country},
            max_retries=2,
        )
    results: List[Dict[str, Any]] = []
    for item in data.get("items", []) or []:
        if not isinstance(item, dict) or item.get("type") != "app" or item.get("id") is None:
            continue
        app_id = str(item["id"])
        price = item.get("price") or {}
        final = price.get("final")
        currency = price.get("currency", "")
        price_text = (
            f"{final / 100:,.0f} {currency}" if isinstance(final, (int, float)) and currency == "JPY"
            else (f"{final / 100:,.2f} {currency}" if isinstance(final, (int, float)) else "無料 / 価格情報なし")
        )
        results.append({
            "app_id": app_id,
            "name": item.get("name") or f"Steam App {app_id}",
            "image": item.get("tiny_image") or "",
            "header_image": STEAM_HEADER_CDN_URL.format(app_id=app_id),
            "price": price_text,
        })
        if len(results) >= limit:
            break
    return results


def _request_with_retry(
    session: requests.Session,
    url: str,
    params: Dict[str, Any],
    timeout: float = 20.0,
    max_retries: int = 3,
    base_backoff: float = 1.5,
) -> Dict[str, Any]:
    """429/5xxや空レスポンス・一時的な通信エラーに対してリトライ付きでJSONを取得する.

    429以外の4xxはリトライしても結果が変わらないため即座に失敗させる。
    例外メッセージに含まれるURLの key パラメータは *** にマスクする。

    Args:
        session: 共通ヘッダー・Cookie設定済みのSession。
        url: リクエスト先URL（クエリなし）。
        params: クエリパラメータ。STEAM_API_KEY を使う場合は "key" を含む。
        timeout: 1リクエストあたりのタイムアウト秒数。
        max_retries: 初回を除く最大リトライ回数。
        base_backoff: 指数バックオフの基準秒数。

    Returns:
        レスポンスJSON（dict）。

    Raises:
        SteamAPIError: リトライしても取得できない場合、または429以外の4xxの場合。
    """
    last_error: Optional[Exception] = None
    uses_api_key = bool(params.get("key"))

    for attempt in range(max_retries + 1):
        try:
            response = session.get(
                url,
                params=params,
                timeout=timeout,
            )

            # レート制限(429)や一時的なサーバーエラー(5xx)はバックオフして再試行
            if response.status_code == 429 or 500 <= response.status_code < 600:
                if attempt < max_retries:
                    retry_after = response.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        wait_sec = float(retry_after)
                    else:
                        wait_sec = base_backoff * (2 ** attempt)
                    time.sleep(min(wait_sec, 30.0))
                    continue
                raise SteamAPIError(
                    f"Steam APIがエラーを返しました (HTTP {response.status_code}, URL: {url})"
                )

            # 429以外の4xxはリトライしても改善しないため即座に失敗させる
            if 400 <= response.status_code < 500:
                raise SteamAPIError(
                    _build_client_error_message(response.status_code, url, uses_api_key)
                )

            response.raise_for_status()

            body_text = (response.text or "").strip()
            if not body_text:
                last_error = ValueError(
                    f"空のレスポンスが返されました (HTTP {response.status_code}, URL: {url})"
                )
                if attempt < max_retries:
                    time.sleep(min(base_backoff * (2 ** attempt), 15.0))
                    continue
                raise SteamAPIError(str(last_error))

            try:
                parsed = response.json()
            except ValueError as json_exc:
                content_type = response.headers.get("Content-Type", "unknown")
                preview = body_text[:120].replace("\n", " ")
                last_error = ValueError(
                    f"JSON以外のレスポンスを受信しました "
                    f"(HTTP {response.status_code}, Content-Type: {content_type}, "
                    f"URL: {url}, 先頭: {preview!r})"
                )
                if attempt < max_retries:
                    time.sleep(min(base_backoff * (2 ** attempt), 15.0))
                    continue
                raise SteamAPIError(str(last_error)) from json_exc

            if not isinstance(parsed, dict):
                raise SteamAPIError(
                    f"想定外のJSON形式を受信しました (type={type(parsed).__name__}, URL: {url})"
                )

            return parsed

        except SteamAPIError:
            raise
        except requests.RequestException as exc:
            last_error = exc
            if attempt < max_retries:
                wait_sec = base_backoff * (2 ** attempt)
                time.sleep(min(wait_sec, 15.0))
                continue
            # requests の例外文字列にはクエリ付きURL（key=...）が入るためマスクする。
            # 元例外を __cause__ に残すとトレースバック経由でキーが漏れるため from None で切る
            raise SteamAPIError(
                f"Steam APIへの接続に失敗しました ({url}): {_mask_api_key(str(exc))}"
            ) from None

    raise SteamAPIError(
        f"Steam APIのリクエストに失敗しました ({url}): {_mask_api_key(str(last_error))}"
    )


def _call_get_app_reviews(
    session: requests.Session,
    app_id: str,
    language: str = "japanese",
    num_per_page: int = 100,
    cursor: str = "*",
    review_filter: int = FILTER_RECENT,
    review_type: int = REVIEW_TYPE_ALL,
    purchase_type: int = PURCHASE_TYPE_ALL,
    day_range: Optional[int] = None,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """公式新API IUserReviewsService/GetAppReviews/v1/ を呼び出す.

    APIキーなし（匿名）で呼び出し可能。環境変数 STEAM_API_KEY がある場合は自動で付与する。
    """
    try:
        app_id_int = int(app_id)
    except (TypeError, ValueError) as exc:
        raise SteamAPIError(f"無効なAppIDです: {app_id!r}") from exc

    query: Dict[str, Any] = {
        "appid": app_id_int,
        "filter": review_filter,
        "languages": [language] if language else ["all"],
        "review_type": review_type,
        "purchase_type": purchase_type,
        "num_per_page": max(1, min(100, int(num_per_page))),
        "cursor": cursor,
    }
    if review_filter == FILTER_HELPFUL and day_range is not None:
        query["day_range"] = min(max(int(day_range), 1), 365)

    params: Dict[str, Any] = {
        "input_json": json.dumps(query, ensure_ascii=False),
    }
    api_key = os.environ.get("STEAM_API_KEY", "").strip()
    if api_key:
        params["key"] = api_key

    payload = _request_with_retry(
        session,
        STEAM_REVIEWS_API_URL,
        params=params,
        max_retries=max_retries,
    )

    # Service Interface のレスポンスは {"response": {...}} でラップされる
    if isinstance(payload.get("response"), dict):
        return payload["response"]
    return payload


def fetch_app_details(app_id: str, language: str = "japanese") -> Dict[str, Any]:
    """ゲームの基本情報（タイトル・画像・総合評価サマリー等）を取得する.

    Args:
        app_id: SteamのAppID。
        language: 表示言語（既定: "japanese"）。

    Returns:
        ゲーム基本情報とレビュー総合評価を含む辞書。
    """
    data: Dict[str, Any] = {}
    appdetails_warning: Optional[str] = None
    query_summary: Dict[str, Any] = {}
    appreviews_error: Optional[Exception] = None

    store_lang = "japanese" if language == "all" else language

    with _create_session() as session:
        # 1. ストア基本情報の取得（失敗してもアプリ全体を止めずフォールバック）
        try:
            detail_json = _request_with_retry(
                session,
                STEAM_APPDETAILS_URL,
                params={"appids": app_id, "l": store_lang, "cc": "jp"},
                max_retries=2,
            )
            app_entry = detail_json.get(str(app_id), {})
            if isinstance(app_entry, dict) and app_entry.get("success"):
                data = app_entry.get("data", {}) or {}
            else:
                appdetails_warning = (
                    f"ストア詳細情報が取得できませんでした（AppID={app_id}）。"
                )
        except SteamAPIError as exc:
            appdetails_warning = f"ストア詳細APIの取得をスキップしました: {exc}"

        time.sleep(0.3)

        # 2. 新レビューAPIから対象言語の総合評価サマリーを取得（1ページ目のみ返却）
        try:
            resp_data = _call_get_app_reviews(
                session=session,
                app_id=app_id,
                language=language,
                num_per_page=1,
                cursor="*",
                review_filter=FILTER_RECENT,
                review_type=REVIEW_TYPE_ALL,
                purchase_type=PURCHASE_TYPE_ALL,
                max_retries=3,
            )
            query_summary = resp_data.get("query_summary", {}) or {}
        except SteamAPIError as exc:
            appreviews_error = exc

    if not data and appreviews_error is not None:
        detail_msg = f" / {appdetails_warning}" if appdetails_warning else ""
        raise SteamAPIError(f"{appreviews_error}{detail_msg}")

    total_reviews = int(query_summary.get("total_reviews", 0) or 0)
    total_positive = int(query_summary.get("total_positive", 0) or 0)
    positive_rate = (
        round((total_positive / total_reviews) * 100, 1) if total_reviews > 0 else None
    )

    short_desc = data.get("short_description", "")
    if not short_desc and appdetails_warning:
        short_desc = f"※ {appdetails_warning} レビュー分析は続行します。"

    return {
        "app_id": str(app_id),
        "name": data.get("name") or f"Steam App {app_id}",
        "header_image": data.get("header_image")
        or STEAM_HEADER_CDN_URL.format(app_id=app_id),
        "short_description": short_desc,
        "developers": data.get("developers", []),
        "publishers": data.get("publishers", []),
        "release_date": (data.get("release_date") or {}).get("date", "不明"),
        "store_url": f"https://store.steampowered.com/app/{app_id}/",
        "language": language,
        # 選択言語の総合評価
        "review_score_desc": query_summary.get("review_score_desc", "データなし"),
        "total_reviews": total_reviews,
        "total_positive": total_positive,
        "total_negative": int(query_summary.get("total_negative", 0) or 0),
        "positive_rate": positive_rate,
    }


# ---------------------------------------------------------------------------
# レビュー1件の正規化
# ---------------------------------------------------------------------------
def _to_int_or_none(value: Any) -> Optional[int]:
    """int に変換する。欠損・変換不能なら None（0 と「データなし」を区別するため）."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _to_float_or_none(value: Any) -> Optional[float]:
    """float に変換する。旧APIでは文字列で返る値もあるため文字列も受け付ける."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_bool_or_none(value: Any) -> Optional[bool]:
    """bool に変換する。欠損なら None."""
    if value is None:
        return None
    return bool(value)


def _minutes_to_hours(minutes: Optional[int]) -> Optional[float]:
    """分を時間（小数第1位）に換算する。欠損なら None."""
    if minutes is None:
        return None
    return round(minutes / 60.0, 1)


def normalize_review(item: Dict[str, Any], default_language: str = "") -> Dict[str, Any]:
    """GetAppReviews/v1 のレビュー1件を、分析用のフラットな辞書に正規化する.

    研究データの匿名性のため author.steamid は保持しない。
    既存キー（review, voted_up, playtime_forever_hours など）は従来どおりの型・既定値を保ち、
    追加フィールドはAPIに値がない場合 None とする（0 と「データなし」を区別するため）。

    Args:
        item: APIレスポンスの reviews 配列の1要素。
        default_language: item に language がない場合に使う言語。

    Returns:
        正規化済みレビュー辞書。プレイ時間は分（playtime_*）と時間（playtime_*_hours）の両方を持つ。
    """
    author = item.get("author", {}) or {}

    playtime_forever = _to_int_or_none(author.get("playtime_forever"))
    playtime_at_review = _to_int_or_none(author.get("playtime_at_review"))
    playtime_last_two_weeks = _to_int_or_none(author.get("playtime_last_two_weeks"))
    developer_response = item.get("developer_response")

    return {
        # ---- 既存キー（名前・型・既定値を変えない） ----
        "recommendationid": str(item.get("recommendationid", "")),
        "review": (item.get("review") or "").strip(),
        "voted_up": bool(item.get("voted_up", False)),
        "timestamp_created": int(item.get("timestamp_created", 0)),
        "playtime_forever_hours": round(float(playtime_forever or 0) / 60.0, 1),
        "votes_up": int(item.get("votes_up", 0)),
        "language": item.get("language", default_language),
        # ---- 追加: レビュー投稿者のプレイ状況（分 / 時間） ----
        "playtime_forever": playtime_forever,
        "playtime_at_review": playtime_at_review,
        "playtime_at_review_hours": _minutes_to_hours(playtime_at_review),
        "playtime_last_two_weeks": playtime_last_two_weeks,
        "playtime_last_two_weeks_hours": _minutes_to_hours(playtime_last_two_weeks),
        "author_num_reviews": _to_int_or_none(author.get("num_reviews")),
        # ---- 追加: レビューのメタデータ ----
        "timestamp_updated": _to_int_or_none(item.get("timestamp_updated")),
        "votes_funny": _to_int_or_none(item.get("votes_funny")),
        "weighted_vote_score": _to_float_or_none(item.get("weighted_vote_score")),
        "comment_count": _to_int_or_none(item.get("comment_count")),
        "steam_purchase": _to_bool_or_none(item.get("steam_purchase")),
        "received_for_free": _to_bool_or_none(item.get("received_for_free")),
        "written_during_early_access": _to_bool_or_none(
            item.get("written_during_early_access")
        ),
        "primarily_steam_deck": _to_bool_or_none(item.get("primarily_steam_deck")),
        # developer_response は返信があるレビューにだけ含まれるため、キーの有無で判定する
        "has_developer_response": bool(developer_response),
    }


def fetch_reviews(
    app_id: str,
    language: str = "japanese",
    max_reviews: int = 1500,
    interval_sec: float = 0.5,
    progress_callback: Optional[Callable[[int, int], None]] = None,
<<<<<<< HEAD
    partial_callback: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
    review_filter: int = FILTER_RECENT,
    review_type: int = REVIEW_TYPE_ALL,
    purchase_type: int = PURCHASE_TYPE_ALL,
=======
    review_filter: int = FILTER_RECENT,
    day_range: int = 365,
>>>>>>> 439e9bcf01b3b1cf14e191660259bebba5a285b8
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """IUserReviewsService/GetAppReviews/v1/ から最新レビューをcursorページ送りで取得する.

    Steam API仕様上、cursorは直前のレスポンスに依存するため逐次取得を行う。
    重複除外（recommendationid基準）、429リトライ、リクエスト間隔制御を備える。

    Args:
        app_id: SteamのAppID。
        language: 取得言語（既定: "japanese"。全言語は "all"）。
        max_reviews: 取得上限件数（既定: 1500件）。
        interval_sec: リクエスト間の待機秒数（既定: 0.5秒）。
<<<<<<< HEAD
        progress_callback: 進捗通知用コールバック fn(fetched_count, max_reviews)。1ページ（最大100件）ごとに呼ぶ。
        partial_callback: 1ページごとに、それまでに取得したレビューのリスト（コピー）を渡すコールバック。
            取得途中の暫定グラフの表示に使う。
        review_filter: 並び順（既定: FILTER_RECENT＝新しい順）。
        review_type: 好評/不評の絞り込み（既定: REVIEW_TYPE_ALL）。
        purchase_type: 購入経路の絞り込み（既定: PURCHASE_TYPE_ALL）。
=======
        progress_callback: 進捗通知用コールバック fn(fetched_count, max_reviews)。
        review_filter: レビューのソート条件（既定: FILTER_RECENT。FILTER_HELPFUL 等を指定可能）。
        day_range: review_filter が FILTER_HELPFUL のときの対象期間（1〜365日、既定: 365）。
>>>>>>> 439e9bcf01b3b1cf14e191660259bebba5a285b8

    Returns:
        (正規化済みレビュー辞書のリスト, query_summary辞書)
    """
    reviews: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    query_summary: Dict[str, Any] = {}

    cursor = "*"
    page_count = 0
    # 無限ループ防止のための最大ページ数ガード
    max_pages = max(1, (max_reviews // 100) + 10)

    with _create_session() as session:
        while len(reviews) < max_reviews and page_count < max_pages:
            remaining = max_reviews - len(reviews)
            num_per_page = min(100, remaining)

            resp_data = _call_get_app_reviews(
                session=session,
                app_id=app_id,
                language=language,
                num_per_page=num_per_page,
                cursor=cursor,
                review_filter=review_filter,
<<<<<<< HEAD
                review_type=review_type,
                purchase_type=purchase_type,
=======
                review_type=REVIEW_TYPE_ALL,
                purchase_type=PURCHASE_TYPE_ALL,
                day_range=day_range,
>>>>>>> 439e9bcf01b3b1cf14e191660259bebba5a285b8
                max_retries=3,
            )

            if not query_summary and isinstance(resp_data.get("query_summary"), dict):
                query_summary = resp_data["query_summary"]

            batch = resp_data.get("reviews", []) or []
            if not batch:
                break

            added_in_page = 0
            for item in batch:
                rec_id = str(item.get("recommendationid", ""))
                if not rec_id or rec_id in seen_ids:
                    continue
                seen_ids.add(rec_id)

                reviews.append(normalize_review(item, default_language=language))
                added_in_page += 1
                if len(reviews) >= max_reviews:
                    break

            page_count += 1
            if progress_callback is not None:
                progress_callback(len(reviews), max_reviews)
            if partial_callback is not None:
                partial_callback(list(reviews))

            next_cursor = resp_data.get("cursor")
            if not next_cursor or next_cursor == cursor or added_in_page == 0:
                break

            cursor = next_cursor
            if len(reviews) < max_reviews and interval_sec > 0:
                time.sleep(interval_sec)

    return reviews, query_summary

def search_steam_games(
    term: str,
    language: str = "japanese",
    country: str = "JP",
) -> List[Dict[str, Any]]:
    """キーワード（またはAppID）でSteamストアを検索し、候補リストを返す."""
    if not term or not term.strip():
        return []

    with _create_session() as session:
        data = _request_with_retry(
            session,
            STEAM_STORE_SEARCH_URL,
            params={"term": term.strip(), "l": language, "cc": country},
            max_retries=2,
        )

    results: List[Dict[str, Any]] = []
    for item in data.get("items", []) or []:
        app_id = str(item.get("id", ""))
        if not app_id:
            continue
        results.append(
            {
                "app_id": app_id,
                "name": html.unescape(item.get("name", "")),
                "url": f"https://store.steampowered.com/app/{app_id}/",
            }
        )
    return results
