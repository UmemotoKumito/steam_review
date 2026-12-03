"""データセットのメタデータ（いつ・どの条件で取得したデータか）を扱うモジュール.

研究でデータを再利用・再現できるよう、取得条件・取得時刻・分類方式・アプリのバージョンを
1つの dataclass にまとめ、JSON にシリアライズする。
UI（Streamlit等）に依存しない純粋なロジック層として設計している。
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

from core.steam_client import (
    PURCHASE_TYPE_NAMES,
    REVIEW_FILTER_NAMES,
    REVIEW_TYPE_NAMES,
    STEAM_REVIEWS_API_URL,
)

JST = ZoneInfo("Asia/Tokyo")
# 2: 絞り込み条件（filters）と絞り込み後の件数（analyzed_count）を追加
METADATA_SCHEMA_VERSION = "2"

# 書き出しデータに含めない個人特定につながり得る項目（メタデータにも明記する）
EXCLUDED_PERSONAL_FIELDS: Tuple[str, ...] = ("author.steamid",)

_REPO_DIR = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# メタデータ定義
# ---------------------------------------------------------------------------
@dataclass
class DatasetMetadata:
    """レビューデータセット1件分のメタデータ.

    時刻はすべて ISO 8601（タイムゾーン付き）文字列で、日本時間（*_jst）と UTC（*_utc）の両方を持つ。
    """

    # ---- 対象 ----
    app_id: str
    app_name: str
    language: str
    # ---- 取得条件 ----
    max_reviews: int
    review_api_url: str
    review_filter: int
    review_filter_name: str
    review_type: int
    review_type_name: str
    purchase_type: int
    purchase_type_name: str
    # ---- 取得結果 ----
    fetched_count: int
    total_reviews_on_steam: Optional[int]
    fetch_started_at_jst: str
    fetch_started_at_utc: str
    fetch_finished_at_jst: str
    fetch_finished_at_utc: str
    oldest_review_at_jst: Optional[str]
    oldest_review_at_utc: Optional[str]
    newest_review_at_jst: Optional[str]
    newest_review_at_utc: Optional[str]
    # ---- 分類方式・アプリのバージョン ----
    classifier: str
    aspect_definitions_sha256: str
    app_git_commit: Optional[str]
    app_git_dirty: Optional[bool]
    # ---- 絞り込み（書き出したデータは、取得したデータをこの条件で絞り込んだもの） ----
    # 絞り込み後の件数。絞り込んでいなければ fetched_count と同じ
    analyzed_count: Optional[int] = None
    # 期間・プレイ時間・購入形態の条件（core.segments.ReviewFilter.to_dict()）。空なら絞り込みなし
    filters: Dict[str, Any] = field(default_factory=dict)
    # ---- 注記 ----
    excluded_personal_fields: List[str] = field(
        default_factory=lambda: list(EXCLUDED_PERSONAL_FIELDS)
    )
    schema_version: str = METADATA_SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        """JSONに変換可能な辞書を返す."""
        return dataclasses.asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """JSON文字列にシリアライズする（日本語はエスケープしない）."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetMetadata":
        """to_dict() / JSON から復元する。未知のキーは無視する."""
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    @classmethod
    def from_json(cls, text: str) -> "DatasetMetadata":
        """to_json() の出力から復元する."""
        return cls.from_dict(json.loads(text))


# ---------------------------------------------------------------------------
# 補助関数
# ---------------------------------------------------------------------------
def to_iso_pair(dt: datetime) -> Tuple[str, str]:
    """日時を (日本時間のISO文字列, UTCのISO文字列) に変換する.

    Args:
        dt: タイムゾーン付きの日時。タイムゾーンなしの場合は UTC とみなす。

    Returns:
        (例: "2026-11-26T15:00:00+09:00", "2026-11-26T06:00:00+00:00")
    """
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (
        dt.astimezone(JST).isoformat(timespec="seconds"),
        dt.astimezone(timezone.utc).isoformat(timespec="seconds"),
    )


def compute_aspect_definitions_hash(aspect_definitions: Iterable[Dict[str, Any]]) -> str:
    """分類定義（ASPECT_DEFINITIONS）の SHA-256 を返す.

    キーワードを1つ変えただけでも値が変わるので、どの定義で分類したデータかを識別できる。
    dictのキー順に依存しないよう sort_keys=True で正規化してからハッシュを取る。
    """
    canonical = json.dumps(
        list(aspect_definitions), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@functools.lru_cache(maxsize=1)
def get_git_revision(repo_dir: Optional[str] = None) -> Tuple[Optional[str], Optional[bool]]:
    """アプリの git コミットハッシュと、未コミットの変更があるかを返す.

    git が使えない環境（Streamlit Cloud のビルド形態によっては .git がない等）では
    例外を出さず (None, None) を返す。

    Args:
        repo_dir: リポジトリのディレクトリ。省略時はこのパッケージの親ディレクトリ。

    Returns:
        (コミットハッシュ, 未コミットの変更があれば True)。取得できなければ None。
    """
    cwd = repo_dir or str(_REPO_DIR)
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd, capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None, None

    try:
        status = subprocess.run(
            # 未追跡ファイル（.venv など）は除き、追跡中ファイルの変更だけを見る
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd, capture_output=True, text=True, timeout=5, check=True,
        ).stdout
        dirty: Optional[bool] = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        dirty = None
    return commit, dirty


def _review_time_range(
    reviews: List[Dict[str, Any]],
) -> Tuple[Optional[datetime], Optional[datetime]]:
    """レビューの投稿日時（timestamp_created）の最古・最新を返す。有効な値がなければ None."""
    stamps = [int(r.get("timestamp_created") or 0) for r in reviews]
    stamps = [s for s in stamps if s > 0]
    if not stamps:
        return None, None
    return (
        datetime.fromtimestamp(min(stamps), tz=timezone.utc),
        datetime.fromtimestamp(max(stamps), tz=timezone.utc),
    )


# ---------------------------------------------------------------------------
# メタデータの組み立て
# ---------------------------------------------------------------------------
def build_dataset_metadata(
    *,
    app_id: str,
    app_name: str,
    language: str,
    max_reviews: int,
    reviews: List[Dict[str, Any]],
    total_reviews_on_steam: Optional[int],
    fetch_started_at: datetime,
    fetch_finished_at: datetime,
    review_filter: int,
    review_type: int,
    purchase_type: int,
    classifier: str,
    aspect_definitions: Iterable[Dict[str, Any]],
    git_revision: Optional[Tuple[Optional[str], Optional[bool]]] = None,
    analyzed_count: Optional[int] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> DatasetMetadata:
    """取得結果と取得条件から DatasetMetadata を組み立てる.

    Args:
        app_id: SteamのAppID。
        app_name: ゲーム名。
        language: 取得言語（APIに渡した値）。
        max_reviews: 取得上限件数。
        reviews: normalize_review() 済みのレビューのリスト。
        total_reviews_on_steam: 同じ言語条件でのSteam上の総レビュー数（不明なら None）。
        fetch_started_at: 取得開始時刻（タイムゾーン付き）。
        fetch_finished_at: 取得終了時刻（タイムゾーン付き）。
        review_filter: APIに渡した filter の値。
        review_type: APIに渡した review_type の値。
        purchase_type: APIに渡した purchase_type の値。
        classifier: 分類方式とバージョン（例: "keyword-v0"）。
        aspect_definitions: 分類に使った項目定義。
        git_revision: (コミットハッシュ, dirty) を明示する場合に指定。省略時は git から取得する。
        analyzed_count: 絞り込み後の件数（省略時は取得件数と同じ）。
        filters: 絞り込み条件（省略時は絞り込みなし）。

    Returns:
        組み立てた DatasetMetadata。
    """
    started_jst, started_utc = to_iso_pair(fetch_started_at)
    finished_jst, finished_utc = to_iso_pair(fetch_finished_at)

    oldest, newest = _review_time_range(reviews)
    oldest_jst, oldest_utc = to_iso_pair(oldest) if oldest else (None, None)
    newest_jst, newest_utc = to_iso_pair(newest) if newest else (None, None)

    commit, dirty = git_revision if git_revision is not None else get_git_revision()

    return DatasetMetadata(
        app_id=str(app_id),
        app_name=app_name,
        language=language,
        max_reviews=int(max_reviews),
        review_api_url=STEAM_REVIEWS_API_URL,
        review_filter=int(review_filter),
        review_filter_name=REVIEW_FILTER_NAMES.get(review_filter, "unknown"),
        review_type=int(review_type),
        review_type_name=REVIEW_TYPE_NAMES.get(review_type, "unknown"),
        purchase_type=int(purchase_type),
        purchase_type_name=PURCHASE_TYPE_NAMES.get(purchase_type, "unknown"),
        fetched_count=len(reviews),
        total_reviews_on_steam=total_reviews_on_steam,
        fetch_started_at_jst=started_jst,
        fetch_started_at_utc=started_utc,
        fetch_finished_at_jst=finished_jst,
        fetch_finished_at_utc=finished_utc,
        oldest_review_at_jst=oldest_jst,
        oldest_review_at_utc=oldest_utc,
        newest_review_at_jst=newest_jst,
        newest_review_at_utc=newest_utc,
        classifier=classifier,
        aspect_definitions_sha256=compute_aspect_definitions_hash(aspect_definitions),
        app_git_commit=commit,
        app_git_dirty=dirty,
        analyzed_count=len(reviews) if analyzed_count is None else int(analyzed_count),
        filters=dict(filters or {}),
    )
