"""レビューデータ・集計結果・メタデータの書き出しモジュール.

CSV（Excelで文字化けしないUTF-8 BOM付き）・Parquet・ZIP（データ＋集計＋メタデータ）の
バイト列を生成する。UI（Streamlit等）に依存しない純粋なロジック層として設計している。
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Set

import pandas as pd

from core.dataset import JST, DatasetMetadata
from core.preprocess import compute_text_flags

# Excel が UTF-8 と認識できるよう BOM 付きで書き出す
CSV_ENCODING = "utf-8-sig"

ASPECT_COLUMN_PREFIX = "aspect_"
TEXT_FLAG_COLUMNS = ["char_count", "is_empty", "is_symbol_only", "is_url_only"]

# 個人を特定し得る列。万一レビュー辞書に混入しても書き出さない
_PERSONAL_COLUMN_KEYWORDS = ("steamid",)
_PERSONAL_COLUMNS = {"author"}

# 列ごとの型（欠損値を保てる pandas の nullable 型を使う）
_INT_COLUMNS = {
    "timestamp_created", "timestamp_updated", "votes_up", "votes_funny", "comment_count",
    "playtime_forever", "playtime_at_review", "playtime_last_two_weeks",
    "author_num_reviews", "char_count", "aspect_count",
}
_FLOAT_COLUMNS = {
    "playtime_forever_hours", "playtime_at_review_hours", "playtime_last_two_weeks_hours",
    "weighted_vote_score",
}
_BOOL_COLUMNS = {
    "voted_up", "steam_purchase", "received_for_free", "written_during_early_access",
    "primarily_steam_deck", "has_developer_response", "is_empty", "is_symbol_only", "is_url_only",
}
_STRING_COLUMNS = {"recommendationid", "review", "language", "created_at_jst", "updated_at_jst"}


# ---------------------------------------------------------------------------
# レビュー表の組み立て
# ---------------------------------------------------------------------------
def _format_jst(timestamp: Any) -> Any:
    """UNIX時刻を日本時間の "YYYY-MM-DD HH:MM:SS" に変換する。欠損・0 は None."""
    if timestamp is None or pd.isna(timestamp) or int(timestamp) <= 0:
        return None
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).astimezone(JST).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def drop_personal_columns(df: pd.DataFrame) -> pd.DataFrame:
    """author.steamid など個人を特定し得る列を取り除く."""
    drop = [
        col for col in df.columns
        if col in _PERSONAL_COLUMNS
        or any(keyword in str(col).lower() for keyword in _PERSONAL_COLUMN_KEYWORDS)
    ]
    return df.drop(columns=drop)


def _apply_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """列の型をそろえる（存在する列だけ）。分類結果の aspect_* 列は真偽値にする."""
    result = df.copy()
    for col in result.columns:
        if col in _INT_COLUMNS:
            result[col] = result[col].astype("Int64")
        elif col in _FLOAT_COLUMNS:
            result[col] = result[col].astype("Float64")
        elif col in _BOOL_COLUMNS or (
            col.startswith(ASPECT_COLUMN_PREFIX) and col != "aspect_count"
        ):
            result[col] = result[col].astype("boolean")
        elif col in _STRING_COLUMNS:
            result[col] = result[col].astype("string")
    return result


def build_review_table(
    reviews: List[Dict[str, Any]],
    aspect_matches: Mapping[str, Set[str]],
) -> pd.DataFrame:
    """書き出し用のレビュー表（1行=1レビュー）を作る.

    列の構成:
        - normalize_review() の全列（steamid は含まない）
        - created_at_jst / updated_at_jst: 投稿・更新日時（日本時間の文字列）
        - char_count / is_empty / is_symbol_only / is_url_only: 前処理の判定フラグ
        - aspect_<id>: 各評価項目に分類されたか（真偽値）
        - aspect_count: 当てはまった項目数

    Args:
        reviews: normalize_review() 済みのレビューのリスト。
        aspect_matches: 項目ID → その項目に分類された recommendationid の集合。
            挿入順がそのまま列順になる。

    Returns:
        型をそろえたDataFrame。
    """
    df = drop_personal_columns(pd.DataFrame(reviews))
    if df.empty:
        columns = list(df.columns) + ["created_at_jst", "updated_at_jst", *TEXT_FLAG_COLUMNS]
        columns += [f"{ASPECT_COLUMN_PREFIX}{aid}" for aid in aspect_matches] + ["aspect_count"]
        return _apply_dtypes(pd.DataFrame(columns=columns))

    df["created_at_jst"] = df["timestamp_created"].map(_format_jst)
    if "timestamp_updated" in df.columns:
        df["updated_at_jst"] = df["timestamp_updated"].map(_format_jst)

    flags = pd.DataFrame([compute_text_flags(text) for text in df["review"]], index=df.index)
    for col in TEXT_FLAG_COLUMNS:
        df[col] = flags[col]

    rec_ids = df["recommendationid"].astype(str)
    aspect_cols: List[str] = []
    for aspect_id, matched_ids in aspect_matches.items():
        col = f"{ASPECT_COLUMN_PREFIX}{aspect_id}"
        df[col] = rec_ids.isin(matched_ids)
        aspect_cols.append(col)
    df["aspect_count"] = df[aspect_cols].sum(axis=1) if aspect_cols else 0

    return _apply_dtypes(df)


# ---------------------------------------------------------------------------
# バイト列への変換
# ---------------------------------------------------------------------------
def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """DataFrame を UTF-8 BOM 付きの CSV バイト列にする（Excelで文字化けしない）."""
    return df.to_csv(index=False).encode(CSV_ENCODING)


def to_parquet_bytes(df: pd.DataFrame) -> bytes:
    """DataFrame を Parquet（pyarrow）のバイト列にする."""
    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False, engine="pyarrow")
    return buffer.getvalue()


def make_export_basename(app_id: str, language: str, fetched_at: datetime) -> str:
    """書き出しファイル名の共通部分 "{app_id}_{language}_{取得日時}" を作る.

    取得日時は日本時間の "YYYYMMDD-HHMMSS"（Windowsで使えない ":" を避ける）。
    """
    if fetched_at.tzinfo is None:
        fetched_at = fetched_at.replace(tzinfo=timezone.utc)
    stamp = fetched_at.astimezone(JST).strftime("%Y%m%d-%H%M%S")
    return f"{app_id}_{language}_{stamp}"


# ---------------------------------------------------------------------------
# 書き出しファイル一式
# ---------------------------------------------------------------------------
@dataclass
class ExportFiles:
    """ダウンロード用ファイル一式（ファイル名とバイト列）."""

    basename: str
    metadata: DatasetMetadata
    reviews_csv: bytes
    reviews_parquet: bytes
    summary_csv: bytes
    metadata_json: bytes
    bundle_zip: bytes

    @property
    def reviews_csv_name(self) -> str:
        return f"{self.basename}.csv"

    @property
    def reviews_parquet_name(self) -> str:
        return f"{self.basename}.parquet"

    @property
    def summary_csv_name(self) -> str:
        return f"{self.basename}_summary.csv"

    @property
    def metadata_json_name(self) -> str:
        return f"{self.basename}_metadata.json"

    @property
    def bundle_zip_name(self) -> str:
        return f"{self.basename}.zip"


def build_zip(members: Iterable[tuple[str, bytes]]) -> bytes:
    """(ZIP内のパス, バイト列) の組から ZIP のバイト列を作る."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members:
            zf.writestr(name, data)
    return buffer.getvalue()


def build_export_files(
    reviews_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    metadata: DatasetMetadata,
    basename: str,
) -> ExportFiles:
    """レビュー表・集計表・メタデータから、ダウンロード用ファイル一式を作る.

    ZIP の中身は "{basename}/" フォルダ以下に、レビュー（CSV・Parquet）・集計CSV・メタデータJSONを置く。

    Args:
        reviews_df: build_review_table() で作ったレビュー表。
        summary_df: 項目別集計表。
        metadata: データセットのメタデータ。
        basename: make_export_basename() で作ったファイル名の共通部分。

    Returns:
        ExportFiles。
    """
    reviews_df = drop_personal_columns(reviews_df)
    reviews_csv = to_csv_bytes(reviews_df)
    reviews_parquet = to_parquet_bytes(reviews_df)
    summary_csv = to_csv_bytes(summary_df)
    metadata_json = metadata.to_json().encode("utf-8")

    files = ExportFiles(
        basename=basename,
        metadata=metadata,
        reviews_csv=reviews_csv,
        reviews_parquet=reviews_parquet,
        summary_csv=summary_csv,
        metadata_json=metadata_json,
        bundle_zip=b"",
    )
    files.bundle_zip = build_zip([
        (f"{basename}/{files.reviews_csv_name}", reviews_csv),
        (f"{basename}/{files.reviews_parquet_name}", reviews_parquet),
        (f"{basename}/{files.summary_csv_name}", summary_csv),
        (f"{basename}/{files.metadata_json_name}", metadata_json),
    ])
    return files
