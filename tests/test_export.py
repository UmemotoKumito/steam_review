"""core/export.py（CSV / Parquet / ZIP の書き出し）のテスト.

書き出したバイト列を pandas で読み戻し、行数・列が一致することを確認する。
"""

from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from core.dataset import DatasetMetadata, build_dataset_metadata
from core.export import (
    ExportFiles,
    build_export_files,
    build_review_table,
    drop_personal_columns,
    make_export_basename,
)
from core.steam_client import FILTER_RECENT, PURCHASE_TYPE_ALL, REVIEW_TYPE_ALL, normalize_review

FIXTURE_DIR = Path(__file__).parent / "fixtures"
BOM = b"\xef\xbb\xbf"
FETCHED_AT = datetime(2026, 11, 26, 6, 0, 42, tzinfo=timezone.utc)


def _raw(name: str) -> List[Dict[str, Any]]:
    with open(FIXTURE_DIR / name, encoding="utf-8") as f:
        return json.load(f)["response"]["reviews"]


@pytest.fixture(scope="module")
def raw_reviews() -> List[Dict[str, Any]]:
    # 改行入りの本文・開発者返信付き・多言語のレビューを混ぜる
    return _raw("get_app_reviews_2246340_recent5.json") + _raw("get_app_reviews_rare_fields_excerpt.json")


@pytest.fixture(scope="module")
def reviews(raw_reviews: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [normalize_review(r) for r in raw_reviews]


@pytest.fixture(scope="module")
def aspect_matches(reviews: List[Dict[str, Any]]) -> Dict[str, Set[str]]:
    ids = [r["recommendationid"] for r in reviews]
    return {"performance": {ids[0], ids[2]}, "gameplay": {ids[0]}, "story": set()}


@pytest.fixture(scope="module")
def reviews_df(reviews: List[Dict[str, Any]], aspect_matches: Dict[str, Set[str]]) -> pd.DataFrame:
    return build_review_table(reviews, aspect_matches)


@pytest.fixture(scope="module")
def summary_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"id": "performance", "name": "動作性能・バグ", "positive": 1, "negative": 1, "total": 2, "positive_rate": 50.0},
        {"id": "gameplay", "name": "ゲーム性・面白さ", "positive": 1, "negative": 0, "total": 1, "positive_rate": 100.0},
    ])


@pytest.fixture(scope="module")
def metadata(reviews: List[Dict[str, Any]]) -> DatasetMetadata:
    return build_dataset_metadata(
        app_id="2246340", app_name="モンスターハンターワイルズ", language="japanese",
        max_reviews=1500, reviews=reviews, total_reviews_on_steam=19985,
        fetch_started_at=FETCHED_AT, fetch_finished_at=FETCHED_AT,
        review_filter=FILTER_RECENT, review_type=REVIEW_TYPE_ALL, purchase_type=PURCHASE_TYPE_ALL,
        classifier="keyword-v0", aspect_definitions=[{"id": "performance"}],
        git_revision=("abc", False),
    )


@pytest.fixture(scope="module")
def files(reviews_df: pd.DataFrame, summary_df: pd.DataFrame, metadata: DatasetMetadata) -> ExportFiles:
    basename = make_export_basename("2246340", "japanese", FETCHED_AT)
    return build_export_files(reviews_df, summary_df, metadata, basename)


def _read_csv(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# レビュー表
# ---------------------------------------------------------------------------
def test_review_table_columns(reviews_df: pd.DataFrame, reviews: List[Dict[str, Any]]) -> None:
    assert len(reviews_df) == len(reviews) == 8
    for col in reviews[0]:
        assert col in reviews_df.columns
    for col in ["created_at_jst", "updated_at_jst", "char_count", "is_empty", "is_symbol_only",
                "is_url_only", "aspect_performance", "aspect_gameplay", "aspect_story", "aspect_count"]:
        assert col in reviews_df.columns
    assert not any("steamid" in c.lower() for c in reviews_df.columns)


def test_review_table_classification_columns(
    reviews_df: pd.DataFrame, reviews: List[Dict[str, Any]],
) -> None:
    first = reviews_df.iloc[0]
    assert bool(first["aspect_performance"]) and bool(first["aspect_gameplay"])
    assert not bool(first["aspect_story"])
    assert int(first["aspect_count"]) == 2
    assert reviews_df["aspect_count"].tolist() == [2, 0, 1, 0, 0, 0, 0, 0]
    assert str(reviews_df["aspect_performance"].dtype) == "boolean"


def test_review_table_created_at_jst(reviews_df: pd.DataFrame, reviews: List[Dict[str, Any]]) -> None:
    ts = reviews[0]["timestamp_created"]
    expected = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(
        ZoneInfo("Asia/Tokyo")
    ).strftime("%Y-%m-%d %H:%M:%S")
    assert reviews_df.iloc[0]["created_at_jst"] == expected


def test_review_table_empty() -> None:
    df = build_review_table([], {"performance": set()})
    assert len(df) == 0
    assert "aspect_performance" in df.columns


def test_drop_personal_columns() -> None:
    df = pd.DataFrame({"review": ["x"], "steamid": ["765"], "author_steamid": ["765"], "author": [{}]})
    assert list(drop_personal_columns(df).columns) == ["review"]


# ---------------------------------------------------------------------------
# ファイル名
# ---------------------------------------------------------------------------
def test_basename_format(files: ExportFiles) -> None:
    # 取得日時は日本時間（06:00:42 UTC → 15:00:42 JST）
    assert files.basename == "2246340_japanese_20261126-150042"
    assert files.reviews_csv_name == "2246340_japanese_20261126-150042.csv"
    assert files.reviews_parquet_name.endswith(".parquet")
    assert files.summary_csv_name.endswith("_summary.csv")
    assert files.bundle_zip_name.endswith(".zip")


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
def test_reviews_csv_has_bom(files: ExportFiles) -> None:
    assert files.reviews_csv.startswith(BOM)
    assert not files.reviews_csv[len(BOM):].startswith(BOM)  # 二重BOMにしない


def test_summary_csv_has_bom(files: ExportFiles) -> None:
    assert files.summary_csv.startswith(BOM)


def test_reviews_csv_roundtrip(files: ExportFiles, reviews_df: pd.DataFrame) -> None:
    back = _read_csv(files.reviews_csv)
    # 本文に改行が含まれていても行数がずれない
    assert back.shape == reviews_df.shape
    assert list(back.columns) == list(reviews_df.columns)
    assert back["review"].tolist() == reviews_df["review"].tolist()
    assert back["recommendationid"].astype(str).tolist() == reviews_df["recommendationid"].tolist()


def test_reviews_csv_readable_with_plain_utf8(files: ExportFiles) -> None:
    """BOM を意識しない読み方でも先頭列名が壊れない（pandas は BOM を自動で除く）."""
    back = pd.read_csv(io.BytesIO(files.reviews_csv))
    assert back.columns[0] == "recommendationid"


def test_summary_csv_roundtrip(files: ExportFiles, summary_df: pd.DataFrame) -> None:
    back = _read_csv(files.summary_csv)
    pd.testing.assert_frame_equal(back, summary_df)


# ---------------------------------------------------------------------------
# Parquet
# ---------------------------------------------------------------------------
def test_reviews_parquet_roundtrip(files: ExportFiles, reviews_df: pd.DataFrame) -> None:
    back = pd.read_parquet(io.BytesIO(files.reviews_parquet))
    assert back.shape == reviews_df.shape
    assert list(back.columns) == list(reviews_df.columns)
    # 型（nullable Int64 / boolean / string など）まで含めて一致する
    pd.testing.assert_frame_equal(back, reviews_df)


# ---------------------------------------------------------------------------
# ZIP
# ---------------------------------------------------------------------------
def test_zip_contents_roundtrip(
    files: ExportFiles,
    reviews_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    metadata: DatasetMetadata,
) -> None:
    with zipfile.ZipFile(io.BytesIO(files.bundle_zip)) as zf:
        prefix = f"{files.basename}/"
        assert sorted(zf.namelist()) == sorted([
            prefix + files.reviews_csv_name,
            prefix + files.reviews_parquet_name,
            prefix + files.summary_csv_name,
            prefix + files.metadata_json_name,
        ])
        csv_bytes = zf.read(prefix + files.reviews_csv_name)
        parquet_bytes = zf.read(prefix + files.reviews_parquet_name)
        summary_bytes = zf.read(prefix + files.summary_csv_name)
        meta_bytes = zf.read(prefix + files.metadata_json_name)

    assert csv_bytes.startswith(BOM)
    assert _read_csv(csv_bytes).shape == reviews_df.shape
    assert list(_read_csv(csv_bytes).columns) == list(reviews_df.columns)
    pd.testing.assert_frame_equal(pd.read_parquet(io.BytesIO(parquet_bytes)), reviews_df)
    pd.testing.assert_frame_equal(_read_csv(summary_bytes), summary_df)
    assert DatasetMetadata.from_json(meta_bytes.decode("utf-8")) == metadata


# ---------------------------------------------------------------------------
# 個人情報を含まない
# ---------------------------------------------------------------------------
def test_outputs_contain_no_steamid(files: ExportFiles, raw_reviews: List[Dict[str, Any]]) -> None:
    steamids = [r["author"]["steamid"] for r in raw_reviews]
    with zipfile.ZipFile(io.BytesIO(files.bundle_zip)) as zf:
        zip_texts = [zf.read(n) for n in zf.namelist()]
    for blob in [files.reviews_csv, files.reviews_parquet, files.summary_csv, files.metadata_json, *zip_texts]:
        for sid in steamids:
            assert sid.encode() not in blob
    # データの列名にも steamid を含まない（メタデータには「除外した項目名」として記載される）
    assert "steamid" not in files.reviews_csv.decode("utf-8-sig").splitlines()[0].lower()


def test_steamid_column_is_dropped_even_if_present(
    summary_df: pd.DataFrame, metadata: DatasetMetadata,
) -> None:
    df = pd.DataFrame({"recommendationid": ["1"], "review": ["x"], "author_steamid": ["76561190000000099"]})
    out = build_export_files(df, summary_df, metadata, "b")
    assert b"76561190000000099" not in out.reviews_csv
    assert "author_steamid" not in pd.read_parquet(io.BytesIO(out.reviews_parquet)).columns
