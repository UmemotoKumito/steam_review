"""core/dataset.py（データセットのメタデータ）のテスト."""

from __future__ import annotations

import copy
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pytest

from core import dataset
from core.dataset import (
    DatasetMetadata,
    build_dataset_metadata,
    compute_aspect_definitions_hash,
    get_git_revision,
    to_iso_pair,
)
from core.steam_client import (
    FILTER_RECENT,
    PURCHASE_TYPE_ALL,
    REVIEW_TYPE_ALL,
    STEAM_REVIEWS_API_URL,
    normalize_review,
)

FIXTURE = Path(__file__).parent / "fixtures" / "get_app_reviews_2246340_recent5.json"
ASPECTS: List[Dict[str, Any]] = [
    {"id": "performance", "name": "動作性能・バグ", "keywords": ["fps", "重い"]},
    {"id": "gameplay", "name": "ゲーム性・面白さ", "keywords": ["面白い"]},
]
STARTED = datetime(2026, 11, 26, 6, 0, 0, tzinfo=timezone.utc)
FINISHED = datetime(2026, 11, 26, 6, 0, 42, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def raw_reviews() -> List[Dict[str, Any]]:
    with open(FIXTURE, encoding="utf-8") as f:
        return json.load(f)["response"]["reviews"]


@pytest.fixture
def metadata(raw_reviews: List[Dict[str, Any]]) -> DatasetMetadata:
    return build_dataset_metadata(
        app_id="2246340",
        app_name="モンスターハンターワイルズ",
        language="japanese",
        max_reviews=1500,
        reviews=[normalize_review(r) for r in raw_reviews],
        total_reviews_on_steam=19985,
        fetch_started_at=STARTED,
        fetch_finished_at=FINISHED,
        review_filter=FILTER_RECENT,
        review_type=REVIEW_TYPE_ALL,
        purchase_type=PURCHASE_TYPE_ALL,
        classifier="keyword-v0",
        aspect_definitions=ASPECTS,
        git_revision=("0123456789abcdef0123456789abcdef01234567", False),
    )


# ---------------------------------------------------------------------------
# 記録内容
# ---------------------------------------------------------------------------
def test_metadata_fields(metadata: DatasetMetadata, raw_reviews: List[Dict[str, Any]]) -> None:
    assert metadata.app_id == "2246340"
    assert metadata.app_name == "モンスターハンターワイルズ"
    assert metadata.language == "japanese"
    assert metadata.max_reviews == 1500
    assert metadata.fetched_count == len(raw_reviews) == 5
    assert metadata.total_reviews_on_steam == 19985
    assert metadata.review_api_url == STEAM_REVIEWS_API_URL
    assert (metadata.review_filter, metadata.review_filter_name) == (FILTER_RECENT, "recent")
    assert (metadata.review_type, metadata.review_type_name) == (REVIEW_TYPE_ALL, "all")
    assert (metadata.purchase_type, metadata.purchase_type_name) == (PURCHASE_TYPE_ALL, "all")
    assert metadata.classifier == "keyword-v0"
    assert metadata.aspect_definitions_sha256 == compute_aspect_definitions_hash(ASPECTS)
    assert metadata.app_git_commit == "0123456789abcdef0123456789abcdef01234567"
    assert metadata.app_git_dirty is False
    assert metadata.excluded_personal_fields == ["author.steamid"]


def test_fetch_times_in_jst_and_utc(metadata: DatasetMetadata) -> None:
    assert metadata.fetch_started_at_jst == "2026-11-26T15:00:00+09:00"
    assert metadata.fetch_started_at_utc == "2026-11-26T06:00:00+00:00"
    assert metadata.fetch_finished_at_jst == "2026-11-26T15:00:42+09:00"
    assert metadata.fetch_finished_at_utc == "2026-11-26T06:00:42+00:00"


def test_review_time_range(metadata: DatasetMetadata, raw_reviews: List[Dict[str, Any]]) -> None:
    stamps = [r["timestamp_created"] for r in raw_reviews]
    oldest = datetime.fromtimestamp(min(stamps), tz=timezone.utc)
    newest = datetime.fromtimestamp(max(stamps), tz=timezone.utc)
    assert (metadata.oldest_review_at_jst, metadata.oldest_review_at_utc) == to_iso_pair(oldest)
    assert (metadata.newest_review_at_jst, metadata.newest_review_at_utc) == to_iso_pair(newest)
    assert metadata.oldest_review_at_utc <= metadata.newest_review_at_utc


def test_review_time_range_without_reviews() -> None:
    meta = build_dataset_metadata(
        app_id="1", app_name="x", language="japanese", max_reviews=100, reviews=[],
        total_reviews_on_steam=None, fetch_started_at=STARTED, fetch_finished_at=FINISHED,
        review_filter=FILTER_RECENT, review_type=REVIEW_TYPE_ALL, purchase_type=PURCHASE_TYPE_ALL,
        classifier="keyword-v0", aspect_definitions=ASPECTS, git_revision=(None, None),
    )
    assert meta.fetched_count == 0
    assert meta.oldest_review_at_jst is None and meta.newest_review_at_utc is None


def test_to_iso_pair_treats_naive_as_utc() -> None:
    assert to_iso_pair(datetime(2026, 1, 1, 0, 0, 0)) == (
        "2026-01-01T09:00:00+09:00", "2026-01-01T00:00:00+00:00",
    )


# ---------------------------------------------------------------------------
# 分類定義のハッシュ
# ---------------------------------------------------------------------------
def test_aspect_hash_is_stable_and_order_independent_for_keys() -> None:
    reordered = [dict(reversed(list(a.items()))) for a in ASPECTS]
    assert compute_aspect_definitions_hash(ASPECTS) == compute_aspect_definitions_hash(reordered)
    assert len(compute_aspect_definitions_hash(ASPECTS)) == 64


def test_aspect_hash_changes_when_keyword_changes() -> None:
    changed = copy.deepcopy(ASPECTS)
    changed[0]["keywords"].append("カクつく")
    assert compute_aspect_definitions_hash(ASPECTS) != compute_aspect_definitions_hash(changed)


# ---------------------------------------------------------------------------
# JSON シリアライズ
# ---------------------------------------------------------------------------
def test_json_roundtrip(metadata: DatasetMetadata) -> None:
    text = metadata.to_json()
    parsed = json.loads(text)
    assert parsed["app_name"] == "モンスターハンターワイルズ"  # 日本語をエスケープしない
    assert "モンスターハンターワイルズ" in text
    assert parsed["schema_version"] == "2"
    assert parsed["analyzed_count"] == 5 and parsed["filters"] == {}
    assert DatasetMetadata.from_json(text) == metadata


def test_from_dict_ignores_unknown_keys(metadata: DatasetMetadata) -> None:
    data = metadata.to_dict() | {"future_field": 1}
    assert DatasetMetadata.from_dict(data) == metadata


def test_metadata_contains_no_steamid(metadata: DatasetMetadata, raw_reviews: List[Dict[str, Any]]) -> None:
    text = metadata.to_json()
    for r in raw_reviews:
        assert r["author"]["steamid"] not in text


# ---------------------------------------------------------------------------
# git リビジョン
# ---------------------------------------------------------------------------
def test_git_revision_returns_none_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_git(*args: Any, **kwargs: Any) -> None:
        raise FileNotFoundError("git")

    get_git_revision.cache_clear()
    monkeypatch.setattr(dataset.subprocess, "run", _no_git)
    try:
        assert get_git_revision() == (None, None)
    finally:
        get_git_revision.cache_clear()


def test_git_revision_returns_none_outside_repo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    get_git_revision.cache_clear()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    try:
        assert get_git_revision(str(tmp_path)) == (None, None)
    finally:
        get_git_revision.cache_clear()


def test_git_revision_in_this_repo() -> None:
    get_git_revision.cache_clear()
    try:
        commit, dirty = get_git_revision()
    finally:
        get_git_revision.cache_clear()
    if commit is None:
        pytest.skip("git が使えない環境")
    assert len(commit) == 40 and all(c in "0123456789abcdef" for c in commit)
    assert isinstance(dirty, bool)
