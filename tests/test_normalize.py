"""normalize_review のテスト（tests/fixtures/ の実APIレスポンスを使用）.

fixtures:
    - get_app_reviews_2246340_recent5.json:
        Monster Hunter Wilds の最新5件（num_per_page=5）の生レスポンス。
    - get_app_reviews_rare_fields_excerpt.json:
        developer_response / hardware / author.deck_playtime_at_review を含むレビューの抜粋
        （それらは一部のレビューにしか付かないため、複数ゲームの取得結果から3件を抜き出したもの）。
    いずれも author.steamid はダミー値に置き換えてある。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List

import pytest

from core.steam_client import fetch_reviews, normalize_review
from tests.conftest import FakeResponse, FakeSession

FIXTURE_DIR = Path(__file__).parent / "fixtures"

LEGACY_KEYS = {
    "recommendationid", "review", "voted_up", "timestamp_created",
    "playtime_forever_hours", "votes_up", "language",
}
ADDED_KEYS = {
    "playtime_forever", "playtime_at_review", "playtime_at_review_hours",
    "playtime_last_two_weeks", "playtime_last_two_weeks_hours", "author_num_reviews",
    "timestamp_updated", "votes_funny", "weighted_vote_score", "comment_count",
    "steam_purchase", "received_for_free", "written_during_early_access",
    "primarily_steam_deck", "has_developer_response",
}


def _load(name: str) -> Dict[str, Any]:
    with open(FIXTURE_DIR / name, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def recent5() -> Dict[str, Any]:
    return _load("get_app_reviews_2246340_recent5.json")


@pytest.fixture(scope="module")
def rare() -> Dict[str, Any]:
    return _load("get_app_reviews_rare_fields_excerpt.json")


def _raw_reviews(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    return payload["response"]["reviews"]


# ---------------------------------------------------------------------------
# キー構成・匿名化
# ---------------------------------------------------------------------------
def test_fixture_is_anonymized(recent5: Dict[str, Any], rare: Dict[str, Any]) -> None:
    for item in _raw_reviews(recent5) + _raw_reviews(rare):
        assert item["author"]["steamid"].startswith("765611900000")


def test_normalized_keys(recent5: Dict[str, Any]) -> None:
    for item in _raw_reviews(recent5):
        normalized = normalize_review(item)
        assert set(normalized) == LEGACY_KEYS | ADDED_KEYS


def test_steamid_is_not_kept(recent5: Dict[str, Any], rare: Dict[str, Any]) -> None:
    for item in _raw_reviews(recent5) + _raw_reviews(rare):
        normalized = normalize_review(item)
        assert "steamid" not in normalized
        assert item["author"]["steamid"] not in json.dumps(normalized, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 値の正規化
# ---------------------------------------------------------------------------
def test_values_match_raw_fields(recent5: Dict[str, Any]) -> None:
    for item in _raw_reviews(recent5):
        n = normalize_review(item)
        author = item["author"]

        # 既存キーは従来どおり
        assert n["recommendationid"] == item["recommendationid"]
        assert n["review"] == item["review"].strip()
        assert n["voted_up"] is item["voted_up"]
        assert n["playtime_forever_hours"] == round(author["playtime_forever"] / 60, 1)

        # 追加キー: プレイ時間は分と時間の両方
        assert n["playtime_forever"] == author["playtime_forever"]
        assert n["playtime_at_review"] == author["playtime_at_review"]
        assert n["playtime_at_review_hours"] == round(author["playtime_at_review"] / 60, 1)
        assert n["playtime_last_two_weeks"] == author["playtime_last_two_weeks"]
        assert n["playtime_last_two_weeks_hours"] == round(author["playtime_last_two_weeks"] / 60, 1)
        assert n["author_num_reviews"] == author["num_reviews"]

        assert n["timestamp_updated"] == item["timestamp_updated"]
        assert n["votes_funny"] == item["votes_funny"]
        assert n["weighted_vote_score"] == pytest.approx(item["weighted_vote_score"])
        assert isinstance(n["weighted_vote_score"], float)
        assert n["comment_count"] == item["comment_count"]
        for key in ("steam_purchase", "received_for_free",
                    "written_during_early_access", "primarily_steam_deck"):
            assert n[key] is item[key]
        assert n["has_developer_response"] is False


def test_first_review_concrete_values(recent5: Dict[str, Any]) -> None:
    n = normalize_review(_raw_reviews(recent5)[0])
    assert n["recommendationid"] == "241892188"
    assert n["playtime_at_review"] == 2612
    assert n["playtime_at_review_hours"] == 43.5
    assert n["weighted_vote_score"] == 0.5
    assert n["steam_purchase"] is True


def test_developer_response_flag(rare: Dict[str, Any]) -> None:
    flags = {
        item["recommendationid"]: normalize_review(item)["has_developer_response"]
        for item in _raw_reviews(rare)
    }
    assert flags == {"239976307": False, "239389866": True, "240588564": True}


def test_missing_fields_become_none() -> None:
    """APIに無いフィールドは 0 や False で埋めず None にする（既存キーは従来の既定値）."""
    n = normalize_review({"recommendationid": "1", "review": "x"}, default_language="japanese")
    assert n["playtime_forever_hours"] == 0.0
    assert n["votes_up"] == 0
    assert n["language"] == "japanese"
    for key in ADDED_KEYS - {"has_developer_response"}:
        assert n[key] is None, key
    assert n["has_developer_response"] is False


def test_weighted_vote_score_accepts_string() -> None:
    """旧APIでは weighted_vote_score が文字列で返っていたため、文字列も数値に変換する."""
    n = normalize_review({"recommendationid": "1", "weighted_vote_score": "0.523809552192688"})
    assert n["weighted_vote_score"] == pytest.approx(0.523809552192688)


# ---------------------------------------------------------------------------
# fetch_reviews 経由
# ---------------------------------------------------------------------------
def test_fetch_reviews_with_fixture(
    recent5: Dict[str, Any],
    use_fake_session: Callable[[FakeSession], FakeSession],
) -> None:
    # 1ページ目は fixture、2ページ目は空で終了
    use_fake_session(FakeSession([
        FakeResponse(200, recent5),
        FakeResponse(200, {"response": {"reviews": [], "cursor": "end"}}),
    ]))

    reviews, summary = fetch_reviews("2246340", max_reviews=100)

    assert len(reviews) == 5
    assert summary["review_score_desc"] == "Mostly Negative"
    assert all(set(r) == LEGACY_KEYS | ADDED_KEYS for r in reviews)
