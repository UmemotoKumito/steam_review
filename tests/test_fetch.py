"""fetch_reviews / fetch_app_details のテスト（ネットワークはフェイクSessionで代替）."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List

import pytest

from core import steam_client
from core.steam_client import SteamAPIError, fetch_app_details, fetch_reviews
from tests.conftest import FakeResponse, FakeSession

APP_ID = "2246340"


def _review(rec_id: int, voted_up: bool = True) -> Dict[str, Any]:
    return {
        "recommendationid": str(rec_id),
        "review": f" review {rec_id} ",
        "voted_up": voted_up,
        "timestamp_created": 1700000000 + rec_id,
        "author": {"playtime_forever": 120},
        "votes_up": rec_id,
        "language": "japanese",
    }


def _reviews_page(reviews: List[Dict[str, Any]], cursor: str) -> FakeResponse:
    return FakeResponse(
        200,
        {
            "response": {
                "query_summary": {"total_reviews": 999},
                "reviews": reviews,
                "cursor": cursor,
            }
        },
    )


def _cursor_handler(pages: Dict[str, FakeResponse]) -> Callable[[str, Dict[str, Any]], FakeResponse]:
    """リクエストの input_json.cursor に応じてページを返すハンドラ."""

    def _handler(url: str, params: Dict[str, Any]) -> FakeResponse:
        assert url == steam_client.STEAM_REVIEWS_API_URL
        cursor = json.loads(params["input_json"])["cursor"]
        return pages[cursor]

    return _handler


def _sent_cursors(session: FakeSession) -> List[str]:
    return [json.loads(c["params"]["input_json"])["cursor"] for c in session.calls]


# ---------------------------------------------------------------------------
# fetch_reviews
# ---------------------------------------------------------------------------
def test_fetch_reviews_follows_cursor(use_fake_session: Callable[[FakeSession], FakeSession]) -> None:
    session = use_fake_session(FakeSession(handler=_cursor_handler({
        "*": _reviews_page([_review(1), _review(2)], "c1"),
        "c1": _reviews_page([_review(3), _review(4, voted_up=False)], "c2"),
        "c2": _reviews_page([], "c3"),
    })))

    reviews, summary = fetch_reviews(APP_ID, max_reviews=100)

    assert [r["recommendationid"] for r in reviews] == ["1", "2", "3", "4"]
    assert _sent_cursors(session) == ["*", "c1", "c2"]
    assert summary == {"total_reviews": 999}
    # 正規化（前後空白除去・分→時間変換）
    assert reviews[0]["review"] == "review 1"
    assert reviews[0]["playtime_forever_hours"] == 2.0
    assert reviews[3]["voted_up"] is False


def test_fetch_reviews_dedupes_by_recommendationid(
    use_fake_session: Callable[[FakeSession], FakeSession],
) -> None:
    use_fake_session(FakeSession(handler=_cursor_handler({
        "*": _reviews_page([_review(1), _review(2), _review(2)], "c1"),
        "c1": _reviews_page([_review(2), _review(3), {"review": "IDなし"}], "c2"),
        "c2": _reviews_page([], "c3"),
    })))

    reviews, _ = fetch_reviews(APP_ID, max_reviews=100)

    assert [r["recommendationid"] for r in reviews] == ["1", "2", "3"]


def test_fetch_reviews_stops_at_max_reviews(
    use_fake_session: Callable[[FakeSession], FakeSession],
) -> None:
    session = use_fake_session(FakeSession(handler=_cursor_handler({
        "*": _reviews_page([_review(i) for i in range(1, 4)], "c1"),
        "c1": _reviews_page([_review(i) for i in range(4, 7)], "c2"),
        "c2": _reviews_page([_review(i) for i in range(7, 10)], "c3"),
    })))

    reviews, _ = fetch_reviews(APP_ID, max_reviews=5)

    assert len(reviews) == 5
    assert _sent_cursors(session) == ["*", "c1"]
    # 残り件数に応じて num_per_page を絞っている
    per_page = [json.loads(c["params"]["input_json"])["num_per_page"] for c in session.calls]
    assert per_page == [5, 2]


def test_fetch_reviews_stops_when_cursor_repeats(
    use_fake_session: Callable[[FakeSession], FakeSession],
) -> None:
    session = use_fake_session(FakeSession(handler=_cursor_handler({
        "*": _reviews_page([_review(1)], "c1"),
        "c1": _reviews_page([_review(2)], "c1"),  # 同じcursorが返る
    })))

    reviews, _ = fetch_reviews(APP_ID, max_reviews=100)

    assert [r["recommendationid"] for r in reviews] == ["1", "2"]
    assert _sent_cursors(session) == ["*", "c1"]


def test_fetch_reviews_waits_interval_between_pages(
    use_fake_session: Callable[[FakeSession], FakeSession],
    sleep_calls: List[float],
) -> None:
    use_fake_session(FakeSession(handler=_cursor_handler({
        "*": _reviews_page([_review(1)], "c1"),
        "c1": _reviews_page([], "c2"),
    })))

    fetch_reviews(APP_ID, max_reviews=100, interval_sec=0.5)

    assert sleep_calls == [0.5]


# ---------------------------------------------------------------------------
# fetch_app_details（フォールバック）
# ---------------------------------------------------------------------------
SUMMARY_PAGE = FakeResponse(
    200,
    {
        "response": {
            "query_summary": {
                "review_score_desc": "Mixed",
                "total_reviews": 200,
                "total_positive": 150,
                "total_negative": 50,
            },
            "reviews": [],
        }
    },
)


def test_fetch_app_details_success(use_fake_session: Callable[[FakeSession], FakeSession]) -> None:
    store = FakeResponse(200, {
        APP_ID: {
            "success": True,
            "data": {
                "name": "Monster Hunter Wilds",
                "header_image": "https://example.invalid/h.jpg",
                "short_description": "説明",
                "developers": ["CAPCOM"],
                "release_date": {"date": "2025年2月28日"},
            },
        }
    })
    use_fake_session(FakeSession([store, SUMMARY_PAGE]))

    details = fetch_app_details(APP_ID)

    assert details["name"] == "Monster Hunter Wilds"
    assert details["developers"] == ["CAPCOM"]
    assert details["positive_rate"] == 75.0


def test_fetch_app_details_falls_back_when_store_api_fails(
    use_fake_session: Callable[[FakeSession], FakeSession],
) -> None:
    # ストア詳細APIは 5xx が続いて失敗、レビューサマリーは成功
    session = use_fake_session(FakeSession([
        FakeResponse(503), FakeResponse(503), FakeResponse(503),
        SUMMARY_PAGE,
    ]))

    details = fetch_app_details(APP_ID)

    assert details["name"] == f"Steam App {APP_ID}"
    assert details["header_image"] == steam_client.STEAM_HEADER_CDN_URL.format(app_id=APP_ID)
    assert "レビュー分析は続行します" in details["short_description"]
    assert details["review_score_desc"] == "Mixed"
    assert details["total_reviews"] == 200
    assert details["positive_rate"] == 75.0
    assert session.calls[-1]["url"] == steam_client.STEAM_REVIEWS_API_URL


def test_fetch_app_details_falls_back_when_store_returns_success_false(
    use_fake_session: Callable[[FakeSession], FakeSession],
) -> None:
    use_fake_session(FakeSession([FakeResponse(200, {APP_ID: {"success": False}}), SUMMARY_PAGE]))

    details = fetch_app_details(APP_ID)

    assert details["name"] == f"Steam App {APP_ID}"
    assert details["total_reviews"] == 200


def test_fetch_app_details_raises_when_both_fail(
    use_fake_session: Callable[[FakeSession], FakeSession],
) -> None:
    use_fake_session(FakeSession([FakeResponse(404), FakeResponse(404)]))

    with pytest.raises(SteamAPIError):
        fetch_app_details(APP_ID)
