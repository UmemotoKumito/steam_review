"""extract_app_id のテスト."""

from __future__ import annotations

from typing import Optional

import pytest

from core.steam_client import extract_app_id


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("https://store.steampowered.com/app/2246340/Monster_Hunter_Wilds/", "2246340"),
        ("https://store.steampowered.com/agecheck/app/2246340/", "2246340"),
        ("https://store.steampowered.com/app/2246340", "2246340"),
        ("https://store.steampowered.com/app/2246340?l=japanese", "2246340"),
        ("2246340", "2246340"),
        ("  2246340  ", "2246340"),
    ],
    ids=["通常URL", "agecheck URL", "末尾スラッシュなし", "クエリ付きURL", "数字のみ", "前後空白付き数字"],
)
def test_extract_app_id_valid(text: str, expected: str) -> None:
    assert extract_app_id(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "Monster Hunter Wilds",
        "https://store.steampowered.com/",
        "https://store.steampowered.com/app/abc/",
        "https://store.steampowered.com/app/2246340abc/",
        "12a34",
    ],
    ids=["空文字", "空白のみ", "ゲーム名", "AppIDなしURL", "数字でないID", "数字の後に文字", "英数字混在"],
)
def test_extract_app_id_invalid(text: str) -> None:
    assert extract_app_id(text) is None


def test_extract_app_id_none() -> None:
    value: Optional[str] = None
    assert extract_app_id(value) is None  # type: ignore[arg-type]
