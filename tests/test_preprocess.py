"""core/preprocess.py（BBCode除去・文分割・判定フラグ）のテスト."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.preprocess import compute_text_flags, split_sentences, strip_bbcode

FIXTURE_DIR = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# strip_bbcode
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[b]太字[/b]と[i]斜体[/i]", "太字と斜体"),
        ("[u]下線[/u][strike]取り消し[/strike]", "下線取り消し"),
        ("ネタバレ注意: [spoiler]犯人は彼[/spoiler]", "ネタバレ注意: 犯人は彼"),
        ("詳細は[url=https://example.com/a?b=1]こちら[/url]", "詳細はこちら"),
        ("[URL=https://example.com]大文字タグ[/URL]", "大文字タグ"),
        ("[h1]良い点[/h1]戦闘が楽しい", "良い点\n戦闘が楽しい"),
        ("[list][*]戦闘[*]音楽[/list]", "戦闘\n音楽"),
        ("[olist]\n[*]one\n[*]two\n[/olist]", "one\ntwo"),
        ("前[hr][/hr]後", "前\n後"),
        ("画像[img]https://example.com/x.png[/img]あり", "画像あり"),
        ("[quote=author]引用文[/quote]本文", "引用文\n本文"),
        ("[table][tr][th]項目[/th][td]評価[/td][/tr][/table]", "項目評価"),
    ],
    ids=["b/i", "u/strike", "spoiler", "url=", "大文字URL", "h1", "list", "olist改行",
         "hr", "img", "quote=", "table"],
)
def test_strip_bbcode(text: str, expected: str) -> None:
    assert strip_bbcode(text) == expected


def test_strip_bbcode_keeps_non_bbcode_brackets() -> None:
    """日本語レビューでよく使われる [追記] などはBBCodeではないので残す."""
    assert strip_bbcode("[追記] 修正された [10/10]") == "[追記] 修正された [10/10]"


def test_strip_bbcode_normalizes_whitespace() -> None:
    text = "​先頭にゼロ幅空白\r\n\r\n\r\n\r\n  行頭の空白   と  連続空白  "
    assert strip_bbcode(text) == "先頭にゼロ幅空白\n\n行頭の空白 と 連続空白"


@pytest.mark.parametrize("text", ["", None])
def test_strip_bbcode_empty(text: str) -> None:
    assert strip_bbcode(text) == ""


def test_strip_bbcode_on_fixture_developer_response() -> None:
    """実データ（開発者返信）に含まれる大文字の [URL=...] を除去できる."""
    with open(FIXTURE_DIR / "get_app_reviews_rare_fields_excerpt.json", encoding="utf-8") as f:
        reviews = json.load(f)["response"]["reviews"]
    raw = next(r["developer_response"] for r in reviews if r["recommendationid"] == "240588564")
    cleaned = strip_bbcode(raw)
    assert "[URL" not in cleaned and "[/URL]" not in cleaned
    assert "（Steam 成就集合现已进入测试阶段）" in cleaned


# ---------------------------------------------------------------------------
# split_sentences
# ---------------------------------------------------------------------------
def test_split_japanese() -> None:
    text = "戦闘が楽しい。でも重い！最適化して？"
    assert split_sentences(text) == ["戦闘が楽しい。", "でも重い！", "最適化して？"]


def test_split_japanese_halfwidth_marks_and_closers() -> None:
    text = "最高!?「神ゲーだ！」と思った。"
    assert split_sentences(text) == ["最高!?", "「神ゲーだ！」", "と思った。"]


def test_split_on_newlines() -> None:
    text = "良い点\n戦闘が楽しい\n\n悪い点\n動作が重い"
    assert split_sentences(text) == ["良い点", "戦闘が楽しい", "悪い点", "動作が重い"]


def test_split_english() -> None:
    text = "Great game. Runs at 60 fps! Would I buy again? Yes."
    assert split_sentences(text) == [
        "Great game.", "Runs at 60 fps!", "Would I buy again?", "Yes.",
    ]


def test_split_english_keeps_decimals_and_versions() -> None:
    text = "Version 1.2.3 fixed it. Rated 9.5 out of 10."
    assert split_sentences(text) == ["Version 1.2.3 fixed it.", "Rated 9.5 out of 10."]


def test_split_mixed_japanese_english() -> None:
    text = "グラフィックは綺麗。But the PC port is bad. 最適化に期待！"
    assert split_sentences(text) == [
        "グラフィックは綺麗。", "But the PC port is bad.", "最適化に期待！",
    ]


def test_split_merges_short_fragments_into_previous() -> None:
    # 「w」「草」は1文字、「！！」は文字を含まないので前の文に結合する
    text = "面白い。\nw\n草\nでも高い。\n！！"
    assert split_sentences(text) == ["面白い。w草", "でも高い。！！"]


def test_split_merges_short_english_fragment_with_space() -> None:
    assert split_sentences("Good game.\nA\nBad port.") == ["Good game. A", "Bad port."]


def test_split_leading_short_fragment_joins_next() -> None:
    assert split_sentences("w\n面白い") == ["w面白い"]


def test_split_only_short_fragments_is_kept() -> None:
    assert split_sentences("👍") == ["👍"]


def test_split_min_length_parameter() -> None:
    # 「良い。」「悪い。」は3文字なので、min_length=4 なら短い断片として結合される
    assert split_sentences("良い。悪い。", min_length=3) == ["良い。", "悪い。"]
    assert split_sentences("良い。悪い。", min_length=4) == ["良い。悪い。"]


@pytest.mark.parametrize("text", ["", "   ", "\n\n", None])
def test_split_empty(text: str) -> None:
    assert split_sentences(text) == []


def test_split_after_strip_bbcode() -> None:
    text = "[h1]良い点[/h1][list][*]戦闘が爽快。[*]BGMが最高！[/list]"
    assert split_sentences(strip_bbcode(text)) == ["良い点", "戦闘が爽快。", "BGMが最高！"]


# ---------------------------------------------------------------------------
# compute_text_flags
# ---------------------------------------------------------------------------
def test_flags_normal_review() -> None:
    flags = compute_text_flags("[b]戦闘が楽しい。[/b] 10/10")
    assert flags["clean_text"] == "戦闘が楽しい。 10/10"
    assert flags["char_count"] == 12  # 空白を除く
    assert flags["is_empty"] is False
    assert flags["is_symbol_only"] is False
    assert flags["is_url_only"] is False


@pytest.mark.parametrize(
    "text",
    [
        "⣿⣿⣿⣿⣿⣿\n⣿⡟⠋⠉⠙⢿\n⣿⣇⣀⣀⣠⣾",           # 点字ASCIIアート
        "░░░▄▄▄▄▀▀▀▀▀▀▀▀▄▄▄▄░░░\n░░█░░░░░░░░░░░░█░░",  # ブロック文字アート
        "👍👍👍",
        "!!!!!!!!",
        "( ´∀｀ )",
    ],
    ids=["点字アート", "ブロックアート", "絵文字", "感嘆符", "顔文字"],
)
def test_flags_symbol_only(text: str) -> None:
    flags = compute_text_flags(text)
    assert flags["is_symbol_only"] is True
    assert flags["is_url_only"] is False


@pytest.mark.parametrize(
    "text",
    [
        "https://www.youtube.com/watch?v=xxxx",
        "  www.example.com  ",
        "https://a.example.com/1\nhttps://b.example.com/2",
        "[url=https://example.com]https://example.com[/url]",
    ],
)
def test_flags_url_only(text: str) -> None:
    flags = compute_text_flags(text)
    assert flags["is_url_only"] is True
    assert flags["is_symbol_only"] is False


def test_flags_url_with_comment_is_not_url_only() -> None:
    flags = compute_text_flags("この動画を見て https://example.com/v")
    assert flags["is_url_only"] is False


@pytest.mark.parametrize("text", ["", "   ", "[b][/b]", None])
def test_flags_empty(text: str) -> None:
    flags = compute_text_flags(text)
    assert flags["char_count"] == 0
    assert flags["is_empty"] is True
    assert flags["is_symbol_only"] is False
    assert flags["is_url_only"] is False


def test_flags_on_fixture_reviews_are_normal() -> None:
    """実データの通常レビューは除外フラグが立たない."""
    with open(FIXTURE_DIR / "get_app_reviews_2246340_recent5.json", encoding="utf-8") as f:
        reviews = json.load(f)["response"]["reviews"]
    for r in reviews:
        flags = compute_text_flags(r["review"])
        assert flags["char_count"] > 0
        assert not flags["is_symbol_only"]
        assert not flags["is_url_only"]
