"""Steamレビュー本文の前処理モジュール.

BBCode除去・文分割・判定用フラグ付与を担当する。
UI（Streamlit等）に依存せず、標準ライブラリ（re, unicodedata）のみで実装する。

Note:
    ここでは除外対象かどうかの「フラグを付けるだけ」で、レビューを捨てない。
    分類・集計から除外するかは、後でUIから切り替えられるようにする。
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# BBCode除去
# ---------------------------------------------------------------------------
# Steamレビューで使えるBBCodeタグ。ここにないタグ（例: 日本語レビューの「[追記]」）は本文として残す
_BBCODE_TAGS = (
    "h1", "h2", "h3", "b", "u", "i", "strike", "spoiler", "noparse", "hr",
    "url", "list", "olist", "quote", "code", "table", "tr", "th", "td", "img",
)
_TAG_ALT = "|".join(_BBCODE_TAGS)

# [img]...[/img] は画像URLなので中身ごと消す
_IMG_BLOCK_PATTERN = re.compile(r"\[img\].*?\[/img\]", re.IGNORECASE | re.DOTALL)
# 見出し・区切り線・表の行・リスト終端は改行に置き換え、文の境界として扱う
_BLOCK_TAG_PATTERN = re.compile(
    r"\[/?(?:h1|h2|h3|hr|tr|list|olist|quote|code|table)(?:=[^\]]*)?\]", re.IGNORECASE
)
# リスト項目 [*] は改行に置き換える
_LIST_ITEM_PATTERN = re.compile(r"\[\*\]")
# 残りのインラインタグ（[b] [/b] [url=...] [spoiler] など）はタグだけ消して中身を残す
_INLINE_TAG_PATTERN = re.compile(rf"\[/?(?:{_TAG_ALT})(?:=[^\]]*)?\]", re.IGNORECASE)

# ブロックタグの置換位置を示す一時マーカー。隣接するタグ（[/olist] の直前の改行など）を
# 1つの改行にまとめるために使い、元の段落区切り（空行）とは区別する
_BLOCK_MARK = "\x00"
_BLOCK_MARK_RUN_PATTERN = re.compile(rf"[\s{_BLOCK_MARK}]*{_BLOCK_MARK}[\s{_BLOCK_MARK}]*")

# ゼロ幅文字・BOM（実データの本文先頭に混入していることがある）
_INVISIBLE_PATTERN = re.compile("[​‌‍⁠﻿]")
_MULTI_NEWLINE_PATTERN = re.compile(r"\n{3,}")
_INLINE_SPACES_PATTERN = re.compile(r"[ \t]+")


def strip_bbcode(text: str) -> str:
    """Steamレビュー特有のBBCodeを除去し、本文だけを残す.

    - [b] [i] [u] [strike] [spoiler] [url=...] などはタグだけ消し、中身の文字列は残す
    - [img]...[/img] は中身（画像URL）ごと消す
    - [h1] [hr] [list] [*] などのブロック要素は改行に置き換える
    - ゼロ幅文字を除き、改行コードを \\n に揃え、余分な空白・空行を詰める

    Args:
        text: レビュー本文（BBCodeを含み得る）。

    Returns:
        BBCodeを除去した本文。空・None の場合は空文字。
    """
    if not text:
        return ""

    result = text.replace("\r\n", "\n").replace("\r", "\n").replace(_BLOCK_MARK, "")
    result = _INVISIBLE_PATTERN.sub("", result)
    result = _IMG_BLOCK_PATTERN.sub("", result)
    result = _BLOCK_TAG_PATTERN.sub(_BLOCK_MARK, result)
    result = _LIST_ITEM_PATTERN.sub(_BLOCK_MARK, result)
    result = _INLINE_TAG_PATTERN.sub("", result)
    # ブロックタグとその前後の空白・改行をまとめて1つの改行にする
    result = _BLOCK_MARK_RUN_PATTERN.sub("\n", result)

    lines = [_INLINE_SPACES_PATTERN.sub(" ", line).strip() for line in result.split("\n")]
    result = "\n".join(lines)
    result = _MULTI_NEWLINE_PATTERN.sub("\n\n", result)
    return result.strip()


# ---------------------------------------------------------------------------
# 文分割
# ---------------------------------------------------------------------------
# 文末の直後に続く閉じ括弧・引用符（「〜した！」のように文末記号の後に来るもの）
_CLOSERS = "」』）)】]\"'”’"
# 日本語の文末: 。！？!? の連続（後ろに空白がなくても区切る）
# 英語の文末: . の連続の後に空白か行末（"3.5" や "ver.1.2" は区切らない）
_SENTENCE_END_PATTERN = re.compile(
    rf"(?:[。！？!?]+[{re.escape(_CLOSERS)}]*)|(?:\.+[{re.escape(_CLOSERS)}]*(?=\s|$))"
)


def _has_word_char(text: str) -> bool:
    """文字（L*）または数字（N*）を1つ以上含むか."""
    return any(unicodedata.category(ch)[0] in ("L", "N") for ch in text)


def _join_fragments(left: str, right: str) -> str:
    """2つの断片を結合する。両側がASCIIのときだけ空白を挟む（英語の単語がくっつかないように）."""
    if not left:
        return right
    if not right:
        return left
    if left[-1].isascii() and right[0].isascii():
        return f"{left} {right}"
    return f"{left}{right}"


def split_sentences(text: str, min_length: int = 2) -> List[str]:
    """レビュー本文を文単位に分割する.

    区切り:
        - 改行
        - 日本語の文末記号（。！？!?）。後ろに空白がなくても区切る
        - 英語のピリオド（. の後に空白または行末があるとき）

    極端に短い断片（空白を除いて min_length 文字未満）や、文字・数字を含まない断片
    （「！！！」「w」など）は前の文に結合する。先頭が短い断片の場合は次の文に結合する。

    Args:
        text: 分割する本文。BBCodeを含む場合は先に strip_bbcode() を通すこと。
        min_length: これ未満の長さの断片を前の文に結合する（既定: 2）。

    Returns:
        前後の空白を除いた文のリスト。空文字なら空リスト。
    """
    if not text or not text.strip():
        return []

    raw_fragments: List[str] = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        pos = 0
        for match in _SENTENCE_END_PATTERN.finditer(line):
            raw_fragments.append(line[pos:match.end()])
            pos = match.end()
        raw_fragments.append(line[pos:])

    sentences: List[str] = []
    pending = ""  # 先頭に来た短い断片を、次の文の頭に付けるための保留
    for fragment in raw_fragments:
        fragment = fragment.strip()
        if not fragment:
            continue
        is_short = len(fragment) < min_length or not _has_word_char(fragment)
        if is_short:
            if sentences:
                sentences[-1] = _join_fragments(sentences[-1], fragment)
            else:
                pending = _join_fragments(pending, fragment)
            continue
        sentences.append(_join_fragments(pending, fragment))
        pending = ""

    if pending:
        # 全体が短い断片だけだった場合も、内容は捨てずに1文として返す
        sentences.append(pending)
    return sentences


# ---------------------------------------------------------------------------
# 判定用フラグ
# ---------------------------------------------------------------------------
_URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)


def compute_text_flags(text: str, symbol_ratio_threshold: float = 0.3) -> Dict[str, Any]:
    """除外判定に使うフラグを計算する（ここでは判定だけ行い、レビューは除外しない）.

    Args:
        text: レビュー本文（BBCodeを含んでよい。内部で strip_bbcode() を通す）。
        symbol_ratio_threshold: 空白以外の文字のうち、文字・数字の割合がこの値未満なら
            「記号だけ」とみなす（既定: 0.3）。ASCIIアートや絵文字だけのレビューを想定。

    Returns:
        次のキーを持つ辞書:
            - clean_text (str): BBCode除去後の本文
            - char_count (int): 本文の文字数（空白・改行を除く）
            - is_empty (bool): 本文が空
            - is_symbol_only (bool): ASCIIアートや記号・絵文字だけのレビュー
            - is_url_only (bool): URLだけのレビュー（URL以外に文字・数字を含まない）
    """
    clean = strip_bbcode(text or "")
    non_space = [ch for ch in clean if not ch.isspace()]
    char_count = len(non_space)

    urls = _URL_PATTERN.findall(clean)
    without_urls = _URL_PATTERN.sub(" ", clean)
    is_url_only = bool(urls) and not _has_word_char(without_urls)

    # URLだけのレビューは「記号だけ」とは別扱いにするため、URLを除いた部分で比率を見る
    is_symbol_only = False
    remaining = [ch for ch in without_urls if not ch.isspace()]
    if remaining and not is_url_only:
        word_chars = sum(1 for ch in remaining if unicodedata.category(ch)[0] in ("L", "N"))
        is_symbol_only = (word_chars / len(remaining)) < symbol_ratio_threshold

    return {
        "clean_text": clean,
        "char_count": char_count,
        "is_empty": char_count == 0,
        "is_symbol_only": is_symbol_only,
        "is_url_only": is_url_only,
    }
