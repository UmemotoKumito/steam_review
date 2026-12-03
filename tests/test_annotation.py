"""core/annotation.py のテスト（抽出の再現性・層化、ラベルの検証・CSV入出力・統合）."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest

from core.annotation import (
    LABEL_COLUMNS,
    NONE_ASPECT,
    build_sentence_pool,
    decode_aspects,
    encode_aspects,
    labels_to_csv_bytes,
    make_label_record,
    merge_labels,
    read_labels_csv,
    stratified_sample,
    validate_annotator_id,
)
from core.keyword_classifier import ASPECT_IDS, match_aspects
from core.steam_client import normalize_review

FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def reviews() -> List[Dict[str, Any]]:
    raw: List[Dict[str, Any]] = []
    for name in ("get_app_reviews_2246340_recent5.json", "get_app_reviews_rare_fields_excerpt.json"):
        with open(FIXTURE_DIR / name, encoding="utf-8") as f:
            raw += json.load(f)["response"]["reviews"]
    normalized = [normalize_review(r) for r in raw]
    # 記号だけのレビューと、短い通常のレビューを足す（前者だけが候補から除かれることの確認用）
    normalized.append(normalize_review({"recommendationid": "999", "review": "⣿⣿⣿⣿⣿⣿\n⣿⣿⣿⣿⣿⣿", "voted_up": True}))
    normalized.append(normalize_review({"recommendationid": "998", "review": "最高。", "voted_up": True}))
    return normalized


@pytest.fixture(scope="module")
def pool(reviews: List[Dict[str, Any]]) -> pd.DataFrame:
    return build_sentence_pool(reviews, "2246340", "japanese")


def _sample(pool: pd.DataFrame, n: int = 2, seed: int = 42) -> pd.DataFrame:
    return stratified_sample(pool, match_aspects, ASPECT_IDS, n_per_stratum=n, seed=seed)


# ---------------------------------------------------------------------------
# 候補の作成
# ---------------------------------------------------------------------------
def test_sentence_pool(pool: pd.DataFrame) -> None:
    assert len(pool) > 20
    assert pool["sample_id"].is_unique
    first = pool.iloc[0]
    assert first["sample_id"] == f"{first['recommendationid']}-{first['sentence_index']}"
    # 記号だけの文は除外し、通常の文は残す
    assert (pool["recommendationid"] == "999").sum() == 0
    assert pool.loc[pool["recommendationid"] == "998", "sentence"].tolist() == ["最高。"]
    assert not any("steamid" in c for c in pool.columns)


# ---------------------------------------------------------------------------
# 層化ランダム抽出
# ---------------------------------------------------------------------------
def test_sample_is_reproducible_with_seed(pool: pd.DataFrame) -> None:
    a, b = _sample(pool, seed=7), _sample(pool, seed=7)
    pd.testing.assert_frame_equal(a, b)
    c = _sample(pool, seed=8)
    assert a["sample_id"].tolist() != c["sample_id"].tolist()


def test_sample_does_not_depend_on_input_order(pool: pd.DataFrame) -> None:
    shuffled = pool.sample(frac=1.0, random_state=123).reset_index(drop=True)
    pd.testing.assert_frame_equal(_sample(pool), _sample(shuffled))


def test_sample_is_stratified_including_none(pool: pd.DataFrame) -> None:
    sample = _sample(pool, n=2)
    counts = sample["stratum"].value_counts()
    assert NONE_ASPECT in counts.index                 # 「該当なし」からも抽出
    assert (counts <= 2).all()                         # 各層から最大 n 件
    assert sample["sample_id"].is_unique               # 同じ文を2回抽出しない
    # 層の文は、その層の項目に実際に予測されている
    for _, row in sample.iterrows():
        predicted = match_aspects(row["sentence"])
        if row["stratum"] == NONE_ASPECT:
            assert predicted == []
        else:
            assert row["stratum"] in predicted
    # 件数の足りる層は n 件ずつ取れている
    pool_pred = pool["sentence"].map(match_aspects)
    none_size = int((pool_pred.map(len) == 0).sum())
    assert counts[NONE_ASPECT] == min(2, none_size)
    # stratum_size は、その層に予測された候補の総数（後で重み付けし直すための記録）
    for stratum, size in zip(sample["stratum"], sample["stratum_size"]):
        expected = none_size if stratum == NONE_ASPECT else int(pool_pred.map(lambda p: stratum in p).sum())
        assert int(size) == expected


def test_sample_display_order_is_shuffled(pool: pd.DataFrame) -> None:
    sample = _sample(pool, n=3)
    assert sample["display_order"].tolist() == list(range(len(sample)))
    # 層ごとに固まって並ばない（予測項目が並び順から推測できないように）
    strata = sample["stratum"].tolist()
    assert strata != sorted(strata)


def test_sample_of_empty_pool() -> None:
    empty = build_sentence_pool([], "1", "japanese")
    assert stratified_sample(empty, match_aspects, ASPECT_IDS).empty


# ---------------------------------------------------------------------------
# ラベルの作成・検証
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("value", ["A01", "annotator_2", "r-3"])
def test_valid_annotator_ids(value: str) -> None:
    assert validate_annotator_id(f" {value} ") == value


@pytest.mark.parametrize("value", ["", "  ", "田中太郎", "taro@example.com", "taro yamada", "x" * 33])
def test_invalid_annotator_ids(value: str) -> None:
    with pytest.raises(ValueError):
        validate_annotator_id(value)


def test_encode_decode_aspects() -> None:
    assert encode_aspects(["gameplay", "performance"]) == "gameplay|performance"
    assert encode_aspects([]) == NONE_ASPECT
    assert decode_aspects("gameplay|performance") == frozenset({"gameplay", "performance"})
    assert decode_aspects(NONE_ASPECT) == frozenset()
    assert decode_aspects("") == frozenset()


def _item(pool: pd.DataFrame) -> Dict[str, Any]:
    return _sample(pool).iloc[0].to_dict()


def test_make_label_record(pool: pd.DataFrame) -> None:
    item = _item(pool)
    stamp = datetime(2026, 11, 26, 7, 0, tzinfo=timezone.utc)
    rec = make_label_record(item, "A01", ["performance", "gameplay"], False, "negative", ASPECT_IDS, stamp)
    assert set(rec) == set(LABEL_COLUMNS)
    assert rec["aspects"] == "gameplay|performance"
    assert rec["labeled_at"] == "2026-11-26T07:00:00+00:00"
    # 層（=分類器の予測）はラベルに残さない
    assert "stratum" not in rec

    none = make_label_record(item, "A01", [], True, "neutral", ASPECT_IDS, stamp)
    assert none["aspects"] == NONE_ASPECT


@pytest.mark.parametrize(
    ("aspects", "is_none", "polarity"),
    [
        (["performance"], True, "positive"),   # 項目と「該当なし」の両方
        ([], False, "positive"),               # どちらも未選択
        (["unknown"], False, "positive"),      # 未知の項目
        (["performance"], False, None),        # 極性未選択
        (["performance"], False, "good"),      # 未知の極性
    ],
)
def test_make_label_record_rejects_invalid(pool: pd.DataFrame, aspects, is_none, polarity) -> None:
    with pytest.raises(ValueError):
        make_label_record(_item(pool), "A01", aspects, is_none, polarity, ASPECT_IDS)


# ---------------------------------------------------------------------------
# CSV入出力・統合
# ---------------------------------------------------------------------------
def _labels(pool: pd.DataFrame, annotator: str, polarity: str, minute: int) -> pd.DataFrame:
    stamp = datetime(2026, 11, 26, 7, minute, tzinfo=timezone.utc)
    sample = _sample(pool)
    return pd.DataFrame([
        make_label_record(row.to_dict(), annotator, ["gameplay"], False, polarity, ASPECT_IDS, stamp)
        for _, row in sample.head(3).iterrows()
    ])


def test_csv_roundtrip_with_bom(pool: pd.DataFrame) -> None:
    labels = _labels(pool, "A01", "positive", 0)
    data = labels_to_csv_bytes(labels)
    assert data.startswith(b"\xef\xbb\xbf")
    back = read_labels_csv(data)
    assert back.shape == labels.shape
    assert list(back.columns) == LABEL_COLUMNS
    assert back["sample_id"].tolist() == labels["sample_id"].tolist()
    assert back["review_voted_up"].tolist() == labels["review_voted_up"].tolist()
    assert "stratum" not in back.columns


def test_read_drops_unknown_and_personal_columns(pool: pd.DataFrame) -> None:
    labels = _labels(pool, "A01", "positive", 0).assign(steamid="76561190000000001", memo="x")
    back = read_labels_csv(labels.to_csv(index=False).encode("utf-8"))
    assert "steamid" not in back.columns and "memo" not in back.columns
    assert b"76561190000000001" not in labels_to_csv_bytes(back)


def test_read_rejects_bad_rows(pool: pd.DataFrame) -> None:
    labels = _labels(pool, "A01", "positive", 0)
    with pytest.raises(ValueError):
        read_labels_csv(labels.assign(polarity="good").to_csv(index=False).encode())
    with pytest.raises(ValueError):
        read_labels_csv(labels.assign(annotator_id="taro@example.com").to_csv(index=False).encode())
    with pytest.raises(ValueError):
        read_labels_csv(labels.drop(columns=["aspects"]).to_csv(index=False).encode())


def test_merge_keeps_latest_per_annotator(pool: pd.DataFrame) -> None:
    old = _labels(pool, "A01", "positive", 0)
    new = _labels(pool, "A01", "negative", 5)
    other = _labels(pool, "B02", "neutral", 1)
    merged = merge_labels([new, other, old])            # 順番によらず新しい方が残る
    assert len(merged) == 6
    a01 = merged[merged["annotator_id"] == "A01"]
    assert set(a01["polarity"]) == {"negative"}
    assert set(merged["annotator_id"]) == {"A01", "B02"}


def test_merge_empty() -> None:
    assert merge_labels([]).empty
