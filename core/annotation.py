"""正解ラベル付け（アノテーション）のためのロジック.

文の抽出（層化ランダム抽出）、ラベルの検証・CSV入出力・複数人分の統合を担当する。
UI（Streamlit等）に依存しない純粋なロジック層として設計している。

Note:
    バイアス防止のため、抽出に使った層（＝分類器の予測項目）はラベルCSVにも画面にも出さない。
    同じデータ・同じシード・同じ件数なら同じ抽出結果が再現できるので、記録には残さない。
"""

from __future__ import annotations

import io
import re
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from core.preprocess import compute_text_flags, split_sentences, strip_bbcode

LABEL_SCHEMA_VERSION = "1"
NONE_ASPECT = "none"
POLARITY_LABELS = ("positive", "negative", "neutral")
ASPECT_SEPARATOR = "|"

# ラベルCSVの列（この列だけを読み書きする。個人を特定しうる列は持たない）
LABEL_COLUMNS = [
    "sample_id", "annotator_id", "aspects", "polarity", "labeled_at",
    "app_id", "language", "recommendationid", "sentence_index", "sentence",
    "review_voted_up", "sample_seed", "n_per_stratum", "label_schema_version",
]
# 抽出結果（ラベル付け対象）の列
SAMPLE_COLUMNS = [
    "sample_id", "app_id", "language", "recommendationid", "sentence_index",
    "sentence", "review_voted_up", "stratum", "stratum_size", "display_order",
    "sample_seed", "n_per_stratum",
]

# 担当者IDは仮名（例: A01）に限る。氏名やメールアドレスを入れさせない
_ANNOTATOR_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


# ---------------------------------------------------------------------------
# 抽出
# ---------------------------------------------------------------------------
def build_sentence_pool(
    reviews: List[Dict[str, Any]], app_id: str, language: str,
) -> pd.DataFrame:
    """レビューを文に分割し、ラベル付け候補の一覧を作る.

    ASCIIアート・記号だけ・URLだけの文は、判断材料がないため候補から除く。

    Args:
        reviews: normalize_review() 済みのレビューのリスト。
        app_id: SteamのAppID。
        language: 取得言語。

    Returns:
        sample_id（"{recommendationid}-{文番号}"）, app_id, language, recommendationid,
        sentence_index, sentence, review_voted_up, review_text 列を持つDataFrame。
    """
    rows: List[Dict[str, Any]] = []
    for review in reviews:
        clean = strip_bbcode(review.get("review", ""))
        for index, sentence in enumerate(split_sentences(clean)):
            flags = compute_text_flags(sentence)
            if flags["is_empty"] or flags["is_symbol_only"] or flags["is_url_only"]:
                continue
            rec_id = str(review["recommendationid"])
            rows.append({
                "sample_id": f"{rec_id}-{index}",
                "app_id": str(app_id),
                "language": language,
                "recommendationid": rec_id,
                "sentence_index": index,
                "sentence": sentence,
                "review_voted_up": bool(review.get("voted_up", False)),
                "review_text": clean,
            })
    return pd.DataFrame(rows, columns=[
        "sample_id", "app_id", "language", "recommendationid", "sentence_index",
        "sentence", "review_voted_up", "review_text",
    ])


def stratified_sample(
    pool: pd.DataFrame,
    predict_aspects: Callable[[str], Sequence[str]],
    aspect_ids: Sequence[str],
    n_per_stratum: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """分類器の予測項目ごとに均等に、「該当なし」からも抽出する（層化ランダム抽出）.

    - 層は「予測項目ごと」＋「該当なし」。複数項目に予測された文は、件数の少ない層から順に
      割り当てる（まれな項目の文を優先して確保するため）。同じ文は2回抽出しない。
    - 候補を sample_id 順に並べてから乱数を使うので、入力の並び順によらず同じ結果になる。
    - 表示順（display_order）も同じシードでシャッフルし、層ごとに固まらないようにする。

    Args:
        pool: build_sentence_pool() の結果。
        predict_aspects: 文 → 予測項目IDのリスト を返す関数（層分けにだけ使う）。
        aspect_ids: 層にする項目ID（この順は結果に影響しない）。
        n_per_stratum: 各層から抽出する件数（層の件数が足りなければ全件）。
        seed: 乱数シード。

    Returns:
        SAMPLE_COLUMNS ＋ review_text 列のDataFrame（display_order 順）。
        stratum は抽出に使った層、stratum_size はその層の候補数（重み付けの再計算用）。
    """
    if pool.empty:
        return pd.DataFrame(columns=SAMPLE_COLUMNS + ["review_text"])

    rng = np.random.default_rng(seed)
    ordered = pool.sort_values("sample_id").reset_index(drop=True)
    predicted = ordered["sentence"].map(lambda s: set(predict_aspects(s)))

    members: Dict[str, List[int]] = {aid: [] for aid in aspect_ids}
    members[NONE_ASPECT] = []
    for idx, aspects in predicted.items():
        if not aspects:
            members[NONE_ASPECT].append(idx)
        for aid in aspects:
            if aid in members:
                members[aid].append(idx)

    chosen: Dict[int, str] = {}
    # 件数の少ない層から抽出する（同数なら項目ID順で決定的に）
    for stratum in sorted(members, key=lambda k: (len(members[k]), k)):
        candidates = [i for i in members[stratum] if i not in chosen]
        if not candidates:
            continue
        picked = rng.permutation(candidates)[: min(n_per_stratum, len(candidates))]
        for i in picked:
            chosen[int(i)] = stratum

    sample = ordered.loc[sorted(chosen)].copy()
    sample["stratum"] = [chosen[i] for i in sample.index]
    sample["stratum_size"] = sample["stratum"].map(lambda k: len(members[k]))
    sample["display_order"] = rng.permutation(len(sample))
    sample["sample_seed"] = int(seed)
    sample["n_per_stratum"] = int(n_per_stratum)
    sample = sample.sort_values("display_order").reset_index(drop=True)
    return sample[SAMPLE_COLUMNS + ["review_text"]]


# ---------------------------------------------------------------------------
# ラベルの作成・検証
# ---------------------------------------------------------------------------
def validate_annotator_id(annotator_id: str) -> str:
    """担当者IDを検証して返す。仮名（英数字・_・-、32文字まで）だけを受け付ける.

    Raises:
        ValueError: 氏名・メールアドレスなど、仮名でない値の場合。
    """
    value = (annotator_id or "").strip()
    if not _ANNOTATOR_ID_PATTERN.match(value):
        raise ValueError(
            "担当者IDは英数字・「_」「-」だけの仮名（例: A01）にしてください。"
            "氏名やメールアドレスは使わないでください。"
        )
    return value


def encode_aspects(aspects: Iterable[str]) -> str:
    """項目IDのリストをCSV用の文字列にする（"performance|gameplay"、該当なしは "none"）."""
    items = sorted(set(aspects))
    return ASPECT_SEPARATOR.join(items) if items else NONE_ASPECT


def decode_aspects(value: Any) -> frozenset:
    """CSVの項目文字列を項目IDの集合にする（"none"・空は空集合）."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return frozenset()
    parts = [p.strip() for p in str(value).split(ASPECT_SEPARATOR) if p.strip()]
    return frozenset(p for p in parts if p != NONE_ASPECT)


def make_label_record(
    item: Dict[str, Any],
    annotator_id: str,
    aspects: Sequence[str],
    is_none: bool,
    polarity: str,
    valid_aspect_ids: Sequence[str],
    labeled_at: Optional[datetime] = None,
) -> Dict[str, Any]:
    """1件分のラベルを作る（入力を検証する）.

    Args:
        item: 抽出結果の1行（dict）。
        annotator_id: 担当者ID（仮名）。
        aspects: 選んだ項目IDのリスト。
        is_none: 「該当なし」を選んだか。
        polarity: "positive" / "negative" / "neutral"。
        valid_aspect_ids: 選択可能な項目ID。
        labeled_at: ラベル付け日時（省略時は現在時刻 UTC）。

    Returns:
        LABEL_COLUMNS のキーを持つ dict。

    Raises:
        ValueError: 項目と「該当なし」の両方/どちらも未選択、未知の項目・極性の場合。
    """
    annotator_id = validate_annotator_id(annotator_id)
    aspects = list(aspects)
    if is_none and aspects:
        raise ValueError("「該当なし」と項目は同時に選べません。どちらか一方にしてください。")
    if not is_none and not aspects:
        raise ValueError("項目を1つ以上選ぶか、「該当なし」を選んでください。")
    unknown = set(aspects) - set(valid_aspect_ids)
    if unknown:
        raise ValueError(f"未知の項目IDです: {sorted(unknown)}")
    if polarity not in POLARITY_LABELS:
        raise ValueError("極性（好評 / 不評 / 中立）を選んでください。")

    stamp = (labeled_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return {
        "sample_id": str(item["sample_id"]),
        "annotator_id": annotator_id,
        "aspects": encode_aspects([] if is_none else aspects),
        "polarity": polarity,
        "labeled_at": stamp.isoformat(timespec="seconds"),
        "app_id": str(item["app_id"]),
        "language": item["language"],
        "recommendationid": str(item["recommendationid"]),
        "sentence_index": int(item["sentence_index"]),
        "sentence": item["sentence"],
        "review_voted_up": bool(item["review_voted_up"]),
        "sample_seed": int(item["sample_seed"]),
        "n_per_stratum": int(item["n_per_stratum"]),
        "label_schema_version": LABEL_SCHEMA_VERSION,
    }


# ---------------------------------------------------------------------------
# CSV入出力・統合
# ---------------------------------------------------------------------------
def empty_labels() -> pd.DataFrame:
    """空のラベル表を返す."""
    return pd.DataFrame(columns=LABEL_COLUMNS)


def normalize_labels(df: pd.DataFrame) -> pd.DataFrame:
    """ラベル表を LABEL_COLUMNS だけに絞り、型をそろえる.

    想定外の列（steamid など個人を特定しうる列を含む）はすべて捨てる。

    Raises:
        ValueError: 必須列が足りない、担当者IDや極性が不正な行がある場合。
    """
    required = {"sample_id", "annotator_id", "aspects", "polarity", "sentence", "review_voted_up"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"ラベルCSVに必要な列がありません: {sorted(missing)}")

    out = df.reindex(columns=LABEL_COLUMNS).copy()
    if out.empty:
        return empty_labels()
    out["sample_id"] = out["sample_id"].astype(str)
    out["recommendationid"] = out["recommendationid"].astype(str)
    out["annotator_id"] = out["annotator_id"].astype(str).map(validate_annotator_id)
    out["aspects"] = out["aspects"].map(lambda v: encode_aspects(decode_aspects(v)))
    out["polarity"] = out["polarity"].astype(str).str.strip().str.lower()
    bad = ~out["polarity"].isin(POLARITY_LABELS)
    if bad.any():
        raise ValueError(f"極性が不正な行があります: {out.loc[bad, 'polarity'].unique().tolist()}")
    out["review_voted_up"] = out["review_voted_up"].map(
        lambda v: str(v).strip().lower() in ("true", "1") if not isinstance(v, bool) else v
    )
    return out.reset_index(drop=True)


def merge_labels(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """複数人・複数ファイルのラベルを統合する.

    同じ担当者が同じ文に複数回ラベルを付けている場合は、labeled_at が最新のものを残す。
    """
    frames = [normalize_labels(f) for f in frames if f is not None and not f.empty]
    if not frames:
        return empty_labels()
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values("labeled_at", kind="stable")
    merged = merged.drop_duplicates(["sample_id", "annotator_id"], keep="last")
    return merged.sort_values(["annotator_id", "sample_id"]).reset_index(drop=True)


def labels_to_csv_bytes(labels: pd.DataFrame) -> bytes:
    """ラベル表を UTF-8 BOM 付きCSVにする（Excelで文字化けしない）."""
    return normalize_labels(labels).to_csv(index=False).encode("utf-8-sig")


def read_labels_csv(data: bytes) -> pd.DataFrame:
    """ラベルCSV（BOMの有無は問わない）を読み込んで正規化する."""
    df = pd.read_csv(
        io.BytesIO(data),
        encoding="utf-8-sig",
        dtype={"sample_id": str, "recommendationid": str, "annotator_id": str, "app_id": str},
        keep_default_na=False,
    )
    return normalize_labels(df)
