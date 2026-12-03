"""AI要約に渡す代表レビューの選定（生成とは独立して単体テストできるようにしている）.

項目ごとに好評側・不評側からレビューを選ぶ。選定の基準は次の3つを組み合わせる。
    1. 参考になった度合い（weighted_vote_score と votes_up）
    2. 項目との関連度（埋め込み分類の類似度があればそれ、なければキーワードが当たった文があるか）
    3. 多様性（MMR: 既に選んだ抜粋と似ているものを減点し、同じ内容ばかり選ばない）
長いレビューは、項目に該当する文とその前後の文だけに切り詰める。

Note:
    埋め込み分類（ロードマップ1）は未実装のため、現状はキーワード方式の結果から選ぶ。
    分類結果に similarity 列（文と項目の類似度）があれば、それを関連度として使う。
    抜粋どうしの類似度は、埋め込み関数 embed_fn を渡せばコサイン類似度、なければ
    文字3-gramの重なり係数で代用する（標準ライブラリのみ）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import pandas as pd

from core.aggregator import review_aspect_table
from core.preprocess import compute_text_flags, split_sentences, strip_bbcode

# 項目・側（好評/不評）ごとの既定の件数。1項目あたり 12 + 12 = 24 件（要件: 20〜30件）
DEFAULT_PER_SIDE = 12
# 抜粋の最大文字数（該当文と前後の文を合わせたもの）
DEFAULT_MAX_EXCERPT_CHARS = 280
# 抜粋の最小文字数（これより短い抜粋は要約の根拠にならないので除く）
MIN_EXCERPT_CHARS = 10
# MMR の重み（1に近いほど「スコアの高さ」、0に近いほど「多様性」を重視）
DEFAULT_MMR_LAMBDA = 0.7

SIDES = ("positive", "negative")

SELECTION_COLUMNS = [
    "aspect_id", "side", "rank", "recommendationid", "excerpt",
    "votes_up", "weighted_vote_score", "helpfulness", "relevance", "score", "review_text",
]


@dataclass(frozen=True)
class SelectionConfig:
    """代表レビューの選定設定."""

    per_side: int = DEFAULT_PER_SIDE
    max_excerpt_chars: int = DEFAULT_MAX_EXCERPT_CHARS
    mmr_lambda: float = DEFAULT_MMR_LAMBDA
    # スコア = w_helpfulness × 参考になった度合い + w_relevance × 関連度
    w_helpfulness: float = 0.5
    w_relevance: float = 0.5


# ---------------------------------------------------------------------------
# 抜粋
# ---------------------------------------------------------------------------
def make_excerpt(
    sentences: Sequence[str], hit_indexes: Sequence[int], max_chars: int = DEFAULT_MAX_EXCERPT_CHARS,
) -> str:
    """該当する文（最初の該当文）とその前後1文を抜き出し、max_chars に収める.

    前後の文を足すと長すぎる場合は、該当文だけにする。該当文だけでも長い場合は末尾を「…」で切る。
    該当文がなければ先頭の文から作る。
    """
    if not sentences:
        return ""
    center = hit_indexes[0] if hit_indexes else 0
    center = min(max(center, 0), len(sentences) - 1)
    window = sentences[max(center - 1, 0): center + 2]
    text = "".join(window) if _is_cjk_heavy("".join(window)) else " ".join(window)
    if len(text) > max_chars:
        text = sentences[center]
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text.strip()


def _is_cjk_heavy(text: str) -> bool:
    """日本語・中国語が主体の文か（文を空白なしでつなぐかどうかの判定）."""
    if not text:
        return False
    cjk = sum(1 for ch in text if "぀" <= ch <= "ヿ" or "一" <= ch <= "鿿")
    return cjk / len(text) > 0.2


# ---------------------------------------------------------------------------
# 類似度・スコア
# ---------------------------------------------------------------------------
def char_ngrams(text: str, n: int = 3) -> frozenset:
    """空白を除いた文字 n-gram の集合（抜粋どうしの類似度に使う）."""
    compact = "".join(text.lower().split())
    if len(compact) < n:
        return frozenset([compact]) if compact else frozenset()
    return frozenset(compact[i: i + n] for i in range(len(compact) - n + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    """2つの集合の Jaccard 係数（0〜1）."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def overlap(a: frozenset, b: frozenset) -> float:
    """2つの集合の重なり係数（共通部分 ÷ 小さい方、0〜1）.

    MMR の重複判定に使う。短い抜粋が長い抜粋に丸ごと含まれる場合（「戦闘が爽快で面白い。」と、
    それを含む長いレビュー）も 1.0 になり、Jaccard 係数より重複を見逃しにくい。
    """
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def helpfulness(votes_up: Any, weighted_vote_score: Any, max_votes: int) -> float:
    """参考になった度合い（0〜1）.

    Steam の weighted_vote_score（0〜1、無ければ 0.5）と、votes_up を対数で正規化した値の平均。
    """
    wvs = 0.5 if weighted_vote_score is None or pd.isna(weighted_vote_score) else float(weighted_vote_score)
    votes = 0 if votes_up is None or pd.isna(votes_up) else max(int(votes_up), 0)
    votes_norm = math.log1p(votes) / math.log1p(max_votes) if max_votes > 0 else 0.0
    return 0.5 * min(max(wvs, 0.0), 1.0) + 0.5 * votes_norm


def mmr_select(
    candidates: List[Dict[str, Any]],
    k: int,
    similarity: Callable[[Dict[str, Any], Dict[str, Any]], float],
    mmr_lambda: float = DEFAULT_MMR_LAMBDA,
) -> List[Dict[str, Any]]:
    """MMR（Maximal Marginal Relevance）で k 件を選ぶ.

    各ステップで「λ × スコア − (1−λ) × 選択済みとの最大類似度」が最大の候補を選ぶ。
    同点は recommendationid の昇順で決める（結果を決定的にするため）。
    """
    remaining = sorted(candidates, key=lambda c: (-c["score"], str(c["recommendationid"])))
    selected: List[Dict[str, Any]] = []
    while remaining and len(selected) < k:
        best_i, best_val = 0, -math.inf
        for i, cand in enumerate(remaining):
            redundancy = max((similarity(cand, s) for s in selected), default=0.0)
            value = mmr_lambda * cand["score"] - (1 - mmr_lambda) * redundancy
            if value > best_val + 1e-12:
                best_i, best_val = i, value
        selected.append(remaining.pop(best_i))
    return selected


# ---------------------------------------------------------------------------
# 選定
# ---------------------------------------------------------------------------
def select_representatives(
    reviews: List[Dict[str, Any]],
    mentions: pd.DataFrame,
    aspects: Iterable[Dict[str, Any]],
    sentence_matcher: Optional[Callable[[str, str], bool]] = None,
    config: SelectionConfig = SelectionConfig(),
    embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
) -> pd.DataFrame:
    """項目ごとに、好評側・不評側の代表レビュー（抜粋）を選ぶ.

    Args:
        reviews: normalize_review() 済みのレビュー（recommendationid, review, voted_up,
            votes_up, weighted_vote_score を使う）。
        mentions: 分類結果（core.aggregator の共通形式）。sentence_index と similarity 列があれば、
            該当文の特定と関連度に使う（文単位の埋め込み分類）。
        aspects: 項目定義（id を使う）。
        sentence_matcher: (文, 項目ID) → その文が項目に該当するか。文単位の分類結果がないとき
            （キーワード方式）に、抜粋の中心にする文を探すために使う。
        config: 件数・抜粋の長さ・MMR などの設定。
        embed_fn: 抜粋のリスト → 埋め込みベクトルのリスト。あれば多様性の判定にコサイン類似度を使う。

    Returns:
        SELECTION_COLUMNS の列を持つDataFrame（項目・側・順位の順）。
        side は "positive"（その項目で好評）/ "negative"（不評）。
    """
    aspects = list(aspects)
    by_id = {str(r["recommendationid"]): r for r in reviews}
    if not by_id or mentions is None or mentions.empty:
        return pd.DataFrame(columns=SELECTION_COLUMNS)

    review_index = pd.DataFrame(
        [{"recommendationid": k, "voted_up": bool(v.get("voted_up"))} for k, v in by_id.items()]
    )
    polarity = review_aspect_table(review_index, mentions)          # (レビュー, 項目) → 好評/不評
    max_votes = max((int(r.get("votes_up") or 0) for r in by_id.values()), default=0)

    m = mentions.copy()
    m["recommendationid"] = m["recommendationid"].astype(str)
    has_sentences = "sentence_index" in m.columns
    has_similarity = "similarity" in m.columns
    # (項目ID, レビューID) → その分類結果の行。候補ごとに DataFrame を絞り込むと遅いため、先に1回だけ作る
    mentions_by_key: Dict[tuple, pd.DataFrame] = {
        (str(aid), str(rid)): group for (aid, rid), group in m.groupby(["aspect_id", "recommendationid"], sort=False)
    }
    empty_mentions = m.iloc[0:0]

    rows: List[Dict[str, Any]] = []
    sentence_cache: Dict[str, List[str]] = {}
    for aspect in aspects:
        aid = aspect["id"]
        aspect_rows = polarity[polarity["aspect_id"] == aid]
        for side in SIDES:
            want_positive = side == "positive"
            ids = aspect_rows.loc[aspect_rows["is_positive"].astype(bool) == want_positive, "recommendationid"]
            candidates: List[Dict[str, Any]] = []
            for rid in ids:
                review = by_id.get(str(rid))
                if review is None:
                    continue
                if rid not in sentence_cache:
                    sentence_cache[rid] = split_sentences(strip_bbcode(review.get("review", "")))
                sentences = sentence_cache[rid]
                own = mentions_by_key.get((str(aid), str(rid)), empty_mentions)
                if has_sentences and not own.empty:
                    hits = sorted(int(i) for i in own["sentence_index"].dropna())
                elif sentence_matcher is not None:
                    hits = [i for i, s in enumerate(sentences) if sentence_matcher(s, aid)]
                else:
                    hits = []
                excerpt = make_excerpt(sentences, hits, config.max_excerpt_chars)
                flags = compute_text_flags(excerpt)
                if flags["char_count"] < MIN_EXCERPT_CHARS or flags["is_symbol_only"] or flags["is_url_only"]:
                    continue
                if has_similarity and not own.empty and own["similarity"].notna().any():
                    relevance = float(own["similarity"].max())
                else:
                    relevance = 1.0 if hits else 0.5
                help_score = helpfulness(review.get("votes_up"), review.get("weighted_vote_score"), max_votes)
                candidates.append({
                    "aspect_id": aid,
                    "side": side,
                    "recommendationid": rid,
                    "excerpt": excerpt,
                    "votes_up": int(review.get("votes_up") or 0),
                    "weighted_vote_score": review.get("weighted_vote_score"),
                    "helpfulness": round(help_score, 4),
                    "relevance": round(relevance, 4),
                    "score": round(config.w_helpfulness * help_score + config.w_relevance * relevance, 6),
                    "review_text": review.get("review", ""),
                    "_grams": char_ngrams(excerpt),
                })

            if embed_fn is not None and candidates:
                vectors = embed_fn([c["excerpt"] for c in candidates])
                for c, v in zip(candidates, vectors):
                    norm = math.sqrt(sum(x * x for x in v)) or 1.0
                    c["_vec"] = [x / norm for x in v]

                def sim(a: Dict[str, Any], b: Dict[str, Any]) -> float:
                    return sum(x * y for x, y in zip(a["_vec"], b["_vec"]))
            else:
                def sim(a: Dict[str, Any], b: Dict[str, Any]) -> float:
                    return overlap(a["_grams"], b["_grams"])

            chosen = mmr_select(candidates, config.per_side, sim, config.mmr_lambda)
            for rank, c in enumerate(chosen, start=1):
                rows.append({k: c[k] for k in SELECTION_COLUMNS if k in c} | {"rank": rank})

    return pd.DataFrame(rows, columns=SELECTION_COLUMNS)
