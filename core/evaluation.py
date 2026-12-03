"""分類器の精度評価（人手の正解ラベルとの比較）.

項目別の適合率・再現率・F1、マクロ／マイクロ平均、多ラベル混同行列、極性の正解率、
評価者間一致率（Cohen の κ）、誤分類例の抽出を行う。
scikit-learn には依存せず numpy / pandas だけで実装している（理由はREADME・報告を参照）。
テストでは scikit-learn（開発用依存）と結果が一致することを確認している。

入力の形式:
    正解（gold）: sample_id, gold_aspects（項目IDの frozenset。空=該当なし）, gold_polarity
    予測（pred）: sample_id, pred_aspects（項目IDのリスト/集合。空=該当なし）, pred_polarity
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from core.annotation import NONE_ASPECT, POLARITY_LABELS, decode_aspects

PredictFn = Callable[[pd.DataFrame], pd.DataFrame]


# ---------------------------------------------------------------------------
# 基本の指標
# ---------------------------------------------------------------------------
def precision_recall_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """適合率・再現率・F1 を返す.

    - 適合率 = TP / (TP + FP)。予測が0件なら定義できないので NaN
    - 再現率 = TP / (TP + FN)。正解が0件なら定義できないので NaN
    - F1 = 2PR / (P + R)。TP=0 で FP か FN があれば 0、TP・FP・FN すべて0なら NaN
    """
    precision = tp / (tp + fp) if tp + fp > 0 else float("nan")
    recall = tp / (tp + fn) if tp + fn > 0 else float("nan")
    if tp + fp + fn == 0:
        f1 = float("nan")
    elif tp == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> Optional[float]:
    """2人の評価者のラベル列から Cohen の κ を計算する.

        κ = (p_o − p_e) / (1 − p_e)
        p_o: 一致率、p_e: 各評価者のラベル分布から計算した偶然一致の確率

    Returns:
        κ。件数0、または2人とも全件同じ1種類のラベル（p_e = 1）で定義できない場合は None。
    """
    if len(a) != len(b):
        raise ValueError("2人のラベル数が一致しません")
    n = len(a)
    if n == 0:
        return None
    a_arr = np.asarray(list(a), dtype=object)
    b_arr = np.asarray(list(b), dtype=object)
    categories = sorted(set(a_arr) | set(b_arr), key=str)
    p_o = float(np.mean(a_arr == b_arr))
    p_e = sum(float(np.mean(a_arr == c)) * float(np.mean(b_arr == c)) for c in categories)
    if np.isclose(p_e, 1.0):
        return None
    return (p_o - p_e) / (1 - p_e)


# ---------------------------------------------------------------------------
# 正解の決定（複数人がラベルを付けた場合）
# ---------------------------------------------------------------------------
def resolve_gold(labels: pd.DataFrame, annotator_id: Optional[str] = None) -> pd.DataFrame:
    """ラベル表から、文ごとの正解を1つに決める.

    - annotator_id を指定した場合: その担当者のラベルだけを正解にする
    - 指定しない場合（多数決）:
        項目 … 過半数（半数より多く）の担当者が選んだ項目を正解にする
        極性 … 最多の極性。同数で決まらない文は極性の評価から除く（gold_polarity=None）

    Returns:
        sample_id, sentence, review_voted_up, gold_aspects, gold_polarity, n_annotators 列のDataFrame。
    """
    df = labels if annotator_id is None else labels[labels["annotator_id"] == annotator_id]
    rows: List[Dict[str, Any]] = []
    for sample_id, group in df.groupby("sample_id", sort=True):
        n = len(group)
        aspect_sets = [decode_aspects(v) for v in group["aspects"]]
        counts: Dict[str, int] = {}
        for s in aspect_sets:
            for aid in s:
                counts[aid] = counts.get(aid, 0) + 1
        gold_aspects = frozenset(aid for aid, c in counts.items() if c * 2 > n)

        pol_counts = group["polarity"].value_counts()
        top = pol_counts[pol_counts == pol_counts.max()]
        gold_polarity = top.index[0] if len(top) == 1 else None

        first = group.iloc[0]
        rows.append({
            "sample_id": str(sample_id),
            "sentence": first["sentence"],
            "review_voted_up": bool(first["review_voted_up"]),
            "gold_aspects": gold_aspects,
            "gold_polarity": gold_polarity,
            "n_annotators": n,
        })
    return pd.DataFrame(rows, columns=[
        "sample_id", "sentence", "review_voted_up", "gold_aspects", "gold_polarity", "n_annotators",
    ])


# ---------------------------------------------------------------------------
# 項目の評価
# ---------------------------------------------------------------------------
def _as_sets(values: Iterable[Any]) -> List[frozenset]:
    return [frozenset(v) if not isinstance(v, str) else decode_aspects(v) for v in values]


def aspect_metrics(
    gold_sets: Sequence[frozenset],
    pred_sets: Sequence[frozenset],
    aspect_ids: Sequence[str],
) -> pd.DataFrame:
    """項目ごとの TP/FP/FN・適合率・再現率・F1 と、マクロ平均・マイクロ平均を計算する.

    多ラベル（1文に複数項目）なので、項目ごとに「その項目が付いているか」の2値分類として数える。
    「該当なし（none）」も、正解・予測がともに空集合かどうかの2値分類として1行加える
    （マクロ／マイクロ平均には含めない）。

    Returns:
        aspect_id, support（正解の件数）, predicted（予測の件数）, tp, fp, fn,
        precision, recall, f1 列のDataFrame。末尾に "macro"・"micro" の行。
        マクロ平均は、定義できる（NaNでない）項目の値の単純平均。
    """
    gold_sets, pred_sets = _as_sets(gold_sets), _as_sets(pred_sets)
    rows: List[Dict[str, Any]] = []
    for aid in aspect_ids:
        tp = sum(1 for g, p in zip(gold_sets, pred_sets) if aid in g and aid in p)
        fp = sum(1 for g, p in zip(gold_sets, pred_sets) if aid not in g and aid in p)
        fn = sum(1 for g, p in zip(gold_sets, pred_sets) if aid in g and aid not in p)
        precision, recall, f1 = precision_recall_f1(tp, fp, fn)
        rows.append({"aspect_id": aid, "support": tp + fn, "predicted": tp + fp,
                     "tp": tp, "fp": fp, "fn": fn,
                     "precision": precision, "recall": recall, "f1": f1})

    per_aspect = pd.DataFrame(rows)
    macro = {
        "aspect_id": "macro",
        "support": int(per_aspect["support"].sum()),
        "predicted": int(per_aspect["predicted"].sum()),
        "tp": int(per_aspect["tp"].sum()), "fp": int(per_aspect["fp"].sum()), "fn": int(per_aspect["fn"].sum()),
        "precision": float(np.nanmean(per_aspect["precision"])) if per_aspect["precision"].notna().any() else float("nan"),
        "recall": float(np.nanmean(per_aspect["recall"])) if per_aspect["recall"].notna().any() else float("nan"),
        "f1": float(np.nanmean(per_aspect["f1"])) if per_aspect["f1"].notna().any() else float("nan"),
    }
    micro_p, micro_r, micro_f1 = precision_recall_f1(macro["tp"], macro["fp"], macro["fn"])
    micro = dict(macro, aspect_id="micro", precision=micro_p, recall=micro_r, f1=micro_f1)

    # 「該当なし」の行（参考。平均には含めない）
    tp_n = sum(1 for g, p in zip(gold_sets, pred_sets) if not g and not p)
    fp_n = sum(1 for g, p in zip(gold_sets, pred_sets) if g and not p)
    fn_n = sum(1 for g, p in zip(gold_sets, pred_sets) if not g and p)
    p_n, r_n, f_n = precision_recall_f1(tp_n, fp_n, fn_n)
    none_row = {"aspect_id": NONE_ASPECT, "support": tp_n + fn_n, "predicted": tp_n + fp_n,
                "tp": tp_n, "fp": fp_n, "fn": fn_n, "precision": p_n, "recall": r_n, "f1": f_n}

    return pd.concat(
        [per_aspect, pd.DataFrame([none_row, macro, micro])], ignore_index=True
    )


def multilabel_confusion_matrix(
    gold_sets: Sequence[frozenset],
    pred_sets: Sequence[frozenset],
    aspect_ids: Sequence[str],
) -> pd.DataFrame:
    """多ラベル用の混同行列（行=正解、列=予測、"none"=該当なし）を作る.

    1文ごとに次のように数える:
        - 正解と予測の両方にある項目 → 対角 [x, x] に +1
        - 正解だけにある項目 t と予測だけにある項目 p → すべての組 [t, p] に +1
        - 正解だけに余りがあり予測側に余りがない → [t, none] に +1（見逃し）
        - 予測だけに余りがあり正解側に余りがない → [none, p] に +1（誤検出）
        - 正解・予測ともに空 → [none, none] に +1
    1文1項目の場合は通常の混同行列と同じになる。
    """
    gold_sets, pred_sets = _as_sets(gold_sets), _as_sets(pred_sets)
    labels = list(aspect_ids) + [NONE_ASPECT]
    matrix = pd.DataFrame(0, index=labels, columns=labels, dtype=int)
    for g, p in zip(gold_sets, pred_sets):
        if not g and not p:
            matrix.loc[NONE_ASPECT, NONE_ASPECT] += 1
            continue
        for x in g & p:
            matrix.loc[x, x] += 1
        only_g, only_p = g - p, p - g
        if only_g and only_p:
            for t in only_g:
                for q in only_p:
                    matrix.loc[t, q] += 1
        elif only_g:
            for t in only_g:
                matrix.loc[t, NONE_ASPECT] += 1
        elif only_p:
            for q in only_p:
                matrix.loc[NONE_ASPECT, q] += 1
    matrix.index.name = "gold"
    matrix.columns.name = "pred"
    return matrix


# ---------------------------------------------------------------------------
# 極性の評価
# ---------------------------------------------------------------------------
@dataclass
class PolarityResult:
    """極性の評価結果."""

    n: int
    accuracy: Optional[float]
    n_non_neutral: int
    accuracy_non_neutral: Optional[float]
    confusion: pd.DataFrame


def polarity_metrics(gold: Sequence[Optional[str]], pred: Sequence[str]) -> PolarityResult:
    """極性の正解率と混同行列を計算する.

    正解が決まらない文（多数決で同数など、gold=None）は除く。
    「中立」は2値（好評/不評）しか出さない分類器では必ず不正解になるため、
    中立を除いた正解率も併せて返す。
    """
    pairs = [(g, p) for g, p in zip(gold, pred) if g is not None]
    labels = list(POLARITY_LABELS)
    confusion = pd.DataFrame(0, index=labels, columns=labels, dtype=int)
    for g, p in pairs:
        if g in labels and p in labels:
            confusion.loc[g, p] += 1
    confusion.index.name = "gold"
    confusion.columns.name = "pred"

    n = len(pairs)
    correct = sum(1 for g, p in pairs if g == p)
    non_neutral = [(g, p) for g, p in pairs if g != "neutral"]
    correct_nn = sum(1 for g, p in non_neutral if g == p)
    return PolarityResult(
        n=n,
        accuracy=correct / n if n else None,
        n_non_neutral=len(non_neutral),
        accuracy_non_neutral=correct_nn / len(non_neutral) if non_neutral else None,
        confusion=confusion,
    )


# ---------------------------------------------------------------------------
# 評価者間一致率
# ---------------------------------------------------------------------------
def inter_annotator_agreement(
    labels: pd.DataFrame, aspect_ids: Sequence[str],
) -> pd.DataFrame:
    """担当者のペアごとに、共通してラベルを付けた文での一致率と Cohen の κ を計算する.

    - 極性: 3値（好評/不評/中立）の κ
    - 項目: 項目ごとに「付けたか」の2値 κ を計算し、その平均（定義できる項目のみ）
    - 項目の完全一致率: 選んだ項目の集合が完全に同じだった文の割合

    Returns:
        annotator_a, annotator_b, n_common, polarity_agreement, polarity_kappa,
        aspect_exact_agreement, aspect_kappa_mean, kappa_<項目ID>... 列のDataFrame。
        共通する文がないペアは含めない。
    """
    rows: List[Dict[str, Any]] = []
    annotators = sorted(labels["annotator_id"].unique())
    for a, b in combinations(annotators, 2):
        la = labels[labels["annotator_id"] == a].set_index("sample_id")
        lb = labels[labels["annotator_id"] == b].set_index("sample_id")
        common = sorted(set(la.index) & set(lb.index))
        if not common:
            continue
        pa, pb = la.loc[common, "polarity"].tolist(), lb.loc[common, "polarity"].tolist()
        sa = [decode_aspects(v) for v in la.loc[common, "aspects"]]
        sb = [decode_aspects(v) for v in lb.loc[common, "aspects"]]

        row: Dict[str, Any] = {
            "annotator_a": a, "annotator_b": b, "n_common": len(common),
            "polarity_agreement": float(np.mean([x == y for x, y in zip(pa, pb)])),
            "polarity_kappa": cohen_kappa(pa, pb),
            "aspect_exact_agreement": float(np.mean([x == y for x, y in zip(sa, sb)])),
        }
        kappas = []
        for aid in list(aspect_ids) + [NONE_ASPECT]:
            if aid == NONE_ASPECT:
                xa, xb = [not s for s in sa], [not s for s in sb]
            else:
                xa, xb = [aid in s for s in sa], [aid in s for s in sb]
            k = cohen_kappa(xa, xb)
            row[f"kappa_{aid}"] = k
            if k is not None and aid != NONE_ASPECT:
                kappas.append(k)
        row["aspect_kappa_mean"] = float(np.mean(kappas)) if kappas else None
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 分類器の評価・比較
# ---------------------------------------------------------------------------
@dataclass
class EvaluationResult:
    """1つの分類器の評価結果."""

    classifier: str
    n_items: int
    aspects: pd.DataFrame
    confusion: pd.DataFrame
    polarity: PolarityResult
    errors: pd.DataFrame
    predictions: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)


def error_examples(
    joined: pd.DataFrame, aspect_ids: Sequence[str],
) -> pd.DataFrame:
    """項目ごとの誤分類例（見逃し・誤検出）を一覧にする.

    Args:
        joined: sample_id, sentence, gold_aspects, pred_aspects 列を持つDataFrame。

    Returns:
        aspect_id, error_type（"見逃し(FN)" / "誤検出(FP)"）, sample_id, sentence,
        gold_aspects, pred_aspects 列のDataFrame。gold/pred は "|" 区切りの文字列（該当なしは none）。
    """
    rows: List[Dict[str, Any]] = []
    for _, r in joined.iterrows():
        g, p = frozenset(r["gold_aspects"]), frozenset(r["pred_aspects"])
        targets = [(aid, aid in g, aid in p) for aid in aspect_ids]
        targets.append((NONE_ASPECT, not g, not p))
        for aid, in_gold, in_pred in targets:
            if in_gold == in_pred:
                continue
            rows.append({
                "aspect_id": aid,
                "error_type": "見逃し(FN)" if in_gold else "誤検出(FP)",
                "sample_id": r["sample_id"],
                "sentence": r["sentence"],
                "gold_aspects": "|".join(sorted(g)) or NONE_ASPECT,
                "pred_aspects": "|".join(sorted(p)) or NONE_ASPECT,
            })
    return pd.DataFrame(rows, columns=[
        "aspect_id", "error_type", "sample_id", "sentence", "gold_aspects", "pred_aspects",
    ])


def evaluate_classifier(
    name: str,
    gold: pd.DataFrame,
    predict: PredictFn,
    aspect_ids: Sequence[str],
) -> EvaluationResult:
    """正解ラベル（resolve_gold() の結果）に対して1つの分類器を評価する.

    Args:
        name: 分類器の名前（表示・CSV用）。
        gold: resolve_gold() の結果。
        predict: sample_id, sentence, review_voted_up 列のDataFrameを受け取り、
            sample_id, pred_aspects, pred_polarity 列のDataFrameを返す関数。
        aspect_ids: 評価する項目ID。

    Returns:
        EvaluationResult。
    """
    preds = predict(gold[["sample_id", "sentence", "review_voted_up"]].copy())
    preds = preds.assign(sample_id=preds["sample_id"].astype(str))
    joined = gold.merge(preds, on="sample_id", how="left", validate="one_to_one")
    joined["pred_aspects"] = joined["pred_aspects"].map(
        lambda v: frozenset(v) if isinstance(v, (list, set, frozenset, tuple)) else frozenset()
    )

    return EvaluationResult(
        classifier=name,
        n_items=len(joined),
        aspects=aspect_metrics(joined["gold_aspects"], joined["pred_aspects"], aspect_ids),
        confusion=multilabel_confusion_matrix(joined["gold_aspects"], joined["pred_aspects"], aspect_ids),
        polarity=polarity_metrics(joined["gold_polarity"].tolist(), joined["pred_polarity"].tolist()),
        errors=error_examples(joined, aspect_ids),
        predictions=joined,
    )


def compare_classifiers(results: Sequence[EvaluationResult]) -> pd.DataFrame:
    """複数の分類器の主要指標を1つの表に並べる（同じ正解ラベルで評価したもの）."""
    rows = []
    for r in results:
        a = r.aspects.set_index("aspect_id")
        rows.append({
            "classifier": r.classifier,
            "n_items": r.n_items,
            "macro_precision": a.loc["macro", "precision"],
            "macro_recall": a.loc["macro", "recall"],
            "macro_f1": a.loc["macro", "f1"],
            "micro_f1": a.loc["micro", "f1"],
            "polarity_accuracy": r.polarity.accuracy,
            "polarity_accuracy_non_neutral": r.polarity.accuracy_non_neutral,
        })
    return pd.DataFrame(rows)


def metrics_long_table(results: Sequence[EvaluationResult]) -> pd.DataFrame:
    """CSV書き出し用に、全分類器の項目別指標を縦に並べる."""
    frames = [r.aspects.assign(classifier=r.classifier) for r in results]
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out[["classifier"] + [c for c in out.columns if c != "classifier"]]
