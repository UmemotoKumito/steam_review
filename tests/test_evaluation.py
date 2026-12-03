"""core/evaluation.py のテスト（小さなダミーラベルで手計算と一致すること、scikit-learn と一致すること）."""

from __future__ import annotations

import math
from typing import List

import numpy as np
import pandas as pd
import pytest

from core.annotation import NONE_ASPECT
from core.evaluation import (
    aspect_metrics,
    cohen_kappa,
    compare_classifiers,
    error_examples,
    evaluate_classifier,
    inter_annotator_agreement,
    metrics_long_table,
    multilabel_confusion_matrix,
    polarity_metrics,
    precision_recall_f1,
    resolve_gold,
)
from core.keyword_classifier import predict_sentences

ASPECTS = ["a", "b", "c"]
F = frozenset

# ダミーデータ（正解 / 予測）
#   1: {a}   / {a}     a:TP
#   2: {a}   / {b}     a:FN, b:FP
#   3: {a,b} / {a}     a:TP, b:FN
#   4: {}    / {c}     c:FP（該当なしを見逃し）
#   5: {}    / {}      該当なし:TP
#   6: {b}   / {b,c}   b:TP, c:FP
#   7: {c}   / {}      c:FN（該当なしと誤判定）
GOLD = [F("a"), F("a"), F("ab"), F(), F(), F("b"), F("c")]
PRED = [F("a"), F("b"), F("a"), F("c"), F(), F("bc"), F()]


def _row(df: pd.DataFrame, key: str) -> pd.Series:
    return df.set_index("aspect_id").loc[key]


# ---------------------------------------------------------------------------
# 適合率・再現率・F1
# ---------------------------------------------------------------------------
def test_precision_recall_f1_basic() -> None:
    p, r, f = precision_recall_f1(tp=2, fp=0, fn=1)
    assert (p, r) == (1.0, pytest.approx(2 / 3))
    assert f == pytest.approx(0.8)


def test_precision_recall_f1_undefined() -> None:
    p, r, f = precision_recall_f1(0, 0, 0)
    assert math.isnan(p) and math.isnan(r) and math.isnan(f)
    p, r, f = precision_recall_f1(0, 0, 3)          # 予測なし・正解あり
    assert math.isnan(p) and r == 0.0 and f == 0.0
    p, r, f = precision_recall_f1(0, 2, 0)          # 正解なし・予測あり
    assert p == 0.0 and math.isnan(r) and f == 0.0


def test_aspect_metrics_hand_calculated() -> None:
    m = aspect_metrics(GOLD, PRED, ASPECTS)
    a, b, c = _row(m, "a"), _row(m, "b"), _row(m, "c")
    assert (a["tp"], a["fp"], a["fn"]) == (2, 0, 1)
    assert (a["precision"], a["recall"], a["f1"]) == (1.0, pytest.approx(2 / 3), pytest.approx(0.8))
    assert (b["tp"], b["fp"], b["fn"]) == (1, 1, 1)
    assert (b["precision"], b["recall"], b["f1"]) == (0.5, 0.5, 0.5)
    assert (c["tp"], c["fp"], c["fn"]) == (0, 2, 1)
    assert (c["precision"], c["recall"], c["f1"]) == (0.0, 0.0, 0.0)
    assert (a["support"], b["support"], c["support"]) == (3, 2, 1)


def test_macro_and_micro_average() -> None:
    m = aspect_metrics(GOLD, PRED, ASPECTS)
    macro, micro = _row(m, "macro"), _row(m, "micro")
    assert macro["precision"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert macro["recall"] == pytest.approx((2 / 3 + 0.5 + 0) / 3)
    assert macro["f1"] == pytest.approx((0.8 + 0.5 + 0) / 3)
    # マイクロ: TP=3, FP=3, FN=3
    assert (micro["tp"], micro["fp"], micro["fn"]) == (3, 3, 3)
    assert (micro["precision"], micro["recall"], micro["f1"]) == (0.5, 0.5, 0.5)


def test_none_row() -> None:
    none = _row(aspect_metrics(GOLD, PRED, ASPECTS), NONE_ASPECT)
    # TP: 5 / FP（該当なしと予測したが正解は項目あり）: 7 / FN（正解は該当なしだが予測は項目あり）: 4
    assert (none["tp"], none["fp"], none["fn"]) == (1, 1, 1)


def test_macro_ignores_undefined_aspects() -> None:
    # 項目c は正解にも予測にも出てこない → 指標が定義できないので平均から除く
    m = aspect_metrics([F("a"), F("b")], [F("a"), F("b")], ASPECTS)
    assert math.isnan(_row(m, "c")["f1"])
    assert _row(m, "macro")["f1"] == 1.0


# ---------------------------------------------------------------------------
# 混同行列
# ---------------------------------------------------------------------------
def test_multilabel_confusion_matrix() -> None:
    cm = multilabel_confusion_matrix(GOLD, PRED, ASPECTS)
    assert list(cm.index) == list(cm.columns) == ["a", "b", "c", NONE_ASPECT]
    expected = pd.DataFrame(0, index=cm.index, columns=cm.columns)
    expected.loc["a", "a"] = 2          # 1, 3
    expected.loc["a", "b"] = 1          # 2
    expected.loc["b", NONE_ASPECT] = 1  # 3（b を見逃し）
    expected.loc[NONE_ASPECT, "c"] = 2  # 4, 6（c を誤検出）
    expected.loc[NONE_ASPECT, NONE_ASPECT] = 1  # 5
    expected.loc["b", "b"] = 1          # 6
    expected.loc["c", NONE_ASPECT] = 1  # 7
    assert cm.values.tolist() == expected.values.tolist()


def test_confusion_equals_ordinary_matrix_for_single_label() -> None:
    gold = [F("a"), F("b"), F("b"), F()]
    pred = [F("a"), F("a"), F("b"), F("c")]
    cm = multilabel_confusion_matrix(gold, pred, ASPECTS)
    assert cm.loc["a", "a"] == 1 and cm.loc["b", "a"] == 1 and cm.loc["b", "b"] == 1
    assert cm.loc[NONE_ASPECT, "c"] == 1
    assert cm.values.sum() == 4


# ---------------------------------------------------------------------------
# 極性
# ---------------------------------------------------------------------------
def test_polarity_metrics() -> None:
    gold = ["positive", "negative", "neutral", "positive", None, "negative", "positive"]
    pred = ["positive", "negative", "positive", "negative", "positive", "negative", "positive"]
    r = polarity_metrics(gold, pred)
    assert r.n == 6                         # 正解なし（None）を除く
    assert r.accuracy == pytest.approx(4 / 6)
    assert r.n_non_neutral == 5
    assert r.accuracy_non_neutral == pytest.approx(4 / 5)
    assert r.confusion.loc["neutral", "positive"] == 1
    assert r.confusion.loc["positive", "negative"] == 1
    assert r.confusion.values.sum() == 6


def test_polarity_metrics_empty() -> None:
    r = polarity_metrics([], [])
    assert r.n == 0 and r.accuracy is None and r.accuracy_non_neutral is None


# ---------------------------------------------------------------------------
# Cohen の κ
# ---------------------------------------------------------------------------
def test_cohen_kappa_textbook_example() -> None:
    # 50件: 両者Yes 20 / A Yes・B No 5 / A No・B Yes 10 / 両者No 15
    #   p_o = 35/50 = 0.7, p_e = 0.5*0.6 + 0.5*0.4 = 0.5 → κ = 0.4
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_cohen_kappa_edge_cases() -> None:
    assert cohen_kappa(["x", "y", "x"], ["x", "y", "x"]) == pytest.approx(1.0)
    assert cohen_kappa([], []) is None
    # 2人とも全件同じラベル → 偶然一致率が1になり定義できない
    assert cohen_kappa(["x", "x"], ["x", "x"]) is None
    with pytest.raises(ValueError):
        cohen_kappa(["x"], ["x", "y"])


# ---------------------------------------------------------------------------
# scikit-learn との照合（開発用依存。入っていなければスキップ）
# ---------------------------------------------------------------------------
def _random_sets(rng: np.random.Generator, n: int, k: int) -> List[frozenset]:
    ids = [f"x{i}" for i in range(k)]
    return [frozenset(i for i in ids if rng.random() < 0.35) for _ in range(n)]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_sklearn_multilabel(seed: int) -> None:
    sk_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(seed)
    ids = [f"x{i}" for i in range(5)]
    gold, pred = _random_sets(rng, 80, 5), _random_sets(rng, 80, 5)
    y_true = np.array([[i in s for i in ids] for s in gold], dtype=int)
    y_pred = np.array([[i in s for i in ids] for s in pred], dtype=int)

    ours = aspect_metrics(gold, pred, ids).set_index("aspect_id")
    p, r, f, _ = sk_metrics.precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=np.nan
    )
    np.testing.assert_allclose(ours.loc[ids, "precision"], p)
    np.testing.assert_allclose(ours.loc[ids, "recall"], r)
    np.testing.assert_allclose(ours.loc[ids, "f1"], f)
    for avg in ("macro", "micro"):
        sp, sr, sf, _ = sk_metrics.precision_recall_fscore_support(
            y_true, y_pred, average=avg, zero_division=np.nan
        )
        assert ours.loc[avg, ["precision", "recall", "f1"]].tolist() == pytest.approx([sp, sr, sf])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_sklearn_kappa(seed: int) -> None:
    sk_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(seed)
    a = rng.choice(["positive", "negative", "neutral"], size=60).tolist()
    b = [x if rng.random() < 0.6 else rng.choice(["positive", "negative", "neutral"]) for x in a]
    assert cohen_kappa(a, b) == pytest.approx(sk_metrics.cohen_kappa_score(a, b))


# ---------------------------------------------------------------------------
# 正解の決定・評価者間一致
# ---------------------------------------------------------------------------
def _labels(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["sample_id", "annotator_id", "aspects", "polarity", "sentence", "review_voted_up"])


def test_resolve_gold_majority() -> None:
    labels = _labels([
        ("s1", "A", "a", "positive", "文1", True),
        ("s1", "B", "a|b", "positive", "文1", True),
        ("s1", "C", "b", "negative", "文1", True),
        ("s2", "A", "a", "positive", "文2", False),
        ("s2", "B", "b", "negative", "文2", False),
        ("s3", "A", "none", "neutral", "文3", True),
    ])
    gold = resolve_gold(labels).set_index("sample_id")
    assert gold.loc["s1", "gold_aspects"] == F("ab")         # a: 2/3, b: 2/3
    assert gold.loc["s1", "gold_polarity"] == "positive"
    assert gold.loc["s2", "gold_aspects"] == F()              # a: 1/2, b: 1/2 は過半数でない
    assert gold.loc["s2", "gold_polarity"] is None            # 同数で決まらない
    assert gold.loc["s3", "gold_aspects"] == F() and gold.loc["s3", "n_annotators"] == 1


def test_resolve_gold_single_annotator() -> None:
    labels = _labels([
        ("s1", "A", "a", "positive", "文1", True),
        ("s1", "B", "b", "negative", "文1", True),
    ])
    gold = resolve_gold(labels, annotator_id="B")
    assert gold["gold_aspects"].tolist() == [F("b")]
    assert gold["gold_polarity"].tolist() == ["negative"]


def test_inter_annotator_agreement() -> None:
    labels = _labels([
        ("s1", "A", "a", "positive", "", True), ("s1", "B", "a", "positive", "", True),
        ("s2", "A", "b", "negative", "", True), ("s2", "B", "b", "negative", "", True),
        ("s3", "A", "a", "negative", "", True), ("s3", "B", "b", "positive", "", True),
        ("s4", "A", "none", "neutral", "", True), ("s4", "B", "none", "neutral", "", True),
        ("s5", "A", "a", "positive", "", True),   # B は付けていない → 共通でない
        ("s1", "C", "c", "neutral", "", True),    # C は s1 だけ
    ])
    iaa = inter_annotator_agreement(labels, ASPECTS).set_index(["annotator_a", "annotator_b"])
    ab = iaa.loc[("A", "B")]
    assert ab["n_common"] == 4
    assert ab["polarity_agreement"] == 0.75
    assert ab["polarity_kappa"] == pytest.approx(cohen_kappa(
        ["positive", "negative", "negative", "neutral"], ["positive", "negative", "positive", "neutral"]
    ))
    assert ab["aspect_exact_agreement"] == 0.75
    assert ab["kappa_a"] == pytest.approx(cohen_kappa([True, False, True, False], [True, False, False, False]))
    assert ("A", "C") in iaa.index and iaa.loc[("A", "C"), "n_common"] == 1
    assert ("B", "C") in iaa.index


# ---------------------------------------------------------------------------
# 分類器の評価・比較・誤分類例
# ---------------------------------------------------------------------------
def _gold_for_keyword() -> pd.DataFrame:
    return pd.DataFrame({
        "sample_id": ["1-0", "1-1", "2-0", "3-0"],
        "sentence": ["fpsが低くてクラッシュする", "でも神ゲー", "ストーリーが最高", "友達と遊んだ"],
        "review_voted_up": [True, True, False, True],
        "gold_aspects": [F(["performance"]), F(["gameplay"]), F(["story"]), F()],
        "gold_polarity": ["negative", "positive", "positive", "neutral"],
        "n_annotators": [1, 1, 1, 1],
    })


def test_evaluate_keyword_classifier_end_to_end() -> None:
    ids = ["performance", "gameplay", "story"]
    result = evaluate_classifier("keyword-v0", _gold_for_keyword(), predict_sentences, ids)
    assert result.n_items == 4
    m = result.aspects.set_index("aspect_id")
    assert m.loc["performance", "tp"] == 1 and m.loc["story", "tp"] == 1
    # 「神ゲー」はキーワードにあるので gameplay も当たる
    assert m.loc["gameplay", "tp"] == 1
    # 極性は voted_up を引き継ぐ: 1-0 は好評レビュー内の不評文なので外れる
    assert result.polarity.n == 4
    assert result.polarity.accuracy == pytest.approx(1 / 4)  # 1-1 のみ正解（2-0 は不評レビュー、3-0 は中立）
    assert set(result.errors.columns) >= {"aspect_id", "error_type", "sentence"}


def test_error_examples() -> None:
    joined = pd.DataFrame({
        "sample_id": ["s2", "s4"], "sentence": ["文2", "文4"],
        "gold_aspects": [F("a"), F()], "pred_aspects": [F("b"), F("c")],
    })
    errors = error_examples(joined, ASPECTS)
    got = set(zip(errors["sample_id"], errors["aspect_id"], errors["error_type"]))
    assert got == {
        ("s2", "a", "見逃し(FN)"), ("s2", "b", "誤検出(FP)"),
        ("s4", "c", "誤検出(FP)"), ("s4", NONE_ASPECT, "見逃し(FN)"),
    }


def test_compare_classifiers_on_same_labels() -> None:
    ids = ["performance", "gameplay", "story"]
    gold = _gold_for_keyword()

    def perfect(items: pd.DataFrame) -> pd.DataFrame:
        g = gold.set_index("sample_id")
        return pd.DataFrame({
            "sample_id": items["sample_id"],
            "pred_aspects": [list(g.loc[s, "gold_aspects"]) for s in items["sample_id"]],
            "pred_polarity": [g.loc[s, "gold_polarity"] for s in items["sample_id"]],
        })

    results = [
        evaluate_classifier("keyword-v0", gold, predict_sentences, ids),
        evaluate_classifier("perfect", gold, perfect, ids),
    ]
    table = compare_classifiers(results).set_index("classifier")
    assert table.loc["perfect", "macro_f1"] == 1.0
    assert table.loc["perfect", "polarity_accuracy"] == 1.0
    assert table.loc["keyword-v0", "macro_f1"] <= 1.0
    long = metrics_long_table(results)
    assert set(long["classifier"]) == {"keyword-v0", "perfect"}
