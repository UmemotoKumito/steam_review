"""分類器の評価ページ.

人手の正解ラベル（ラベル付けページ、またはアップロードしたCSV）と分類器の予測を比べ、
項目別の適合率・再現率・F1、混同行列、極性の正解率、評価者間一致率（κ）、誤分類例を表示する。
"""

from __future__ import annotations

from typing import List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_common import (
    EVALUATION_CLASSIFIERS,
    LABELS_KEY,
    POLARITY_JA,
    aspect_name,
)
from core.annotation import NONE_ASPECT, empty_labels, merge_labels, read_labels_csv
from core.evaluation import (
    EvaluationResult,
    compare_classifiers,
    evaluate_classifier,
    inter_annotator_agreement,
    metrics_long_table,
    resolve_gold,
)
from core.export import to_csv_bytes
from core.keyword_classifier import ASPECT_IDS

st.set_page_config(page_title="分類器の評価 | Steamレビュー分析", page_icon="📏", layout="wide")


def _pct(value: Optional[float]) -> Optional[float]:
    """0〜1 の比率を % にする（表示用）。NaN / None はそのまま None."""
    if value is None or pd.isna(value):
        return None
    return round(float(value) * 100, 1)


# ---------------------------------------------------------------------------
# 表示用の表・グラフ
# ---------------------------------------------------------------------------
def aspect_table(result: EvaluationResult) -> pd.DataFrame:
    """項目別指標の表示用テーブル."""
    a = result.aspects
    return pd.DataFrame({
        "評価項目": a["aspect_id"].map(aspect_name),
        "正解の件数": a["support"],
        "予測の件数": a["predicted"],
        "TP": a["tp"], "FP": a["fp"], "FN": a["fn"],
        "適合率 (%)": a["precision"].map(_pct),
        "再現率 (%)": a["recall"].map(_pct),
        "F1 (%)": a["f1"].map(_pct),
    })


def build_confusion_heatmap(result: EvaluationResult) -> go.Figure:
    """混同行列のヒートマップ（行=正解、列=予測）."""
    cm = result.confusion
    names_x = [aspect_name(c) for c in cm.columns]
    names_y = [aspect_name(i) for i in cm.index]
    fig = go.Figure(
        go.Heatmap(
            z=cm.values,
            x=names_x,
            y=names_y,
            text=cm.values,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
            hovertemplate="正解: %{y}<br>予測: %{x}<br>件数: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"混同行列（{result.classifier}）",
        xaxis=dict(title="予測", side="bottom"),
        yaxis=dict(title="正解", autorange="reversed"),
        margin=dict(l=20, r=20, t=60, b=20),
        height=420,
    )
    return fig


def confusion_long_table(results: List[EvaluationResult]) -> pd.DataFrame:
    """CSV書き出し用に、全分類器の混同行列を縦長（classifier, gold, pred, count）にする."""
    frames = []
    for r in results:
        long = r.confusion.stack().rename("count").reset_index()
        frames.append(long.assign(classifier=r.classifier)[["classifier", "gold", "pred", "count"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# 各セクション
# ---------------------------------------------------------------------------
def load_labels() -> pd.DataFrame:
    """ラベル付けページのラベルと、アップロードされたCSVを統合して返す."""
    uploads = st.file_uploader(
        "ラベルCSVを読み込む（複数可。ラベル付けページで付けたラベルと統合して評価します）",
        type=["csv"], accept_multiple_files=True, key="evaluate_uploads",
    )
    frames = [st.session_state.get(LABELS_KEY, empty_labels())]
    for upload in uploads or []:
        try:
            frames.append(read_labels_csv(upload.getvalue()))
        except ValueError as exc:
            st.error(
                f"{upload.name} を読み込めませんでした: {exc}\n\n"
                "ラベル付けページ（annotate）の「ラベルCSVをダウンロード」で保存したCSVか確認してください。"
            )
    return merge_labels(frames)


def render_agreement(labels: pd.DataFrame) -> None:
    """評価者間一致率（Cohen の κ）."""
    st.subheader("👥 評価者間の一致率（Cohen の κ）")
    if labels["annotator_id"].nunique() < 2:
        st.caption("担当者が2人以上で、同じ文にラベルを付けると表示されます。")
        return
    iaa = inter_annotator_agreement(labels, ASPECT_IDS)
    if iaa.empty:
        st.caption("同じ文に2人以上がラベルを付けた例がまだありません。")
        return
    view = pd.DataFrame({
        "担当者A": iaa["annotator_a"],
        "担当者B": iaa["annotator_b"],
        "共通の文数": iaa["n_common"],
        "極性の一致率 (%)": iaa["polarity_agreement"].map(_pct),
        "極性の κ": iaa["polarity_kappa"].map(lambda v: None if v is None or pd.isna(v) else round(v, 3)),
        "項目の完全一致率 (%)": iaa["aspect_exact_agreement"].map(_pct),
        "項目の κ（平均）": iaa["aspect_kappa_mean"].map(lambda v: None if v is None or pd.isna(v) else round(v, 3)),
    })
    st.dataframe(view, width="stretch", hide_index=True)
    with st.expander("項目ごとの κ"):
        cols = [c for c in iaa.columns if c.startswith("kappa_")]
        per_aspect = iaa[["annotator_a", "annotator_b"] + cols].rename(
            columns={c: aspect_name(c.removeprefix("kappa_")) for c in cols}
        )
        st.dataframe(per_aspect.round(3), width="stretch", hide_index=True)
    st.download_button(
        "📥 一致率をCSVでダウンロード", data=to_csv_bytes(iaa), file_name="agreement.csv",
        mime="text/csv", on_click="ignore", key="evaluate_download_iaa",
    )


def choose_gold(labels: pd.DataFrame) -> pd.DataFrame:
    """正解の決め方を選び、文ごとの正解を返す."""
    annotators = sorted(labels["annotator_id"].unique())
    options = ["多数決（過半数の担当者が選んだ項目・最多の極性）"] + [f"担当者 {a} のラベル" for a in annotators]
    choice = st.radio(
        "正解の決め方", options, index=0, horizontal=True, key="evaluate_gold_choice",
        help="担当者が1人なら、どちらを選んでも同じです。",
    )
    annotator = None if choice == options[0] else annotators[options.index(choice) - 1]
    return resolve_gold(labels, annotator)


def render_result(result: EvaluationResult) -> None:
    """1つの分類器の詳細（項目別指標・極性・混同行列・誤分類例）."""
    col_table, col_heat = st.columns([1, 1])
    with col_table:
        st.markdown("**項目別の適合率・再現率・F1**")
        st.dataframe(aspect_table(result), width="stretch", hide_index=True)
        st.caption("「該当なし」の行は参考値で、マクロ・マイクロ平均には含めません。空欄は件数0で定義できない値です。")

        pol = result.polarity
        st.markdown("**極性**")
        p1, p2 = st.columns(2)
        p1.metric("正解率（中立を含む）", f"{_pct(pol.accuracy)}%" if pol.accuracy is not None else "-", help=f"{pol.n} 文")
        p2.metric(
            "正解率（中立を除く）",
            f"{_pct(pol.accuracy_non_neutral)}%" if pol.accuracy_non_neutral is not None else "-",
            help=f"{pol.n_non_neutral} 文。好評/不評の2値しか出さない分類器は、中立の文で必ず外れるため。",
        )
        conf = pol.confusion.rename(index=POLARITY_JA, columns=POLARITY_JA)
        conf.index.name, conf.columns.name = "正解", "予測"
        st.dataframe(conf, width="stretch")
    with col_heat:
        st.plotly_chart(build_confusion_heatmap(result), width="stretch")

    st.markdown("**誤分類の例（項目別）**")
    errors = result.errors
    if errors.empty:
        st.caption("誤分類はありません。")
        return
    targets = [a for a in ASPECT_IDS + [NONE_ASPECT] if a in set(errors["aspect_id"])]
    target = st.selectbox(
        "項目を選ぶ", targets, format_func=aspect_name, key=f"evaluate_error_aspect_{result.classifier}",
    )
    sub = errors[errors["aspect_id"] == target]
    st.dataframe(
        pd.DataFrame({
            "種類": sub["error_type"],
            "文": sub["sentence"],
            "正解": sub["gold_aspects"].map(lambda v: "、".join(aspect_name(a) for a in v.split("|"))),
            "予測": sub["pred_aspects"].map(lambda v: "、".join(aspect_name(a) for a in v.split("|"))),
            "文ID": sub["sample_id"],
        }),
        width="stretch", hide_index=True,
    )
    st.caption("見逃し(FN)は分類器が拾えなかった文、誤検出(FP)は誤って付けた文です。taxonomy の例文や閾値の見直しに使えます。")


def render_metric_guide() -> None:
    """評価指標の見方."""
    with st.expander("📖 評価指標の見方"):
        st.markdown(
            """
**適合率・再現率・F1**（項目ごと）
1文に複数の項目が付くことがあるため、項目ごとに「その項目が付いているか」の2値で数えます。
- 適合率 = TP ÷（TP + FP）… 分類器がその項目と判定した文のうち、正しかった割合
- 再現率 = TP ÷（TP + FN）… 正解がその項目の文のうち、分類器が拾えた割合
- F1 = 2 × 適合率 × 再現率 ÷（適合率 + 再現率）

**マクロ平均・マイクロ平均**
マクロ平均は6項目の値の単純平均（件数の少ない項目も同じ重み）。マイクロ平均は全項目のTP・FP・FNを合計してから計算します（件数の多い項目の影響が大きい）。

**混同行列**（行=正解、列=予測）
対角が正解です。1文に複数項目がある場合は、正解と予測の両方にある項目を対角に、
片方にしかない項目同士を組にして非対角に数えます。相手がない場合は「該当なし」の行・列に数えます。

**極性の正解率**
キーワード方式は文の極性を判定できないため、レビュー全体の「おすすめする/しない」を使っています（中立は出せません）。

**Cohen の κ**
2人の担当者の一致率から、偶然一致する分を差し引いた値です。目安（Landis & Koch）: 0.41〜0.60 中程度、0.61〜0.80 かなり一致、0.81以上 ほぼ一致。
κ が低い項目は、定義（taxonomy の説明）があいまいな可能性があります。

**注意: 層化抽出による偏り**
評価する文は、分類器が付けた項目ごとに同じ件数ずつ抽出しています。まれな項目も評価できる一方、
標本の項目の割合は実データと異なります。そのため、マイクロ平均や全体の正解率は実データ全体の推定値ではありません。
項目ごとの値で比べてください。
"""
        )


# ---------------------------------------------------------------------------
# ページ本体
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("📏 分類器の評価")
    st.caption("人手で付けた正解ラベルと分類器の予測を比べ、精度を測ります。ラベルは「annotate」ページで付けます。")

    labels = load_labels()
    if labels.empty:
        st.info("正解ラベルがありません。「annotate」ページでラベルを付けるか、ラベルCSVを読み込んでください。")
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("ラベル件数", f"{len(labels):,} 件")
    m2.metric("文の数", f"{labels['sample_id'].nunique():,} 文")
    m3.metric("担当者数", f"{labels['annotator_id'].nunique():,} 人")

    render_agreement(labels)

    st.subheader("🎯 分類器の精度")
    gold = choose_gold(labels)
    selected = st.multiselect(
        "評価する分類器", list(EVALUATION_CLASSIFIERS), default=list(EVALUATION_CLASSIFIERS),
        key="evaluate_classifiers",
    )
    st.caption("埋め込み方式（ロードマップ1）は、実装後にここへ追加され、同じラベルで比較できます。")
    if not selected:
        st.info("評価する分類器を1つ以上選んでください。")
        return

    results = [
        evaluate_classifier(name, gold, EVALUATION_CLASSIFIERS[name], ASPECT_IDS) for name in selected
    ]
    comparison = compare_classifiers(results)
    st.markdown("**分類器の比較**（同じ正解ラベルで評価）")
    st.dataframe(
        pd.DataFrame({
            "分類器": comparison["classifier"],
            "評価した文数": comparison["n_items"],
            "マクロ適合率 (%)": comparison["macro_precision"].map(_pct),
            "マクロ再現率 (%)": comparison["macro_recall"].map(_pct),
            "マクロF1 (%)": comparison["macro_f1"].map(_pct),
            "マイクロF1 (%)": comparison["micro_f1"].map(_pct),
            "極性正解率 (%)": comparison["polarity_accuracy"].map(_pct),
            "極性正解率・中立除く (%)": comparison["polarity_accuracy_non_neutral"].map(_pct),
        }),
        width="stretch", hide_index=True,
    )

    tabs = st.tabs([r.classifier for r in results])
    for tab, result in zip(tabs, results):
        with tab:
            render_result(result)

    st.markdown("**評価結果のダウンロード**")
    d1, d2, d3 = st.columns(3)
    errors_all = pd.concat([r.errors.assign(classifier=r.classifier) for r in results], ignore_index=True)
    d1.download_button(
        "📥 項目別指標（CSV）", data=to_csv_bytes(metrics_long_table(results)),
        file_name="evaluation_metrics.csv", mime="text/csv", on_click="ignore",
        width="stretch", key="evaluate_download_metrics",
    )
    d2.download_button(
        "📥 混同行列（CSV）", data=to_csv_bytes(confusion_long_table(results)),
        file_name="evaluation_confusion.csv", mime="text/csv", on_click="ignore",
        width="stretch", key="evaluate_download_confusion",
    )
    d3.download_button(
        "📥 誤分類の例（CSV）", data=to_csv_bytes(errors_all),
        file_name="evaluation_errors.csv", mime="text/csv", on_click="ignore",
        width="stretch", key="evaluate_download_errors",
    )

    render_metric_guide()


main()
