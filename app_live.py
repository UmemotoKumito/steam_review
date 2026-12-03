"""Steamレビュー分析アプリ ライブデモ版 (Streamlit).

ストアページのURLを貼り付けるだけで、ゲーム情報の取得・最新レビューの収集・
アスペクト別の暫定キーワード集計およびグラフ表示までを完結させる。
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app_common import (
    JST,
    LANGUAGE_OPTIONS,
    PURCHASE_TYPE,
    REVIEW_FILTER,
    REVIEW_TYPE,
    analyze_reviews_keyword_mode,
    cached_fetch_app_details,
    cached_fetch_reviews,
    cached_search_store,
    clear_all_caches,
    get_gemini_api_key,
    is_reviews_cached,
    remember_last_analysis,
)
from core.representatives import select_representatives
from core.summarizer import (
    PROMPT_VERSION,
    SummaryError,
    SummaryPoint,
    SummaryResult,
    build_request,
    estimate_tokens,
    make_gemini_generate_fn,
    resolve_model,
    summarize,
)
from core.aggregator import (
    FREQ_LABELS,
    MIN_RELIABLE_MENTIONS,
    OVERALL_ROW_ID,
    AggregationResult,
    TimeSeriesResult,
    aggregate,
    aggregate_timeseries,
    compare_before_after,
    rank_by_negative_mentions,
    to_jst_dates,
)
from core.segments import (
    DEFAULT_PLAYTIME_BINS,
    PLAYTIME_SOURCE_FOREVER,
    PURCHASE_CATEGORIES,
    ReviewFilter,
    SegmentResult,
    apply_filter,
    available_segments,
    parse_playtime_bins,
    playtime_hours,
    playtime_labels,
    segment_comparison,
)
from core.dataset import build_dataset_metadata
from core.export import (
    ExportFiles,
    build_export_files,
    build_review_table,
    make_export_basename,
)
from core.keyword_classifier import ASPECT_DEFINITIONS, CLASSIFIER_NAME, matches_aspect
from core.steam_client import SteamAPIError, extract_app_id

# ---------------------------------------------------------------------------
# ページ基本設定
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Steamレビュー分析アプリ (Live Demo)",
    page_icon="🎮",
    layout="wide",
)

# 円グラフで項目ごとの色を固定するためのカテゴリ色（好評=青 / 不評=赤 とは別系統）
_ASPECT_PALETTE: List[str] = [
    "#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854", "#FFD92F",
]
ASPECT_COLOR_MAP: Dict[str, str] = {
    aspect["id"]: _ASPECT_PALETTE[idx % len(_ASPECT_PALETTE)]
    for idx, aspect in enumerate(ASPECT_DEFINITIONS)
}

SCORE_DESC_JA_MAP: Dict[str, str] = {
    "Overwhelmingly Positive": "圧倒的に好評",
    "Very Positive": "非常に好評",
    "Positive": "好評",
    "Mostly Positive": "やや好評",
    "Mixed": "賛否両論",
    "Mostly Negative": "やや不評",
    "Negative": "不評",
    "Very Negative": "非常に不評",
    "Overwhelmingly Negative": "圧倒的に不評",
}


# ---------------------------------------------------------------------------
# キャッシュ層（取得のキャッシュは複数ページで共有するため app_common.py にある）
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def cached_export_files(
    app_id: str,
    language: str,
    max_reviews: int,
    fetch_finished_at_iso: str,
    filter_key: str,
    _reviews: List[Dict[str, Any]],
    _all_reviews: List[Dict[str, Any]],
    _filters: Dict[str, Any],
    _summary: Dict[str, Any],
    _app_name: str,
    _fetch_started_at: datetime,
    _fetch_finished_at: datetime,
) -> ExportFiles:
    """ダウンロード用ファイル一式（CSV / Parquet / 集計CSV / ZIP）を生成してキャッシュする.

    st.download_button を押すと再実行が走るため、バイト列の生成を毎回やり直さないようにする。
    キャッシュキーは (app_id, language, max_reviews, 取得終了時刻, 絞り込み条件)。
    "_" で始まる引数はハッシュ対象外（大きなリストのハッシュ計算を避ける）で、
    取得終了時刻と絞り込み条件がキーに入っているので、同じキーなら中身も同じになる。

    Args:
        app_id: SteamのAppID。
        language: 取得言語。
        max_reviews: 取得上限件数。
        fetch_finished_at_iso: 取得終了時刻（キャッシュキー用）。
        filter_key: 絞り込み条件（キャッシュキー用。ReviewFilter.cache_key()）。
        _reviews: 絞り込み後のレビュー（書き出す対象）。
        _all_reviews: 取得した全レビュー（メタデータの取得件数・対象期間に使う）。
        _filters: 絞り込み条件（ReviewFilter.to_dict()。メタデータに記録する）。
        _summary: 取得時の query_summary。
        _app_name: ゲーム名。
        _fetch_started_at: 取得開始時刻。
        _fetch_finished_at: 取得終了時刻。

    Returns:
        ExportFiles。
    """
    del fetch_finished_at_iso, filter_key  # キャッシュキーとしてのみ使う
    aggregation, matched_by_aspect, _ = analyze_reviews_keyword_mode(_reviews)
    summary_df = aggregation.summary
    # 項目ID → その項目に分類された recommendationid の集合（ASPECT_DEFINITIONS の順）
    aspect_matches = {}
    for aspect in ASPECT_DEFINITIONS:
        subset = matched_by_aspect.get(aspect["id"])
        aspect_matches[aspect["id"]] = (
            set(subset["recommendationid"].astype(str)) if subset is not None else set()
        )
    reviews_df = build_review_table(_reviews, aspect_matches)

    total_on_steam = _summary.get("total_reviews")
    metadata = build_dataset_metadata(
        app_id=app_id,
        app_name=_app_name,
        language=language,
        max_reviews=max_reviews,
        reviews=_all_reviews,
        total_reviews_on_steam=int(total_on_steam) if total_on_steam is not None else None,
        fetch_started_at=_fetch_started_at,
        fetch_finished_at=_fetch_finished_at,
        review_filter=REVIEW_FILTER,
        review_type=REVIEW_TYPE,
        purchase_type=PURCHASE_TYPE,
        classifier=CLASSIFIER_NAME,
        aspect_definitions=ASPECT_DEFINITIONS,
        analyzed_count=len(_reviews),
        filters=_filters,
    )
    basename = make_export_basename(app_id, language, _fetch_finished_at)
    return build_export_files(reviews_df, summary_df, metadata, basename)



# ---------------------------------------------------------------------------
# グラフ描画関数
# ---------------------------------------------------------------------------
def build_bar_chart(summary_df: pd.DataFrame) -> go.Figure:
    """項目別の好評・不評レビュー件数（積み上げ棒グラフ）を生成する."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="好評 (おすすめ)",
            x=summary_df["name"],
            y=summary_df["positive"],
            marker_color="#2E86C1",
            text=summary_df["positive"],
            textposition="inside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="不評 (おすすめしない)",
            x=summary_df["name"],
            y=summary_df["negative"],
            marker_color="#E74C3C",
            text=summary_df["negative"],
            textposition="inside",
        )
    )
    fig.update_layout(
        barmode="stack",
        title="項目別の言及件数（好評 / 不評）",
        xaxis_title="評価項目",
        yaxis_title="言及レビュー数",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=60, b=20),
        height=400,
    )
    return fig


def build_share_pie_chart(summary_df: pd.DataFrame) -> go.Figure:
    """好評・不評それぞれの項目別内訳（ドーナツ型円グラフ2つ）を生成する.

    好評（または不評）の言及件数の合計を100%として、各評価項目が占める割合を表示する。
    1件のレビューが複数項目に言及し得るため、分母はレビュー数ではなく言及件数の合計となる。
    言及0件の項目は円グラフから除外し、合計0件の側は空の円グラフに「該当なし」を表示する。

    Args:
        summary_df: analyze_reviews_keyword_mode() が返す項目別集計。
            "id", "name", "positive", "negative" 列を持ち、ASPECT_DEFINITIONS の順に並ぶ。

    Returns:
        左に「好評の内訳」、右に「不評の内訳」を並べた Plotly の Figure。
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "domain"}, {"type": "domain"}]],
        subplot_titles=("好評の内訳", "不評の内訳"),
    )

    panels = [
        ("positive", "好評", 1),
        ("negative", "不評", 2),
    ]
    for column, label, col_idx in panels:
        # 言及0件の項目は除外（0%ラベルの重なり防止）。並び順は summary_df の順を維持
        subset = summary_df[summary_df[column] > 0] if not summary_df.empty else summary_df
        total = int(subset[column].sum()) if not subset.empty else 0

        fig.add_trace(
            go.Pie(
                labels=subset["name"].tolist() if not subset.empty else [],
                values=subset[column].tolist() if not subset.empty else [],
                marker=dict(
                    colors=[ASPECT_COLOR_MAP.get(i, "#BBBBBB") for i in subset["id"]]
                    if not subset.empty
                    else [],
                ),
                hole=0.4,
                sort=False,
                direction="clockwise",
                textinfo="percent",
                hovertemplate="%{label}: %{value:,}件 (%{percent})<extra></extra>",
                name=label,
                # 円グラフの凡例はラベル単位で自動的に1つへ統合されるため両方Trueにする
                # （片方だけTrueだと、その側で0件の項目が凡例から消えてしまう）
                showlegend=True,
            ),
            row=1,
            col=col_idx,
        )

        # 中央テキスト（合計件数 または 該当なし）をドーナツの中心に配置
        domain_x = fig.data[-1].domain.x
        center_text = f"{label}<br>{total:,}件" if total > 0 else f"{label}<br>該当なし"
        fig.add_annotation(
            text=center_text,
            x=(domain_x[0] + domain_x[1]) / 2,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=14),
        )

    fig.update_layout(
        title="好評・不評の項目別内訳 (%)",
        legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=60, b=20),
        height=400,
    )
    return fig


# ---------------------------------------------------------------------------
# 項目別指標（信頼区間・不評要因・カバレッジ）
# ---------------------------------------------------------------------------
_RATE_COLOR = "#2E86C1"
_RATE_COLOR_REFERENCE = "rgba(46, 134, 193, 0.3)"  # 参考値の項目は薄い色
_REFERENCE_MARK = "※"


def _label_with_reference(name: str, is_reference: bool) -> str:
    """参考値の項目名に印を付ける."""
    return f"{name}{_REFERENCE_MARK}" if is_reference else name


def build_positive_rate_ci_chart(
    summary_df: pd.DataFrame, overall_rate: float | None,
) -> go.Figure:
    """項目別好評率（95%信頼区間のエラーバー付き）と全体好評率の横線を描く.

    言及0件の項目は好評率が定義できないため描かない。参考値の項目は薄い色で描く。

    Args:
        summary_df: core.aggregator.aggregate() の summary。
        overall_rate: 全体好評率（%）。None なら横線を描かない。

    Returns:
        Plotly の Figure。
    """
    df = summary_df[summary_df["total"] > 0].copy()
    labels = [_label_with_reference(n, r) for n, r in zip(df["name"], df["is_reference"])]
    colors = [_RATE_COLOR_REFERENCE if r else _RATE_COLOR for r in df["is_reference"]]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=df["positive_rate"],
            marker_color=colors,
            error_y=dict(
                type="data",
                symmetric=False,
                array=(df["ci_upper"] - df["positive_rate"]).tolist(),
                arrayminus=(df["positive_rate"] - df["ci_lower"]).tolist(),
                color="#555555",
                thickness=1.5,
                width=6,
            ),
            text=[f"{v:.1f}%" for v in df["positive_rate"]],
            textposition="inside",
            customdata=df[["ci_lower", "ci_upper", "total", "diff_from_overall"]].to_numpy(),
            hovertemplate=(
                "%{x}<br>好評率: %{y:.1f}%"
                "<br>95%信頼区間: %{customdata[0]:.1f}〜%{customdata[1]:.1f}%"
                "<br>言及数: %{customdata[2]:,}件"
                "<br>全体との差: %{customdata[3]:+.1f}pt<extra></extra>"
            ),
        )
    )
    if overall_rate is not None:
        fig.add_hline(
            y=overall_rate,
            line_dash="dash",
            line_color="#E74C3C",
            annotation_text=f"全体好評率 {overall_rate:.1f}%",
            annotation_position="top right",
        )
    fig.update_layout(
        title="項目別好評率（95%信頼区間）",
        xaxis_title="評価項目",
        yaxis=dict(title="好評率 (%)", range=[0, 105], ticksuffix="%"),
        showlegend=False,
        margin=dict(l=20, r=20, t=60, b=20),
        height=400,
    )
    return fig


def build_negative_driver_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    """「不評レビューで多く語られている項目」順の表示用テーブルを作る."""
    ranked = rank_by_negative_mentions(summary_df)
    return pd.DataFrame({
        "評価項目": [_label_with_reference(n, r) for n, r in zip(ranked["name"], ranked["is_reference"])],
        "不評レビュー中の言及率": ranked["neg_review_mention_rate"],
        "好評レビュー中の言及率": ranked["pos_review_mention_rate"],
        "比（不評÷好評）": ranked["neg_pos_mention_ratio"],
        "言及数": ranked["total"],
        "_is_reference": ranked["is_reference"].astype(bool),
    })


def render_aggregation_section(aggregation: AggregationResult) -> None:
    """全体好評率・カバレッジの指標カード、信頼区間グラフ、不評要因の表、指標の見方を表示する.

    Args:
        aggregation: core.aggregator.aggregate() の結果。
    """
    summary_df = aggregation.summary
    coverage = aggregation.coverage

    st.markdown("##### 🔎 全体好評率との比較と、不評の原因になっている項目")

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "全体好評率（比較の基準）",
        f"{aggregation.overall_positive_rate:.1f}%" if aggregation.overall_positive_rate is not None else "-",
        help="分析対象レビュー全体の好評率。各項目の好評率はこの値と比べて読みます。",
    )
    m2.metric(
        "どの項目にも分類されなかったレビュー",
        f"{coverage.unclassified_reviews:,} 件",
        f"{coverage.unclassified_review_rate:.1f}%" if coverage.unclassified_review_rate is not None else None,
        delta_color="off",
        help="6項目のどれにも当てはまらなかったレビューの件数と、全レビューに対する割合。",
    )
    if coverage.unclassified_sentence_rate is not None:
        m3.metric(
            "どの項目にも分類されなかった文",
            f"{coverage.unclassified_sentences:,} 件",
            f"{coverage.unclassified_sentence_rate:.1f}%",
            delta_color="off",
            help="文単位分類で、どの項目にも当てはまらなかった文の件数と割合。",
        )
    else:
        m3.metric(
            "どの項目にも分類されなかった文",
            "-",
            help="キーワード方式はレビュー単位で分類するため、文単位の値はありません。",
        )

    col_ci, col_neg = st.columns(2)
    with col_ci:
        st.plotly_chart(
            build_positive_rate_ci_chart(summary_df, aggregation.overall_positive_rate),
            width="stretch",
        )
    with col_neg:
        st.markdown("**不評レビューで多く語られている項目**")
        table = build_negative_driver_table(summary_df)
        is_reference = table.pop("_is_reference")
        styled = table.style.apply(
            lambda row: ["color: #A0A0A0" if is_reference[row.name] else "" for _ in row],
            axis=1,
        )
        st.dataframe(
            styled,
            width="stretch",
            hide_index=True,
            column_config={
                "不評レビュー中の言及率": st.column_config.ProgressColumn(
                    format="%.1f%%", min_value=0, max_value=100,
                ),
                "好評レビュー中の言及率": st.column_config.ProgressColumn(
                    format="%.1f%%", min_value=0, max_value=100,
                ),
                "比（不評÷好評）": st.column_config.NumberColumn(format="%.2f 倍"),
                "言及数": st.column_config.NumberColumn(format="%d 件"),
            },
        )
        st.caption("比が1より大きい項目ほど、不評レビューで多く語られています（上から順）。")

    if summary_df["is_reference"].any():
        st.caption(
            f"{_REFERENCE_MARK} 言及数が {aggregation.min_reliable_mentions} 件未満の項目は**参考値**です"
            "（グラフでは薄い色、表では灰色）。件数が少ないと好評率や言及率が大きくぶれます。"
        )

    render_metric_guide(aggregation.min_reliable_mentions)


def render_metric_guide(min_reliable_mentions: int = MIN_RELIABLE_MENTIONS) -> None:
    """各指標の計算式と読み方を st.expander で表示する."""
    with st.expander("📖 指標の見方"):
        st.markdown(
            f"""
**言及数・好評数・不評数・好評率**
その項目に言及したレビューの数と、そのうちおすすめ（好評）／おすすめしない（不評）の数。
好評率 = 好評数 ÷ 言及数。1件のレビューは1項目につき1回だけ数えます。

**95%信頼区間（エラーバー）**
Wilsonスコア区間で計算した好評率の幅です。今回の件数から推定すると、真の好評率はおおむねこの範囲にあります。
件数が少ないほど幅が広くなります。2つの項目の区間が大きく重なっているときは、差があるとは言い切れません。

**全体好評率との差（ポイント）**
項目の好評率 − 全体好評率。全体の好評率が高いゲームでは、どの項目も好評寄りに見えます。
そのため好評率の高さそのものではなく、**全体より低いか高いか**を見ます。マイナスが大きい項目ほど評価を下げています。

**不評レビュー中の言及率・好評レビュー中の言及率・その比**
不評レビュー中の言及率 = その項目に言及した不評レビュー数 ÷ 不評レビュー総数（好評側も同様）。
比 = 不評レビュー中の言及率 ÷ 好評レビュー中の言及率。**1より大きいほど不評レビューで多く語られる**項目で、
不評の原因になっている可能性が高いと読めます。比は件数の多さに左右されないので、言及率と合わせて見てください。

**参考値**
言及数が {min_reliable_mentions} 件未満の項目です。好評率や比が少数のレビューで大きく変わるため、結論には使わないでください。

**どの項目にも分類されなかったレビュー（カバレッジ）**
6項目のどれにも当てはまらなかったレビューの数と割合です。割合が大きいほど、項目別の集計に入っていない意見が多いことを意味します。
文単位で分類する方式では、該当なしの文の割合も表示します。

※ 現在のキーワード方式では、項目の好評／不評はレビュー全体の「おすすめする／しない」で決まります（「バグは多いが神ゲー」は動作性能の好評として数えられます）。
"""
        )


# ---------------------------------------------------------------------------
# 取得済みデータの絞り込み（サイドバー）
# ---------------------------------------------------------------------------
def render_filter_sidebar(reviews_df: pd.DataFrame, context_key: str) -> ReviewFilter:
    """サイドバーに期間・プレイ時間・購入形態の絞り込みを表示し、条件を返す.

    取得済みのデータを絞り込むだけで、APIは呼び直さない（取得は st.cache_data のキャッシュから読む）。
    すべて選んだ状態（既定）は「絞り込まない」とし、値が取得できないレビューも残す。

    Args:
        reviews_df: 取得した全レビュー。
        context_key: ゲーム・言語・件数を表す文字列（別のゲームに切り替えたとき期間の入力をリセットする）。

    Returns:
        ReviewFilter。
    """
    dates = [d for d in to_jst_dates(reviews_df["timestamp_created"]) if d is not None and not pd.isna(d)]
    with st.sidebar:
        st.divider()
        st.subheader("🔎 絞り込み（取得済みデータ）")
        st.caption("取得済みのレビューを絞り込むだけで、APIは呼び直しません。すべてのグラフと書き出しに反映されます。")

        start = end = None
        if dates:
            d_min, d_max = min(dates), max(dates)
            period = st.date_input(
                "期間（投稿日・日本時間）",
                value=(d_min, d_max),
                min_value=d_min,
                max_value=d_max,
                key=f"filter_period_{context_key}",
            )
            if isinstance(period, (tuple, list)) and len(period) == 2:
                start = None if period[0] == d_min else period[0]
                end = None if period[1] == d_max else period[1]

        bins_text = st.text_input(
            "プレイ時間の区切り（時間、カンマ区切り）",
            value=", ".join(f"{b:g}" for b in DEFAULT_PLAYTIME_BINS),
            key="filter_playtime_bins",
            help="既定の最初の区切り（2時間）は Steam の返金の目安です。セグメント比較にも使います。",
        )
        try:
            bins = parse_playtime_bins(bins_text)
        except ValueError as exc:
            st.warning(f"{exc} 既定の区切りを使います。")
            bins = DEFAULT_PLAYTIME_BINS
        labels = playtime_labels(bins)
        playtime = st.multiselect(
            "プレイ時間（レビュー時点）",
            labels,
            default=labels,
            key=f"filter_playtime_{'_'.join(f'{b:g}' for b in bins)}",
        )
        purchase = st.multiselect(
            "購入形態", list(PURCHASE_CATEGORIES), default=list(PURCHASE_CATEGORIES), key="filter_purchase",
        )

    return ReviewFilter(
        start_date=start,
        end_date=end,
        playtime_segments=None if set(playtime) == set(labels) else tuple(playtime),
        purchase_categories=None if set(purchase) == set(PURCHASE_CATEGORIES) else tuple(purchase),
        playtime_bins=bins,
    )


def describe_filter(flt: ReviewFilter) -> str:
    """絞り込み条件を短い日本語にする（画面表示用）."""
    parts = []
    if flt.start_date or flt.end_date:
        parts.append(f"期間 {flt.start_date or '最初'} 〜 {flt.end_date or '最新'}")
    if flt.playtime_segments is not None:
        parts.append("プレイ時間 " + "・".join(flt.playtime_segments))
    if flt.purchase_categories is not None:
        parts.append("購入形態 " + "・".join(flt.purchase_categories))
    return " / ".join(parts) if parts else "条件なし"


# ---------------------------------------------------------------------------
# 時系列
# ---------------------------------------------------------------------------
def _aspect_label(aspect_id: str) -> str:
    if aspect_id == OVERALL_ROW_ID:
        return "全体（レビュー数・好評率）"
    return next((a["name"] for a in ASPECT_DEFINITIONS if a["id"] == aspect_id), aspect_id)


def build_timeseries_chart(ts: TimeSeriesResult, target: str, data_start: Optional[datetime]) -> go.Figure:
    """件数（棒・左軸）と好評率（線・右軸）の2軸グラフ。取得データの始点を縦線で示す.

    Args:
        ts: aggregate_timeseries() の結果。
        target: OVERALL_ROW_ID（全体）または項目ID。
        data_start: 取得した中で最も古いレビューの日時（日本時間）。
    """
    if target == OVERALL_ROW_ID:
        df = ts.overall.rename(columns={"review_count": "count"})
        count_name = "レビュー数"
    else:
        df = ts.by_aspect[ts.by_aspect["aspect_id"] == target].rename(columns={"total": "count"})
        count_name = "言及数"
    unit = FREQ_LABELS[ts.freq]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=df["period_start"], y=df["count"], name=count_name,
            marker_color="rgba(46, 134, 193, 0.35)",
            hovertemplate=f"%{{x|%Y-%m-%d}}〜（{unit}）<br>{count_name}: %{{y:,}}件<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["period_start"], y=df["positive_rate"], name="好評率",
            mode="lines+markers", connectgaps=False,
            line=dict(color="#E67E22", width=2),
            customdata=df[["ci_lower", "ci_upper", "count"]].to_numpy(),
            hovertemplate=(
                "%{x|%Y-%m-%d}〜<br>好評率: %{y:.1f}%"
                "<br>95%信頼区間: %{customdata[0]:.1f}〜%{customdata[1]:.1f}%"
                "<br>件数: %{customdata[2]:,}件<extra></extra>"
            ),
        ),
        secondary_y=True,
    )
    if data_start is not None:
        # add_vline は日付軸の注記で不具合が出る版があるため、図形と注記を個別に置く
        x = data_start.replace(tzinfo=None).isoformat()
        fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, xref="x", yref="paper",
                      line=dict(color="#C0392B", width=1.5, dash="dot"))
        fig.add_annotation(x=x, y=1, xref="x", yref="paper", yanchor="bottom", showarrow=False,
                           text=f"取得データの始点 {data_start:%Y-%m-%d}", font=dict(color="#C0392B", size=11))
    fig.update_layout(
        title=f"{_aspect_label(target)}の推移（{unit}ごと）",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=80, b=20),
        height=400,
        bargap=0.1,
    )
    fig.update_yaxes(title_text=f"{count_name}（件）", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(title_text="好評率 (%)", secondary_y=True, range=[0, 100], ticksuffix="%")
    return fig


def _rate_with_ci(rate: Any, lower: Any, upper: Any) -> str:
    if rate is None or pd.isna(rate):
        return "—"
    return f"{rate:.1f}%（{lower:.1f}〜{upper:.1f}）"


@st.fragment
def render_timeseries_section(
    reviews_df: pd.DataFrame, mentions: pd.DataFrame, all_timestamps: pd.Series,
) -> None:
    """時系列の推移と、指定日の前後比較を表示する.

    この区画の操作（粒度・表示対象・基準日）は fragment として、この区画だけを再実行する。

    Args:
        reviews_df: 絞り込み後のレビュー。
        mentions: 分類結果（共通形式）。
        all_timestamps: 取得した全レビューの投稿日時（取得データの始点を示すため）。
    """
    st.subheader("📈 時系列の推移")
    all_dates = pd.to_datetime(pd.to_numeric(all_timestamps, errors="coerce"), unit="s", utc=True)
    data_start = all_dates.min().tz_convert(JST).to_pydatetime() if all_dates.notna().any() else None
    st.caption(
        "取得しているのは「最新N件」のため、古い期間ほど一部のレビューしか含まれません。"
        "赤い点線（取得データの始点）より前の期間はデータがなく、始点を含む最初の期間も一部だけです。"
        f"好評率は件数が {MIN_RELIABLE_MENTIONS} 件以上の期間だけ表示します。"
    )

    c1, c2 = st.columns([1, 2])
    freq = c1.radio("集計の単位", list(FREQ_LABELS), index=1, format_func=FREQ_LABELS.get,
                    horizontal=True, key="ts_freq")
    target = c2.selectbox("表示する対象", [OVERALL_ROW_ID] + [a["id"] for a in ASPECT_DEFINITIONS],
                          format_func=_aspect_label, key="ts_target")
    ts = aggregate_timeseries(reviews_df, mentions, ASPECT_DEFINITIONS, freq)
    if ts.overall.empty:
        st.info("投稿日時のわかるレビューがありません。")
        return
    st.plotly_chart(build_timeseries_chart(ts, target, data_start), width="stretch")

    # ---- 指定日の前後比較 ----
    st.markdown("**📅 指定日の前後比較**（例: パッチ配信日・セール開始日の前後）")
    dates = [d for d in to_jst_dates(reviews_df["timestamp_created"]) if d is not None and not pd.isna(d)]
    d_min, d_max = min(dates), max(dates)
    c3, c4 = st.columns(2)
    pivot = c3.date_input(
        "基準日（日本時間。当日は「後」に含めます）",
        value=max(d_min, d_max - timedelta(days=14)),
        min_value=d_min, max_value=d_max,
        key=f"ba_pivot_{d_min}_{d_max}",
    )
    window = int(c4.number_input("前後それぞれの日数", min_value=1, max_value=180, value=14, key="ba_window"))
    res = compare_before_after(reviews_df, mentions, ASPECT_DEFINITIONS, pivot, window)
    st.caption(
        f"前: {res.before_start} 〜 {res.before_end} ／ 後: {res.after_start} 〜 {res.after_end}"
        f"（分析対象のデータ: {res.data_start} 〜 {res.data_end}）"
    )
    if res.before_truncated:
        st.warning(
            f"「前」の期間の一部（{res.before_start} 〜 {res.data_start}）は、取得データ（最新N件）より古いため含まれていません。"
            "取得上限を増やすか、前後の日数を短くしてください。"
        )
    if res.after_truncated:
        st.warning(
            f"「後」の期間の一部は、まだ投稿がないか、分析対象のデータ（〜{res.data_end}）より新しいため含まれていません。"
            "基準日を早めるか、前後の日数を短くしてください。"
        )

    t = res.table
    view = pd.DataFrame({
        "評価項目": [n + ("※" if r else "") for n, r in zip(t["name"], t["is_reference"])],
        "前: 件数": t["before_total"],
        "前: 好評率（95%CI）": [_rate_with_ci(*v) for v in zip(t["before_rate"], t["before_ci_lower"], t["before_ci_upper"])],
        "後: 件数": t["after_total"],
        "後: 好評率（95%CI）": [_rate_with_ci(*v) for v in zip(t["after_rate"], t["after_ci_lower"], t["after_ci_upper"])],
        "差（後−前, pt）": t["diff"],
    })
    st.dataframe(
        view, width="stretch", hide_index=True,
        column_config={"差（後−前, pt）": st.column_config.NumberColumn(format="%+.1f")},
    )
    st.caption(
        f"※ 前後どちらかの件数が {MIN_RELIABLE_MENTIONS} 件未満で、参考値です。"
        "前後の信頼区間が大きく重なっている場合、差があるとは言い切れません。"
    )


# ---------------------------------------------------------------------------
# セグメント比較
# ---------------------------------------------------------------------------
def build_segment_heatmap(result: SegmentResult, value: str, overall_rate: Optional[float]) -> go.Figure:
    """セグメント（行）× 評価項目（列）のヒートマップ.

    Args:
        result: segment_comparison() の結果。
        value: "positive_rate"（好評率）または "mention_rate"（言及率）。
        overall_rate: 分析対象全体の好評率（好評率の色の中心に使う）。
    """
    summary = result.summary.set_index("segment")
    segments = list(summary.index)
    row_labels = [f"{s}（n={int(summary.loc[s, 'n_reviews']):,}）" for s in segments]
    aspect_ids = [a["id"] for a in ASPECT_DEFINITIONS]
    col_labels = [a["name"] for a in ASPECT_DEFINITIONS]
    pivot = result.by_aspect.pivot(index="segment", columns="aspect_id", values=value).reindex(
        index=segments, columns=aspect_ids
    )
    totals = result.by_aspect.pivot(index="segment", columns="aspect_id", values="total").reindex(
        index=segments, columns=aspect_ids
    )
    if value == "positive_rate":
        # 先頭列にセグメント全体の好評率を置く
        pivot.insert(0, "__all__", summary["positive_rate"])
        totals.insert(0, "__all__", summary["n_reviews"])
        col_labels = ["全体"] + col_labels

    z = pivot.astype(float).to_numpy()
    text = [
        [("—" if pd.isna(v) else f"{v:.0f}%") + f"<br>n={int(n)}" for v, n in zip(zr, nr)]
        for zr, nr in zip(z, totals.fillna(0).to_numpy())
    ]
    if value == "positive_rate":
        heat = go.Heatmap(z=z, x=col_labels, y=row_labels, text=text, texttemplate="%{text}",
                          colorscale="RdBu", zmin=0, zmax=100, zmid=overall_rate if overall_rate is not None else 50,
                          colorbar=dict(title="好評率(%)"),
                          hovertemplate="%{y}<br>%{x}<br>好評率: %{z:.1f}%<extra></extra>")
        title = "セグメント別の好評率（項目別）"
    else:
        heat = go.Heatmap(z=z, x=col_labels, y=row_labels, text=text, texttemplate="%{text}",
                          colorscale="Blues", zmin=0, colorbar=dict(title="言及率(%)"),
                          hovertemplate="%{y}<br>%{x}<br>言及率: %{z:.1f}%<extra></extra>")
        title = "セグメント別の言及率（その区分のレビューのうち項目に触れた割合）"
    fig = go.Figure(heat)
    fig.update_layout(title=title, yaxis=dict(autorange="reversed"),
                      margin=dict(l=20, r=20, t=60, b=20), height=120 + 60 * len(segments))
    return fig


@st.fragment
def render_segment_section(
    reviews_df: pd.DataFrame, mentions: pd.DataFrame, bins: Tuple[float, ...],
) -> None:
    """プレイ時間・購入形態などのセグメントごとに、項目別の好評率と言及率を比べる.

    Args:
        reviews_df: 絞り込み後のレビュー。
        mentions: 分類結果（共通形式）。
        bins: プレイ時間の区切り（サイドバーで変更）。
    """
    st.subheader("👥 セグメント比較")
    segments = available_segments(reviews_df, bins)
    if not segments:
        st.info("セグメントに使える属性（プレイ時間・購入形態など）がデータにありません。")
        return
    keys = [s.key for s in segments]
    labels = {s.key: s.label for s in segments}
    kind = st.radio("比べる属性", keys, format_func=labels.get, horizontal=True, key="segment_kind")
    seg = next(s for s in segments if s.key == kind)

    if kind == "playtime":
        _, source = playtime_hours(reviews_df)
        fallback = int((source == PLAYTIME_SOURCE_FOREVER).sum())
        if fallback:
            st.caption(
                f"⚠️ {fallback:,} 件はレビュー時点のプレイ時間（playtime_at_review）が取得できなかったため、"
                "累計プレイ時間（playtime_forever）で代用しています。"
            )
        else:
            st.caption("プレイ時間は、レビューを書いた時点の値（playtime_at_review）を使っています。")

    overall = aggregate(reviews_df, mentions, ASPECT_DEFINITIONS).overall_positive_rate
    result = segment_comparison(reviews_df, mentions, ASPECT_DEFINITIONS, seg.values, seg.order)
    present = int((result.summary["n_reviews"] > 0).sum())
    if present < 2:
        st.info(f"このデータでは「{seg.label}」の区分が1種類しかないため、比較できません。")

    col_rate, col_mention = st.columns(2)
    with col_rate:
        st.plotly_chart(build_segment_heatmap(result, "positive_rate", overall), width="stretch")
    with col_mention:
        st.plotly_chart(build_segment_heatmap(result, "mention_rate", overall), width="stretch")
    st.caption(
        f"好評率は件数が {MIN_RELIABLE_MENTIONS} 件以上のマスだけ表示します（「—」は件数不足）。"
        f"色の中心（白）は分析対象全体の好評率（{overall:.1f}%）で、青いほど好評、赤いほど不評です。"
        if overall is not None else ""
    )
    if result.unassigned:
        st.caption(f"区分を決められないレビュー {result.unassigned:,} 件（値が取得できない）は除いています。")


# ---------------------------------------------------------------------------
# AIアスペクト別要約
# ---------------------------------------------------------------------------
_SUMMARY_ERROR_GUIDE: Dict[str, str] = {
    "timeout": "Gemini API の応答がタイムアウトしました。しばらく待ってから、もう一度「AI要約を生成」を押してください。",
    "rate_limit": "Gemini API のレート制限に達しました。数分待ってから再度お試しください（上限は Google AI Studio で確認できます）。",
    "auth": "APIキーが無効か、権限がありません。GEMINI_API_KEY の値を確認してください。",
    "invalid_json": "AIの応答が想定した形式ではなかったため、表示を見送りました。もう一度お試しください。",
    "sdk_missing": "google-genai がインストールされていません。`pip install -r requirements.txt` を実行してください。",
    "api_error": "Gemini API の呼び出しに失敗しました。時間をおいて再度お試しください。",
}


@st.cache_data(ttl=3600, show_spinner=False)
def cached_representatives(
    dataset_key: str, _reviews: List[Dict[str, Any]], _mentions: pd.DataFrame,
) -> pd.DataFrame:
    """代表レビューを選ぶ（同じデータセットなら選び直さない）."""
    del dataset_key  # キャッシュキーとしてのみ使う
    return select_representatives(
        _reviews, _mentions, ASPECT_DEFINITIONS,
        sentence_matcher=matches_aspect,
    )


@st.cache_data(ttl=24 * 3600, show_spinner=False, max_entries=200)
def cached_generate_summary(
    dataset_key: str, model: str, prompt_version: str,
    _selection: pd.DataFrame, _api_key: str, _game_name: str,
) -> SummaryResult:
    """要約を生成する（同じデータセット・モデル・プロンプトなら再生成しない）.

    APIキーは "_" 付きの引数にしてキャッシュキーに含めない。失敗（例外）はキャッシュされない。
    """
    del dataset_key, prompt_version  # キャッシュキーとしてのみ使う
    generate = make_gemini_generate_fn(_api_key)
    return summarize(_selection, ASPECT_DEFINITIONS, _game_name, generate, model)


@st.cache_resource
def _generated_summary_keys() -> set:
    """生成済みの要約のキー（別のセッションでも、生成済みなら自動で表示するため）."""
    return set()


def _escape_label(text: str) -> str:
    """AIの出力を expander の見出しに使うとき、Markdown として解釈されないようにする."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|>~<])", r"\\\1", text)


def _render_points(
    points: List[SummaryPoint], icon: str, empty_text: str, selection_by_id: Dict[str, Dict[str, Any]],
) -> None:
    """良い点/悪い点の箇条書き。展開すると根拠レビューの本文を表示する."""
    if not points:
        st.caption(empty_text)
        return
    for point in points:
        with st.expander(f"{icon} {_escape_label(point.text)}"):
            for rid in point.evidence_ids:
                row = selection_by_id.get(rid)
                if row is None:
                    continue
                st.caption(
                    f"レビューID {rid} ・ 参考になった {int(row['votes_up']):,} 件"
                    f"（{'この項目を好評' if row['side'] == 'positive' else 'この項目を不評'}）"
                )
                text = str(row["review_text"])
                st.text(text if len(text) <= 1200 else text[:1200] + " …")


def render_representatives_table(selection: pd.DataFrame) -> None:
    """要約に使う代表レビューの一覧（APIキーがないときや、生成前の確認用）."""
    with st.expander(f"要約に使う代表レビュー（{len(selection)}件）を見る"):
        st.dataframe(
            pd.DataFrame({
                "評価項目": selection["aspect_id"].map({a["id"]: a["name"] for a in ASPECT_DEFINITIONS}),
                "側": selection["side"].map({"positive": "好評", "negative": "不評"}),
                "順位": selection["rank"],
                "抜粋": selection["excerpt"],
                "参考になった": selection["votes_up"],
                "レビューID": selection["recommendationid"],
            }),
            width="stretch", hide_index=True,
        )


def _select_and_describe(
    reviews: List[Dict[str, Any]], mentions: pd.DataFrame, game_name: str, dataset_key: str, model: str,
) -> pd.DataFrame:
    """代表レビューを選び（キャッシュ）、1回のリクエストの大きさの目安を表示する."""
    selection = cached_representatives(dataset_key, reviews, mentions)
    if not selection.empty:
        request = build_request(selection, ASPECT_DEFINITIONS, game_name, model)
        low, high = estimate_tokens(request["system_instruction"] + request["input"])
        st.caption(
            f"1回のリクエスト: 代表レビュー {len(selection)} 件・入力 {len(request['input']):,} 文字"
            f"（約 {low:,}〜{high:,} トークンと推定）／ モデル: `{model}`"
        )
    return selection


@st.fragment
def render_summary_section(
    reviews: List[Dict[str, Any]],
    mentions: pd.DataFrame,
    summary_df: pd.DataFrame,
    game_name: str,
    dataset_key: str,
) -> None:
    """AIアスペクト別要約のエリア（ボタン操作はこの区画だけを再実行する）.

    キー未設定・API失敗・JSON不正・レート制限のときも、このエリアに案内を出すだけで、
    上のグラフや集計はそのまま表示する。代表レビューの選定（1秒前後）は、必要になったときだけ行う。
    """
    st.subheader("🤖 AIアスペクト別要約")
    st.caption(
        "⚠️ AIによる要約で、誤りを含む可能性があります。各ポイントを開くと、根拠になったレビューの本文を確認できます。"
        "要約は、項目ごとに好評側・不評側から選んだ代表レビュー（参考になった数・項目との関連・内容の重複のなさで選定）だけをもとにしています。"
    )
    model = resolve_model()

    api_key = get_gemini_api_key()
    if not api_key:
        st.info(
            "AI要約を使うには Gemini の APIキーが必要です。次のどちらかで設定してください（グラフと集計はキーなしで使えます）。\n\n"
            "- `.streamlit/secrets.toml` に `GEMINI_API_KEY = \"...\"` を書く（Streamlit Cloud では Secrets 設定画面）\n"
            "- 環境変数 `GEMINI_API_KEY` を設定する"
        )
        if st.toggle("要約に使う代表レビューを見る", key="summary_show_representatives"):
            selection = _select_and_describe(reviews, mentions, game_name, dataset_key, model)
            render_representatives_table(selection)
        return

    full_key = f"{dataset_key}|{model}|{PROMPT_VERSION}"
    generated = _generated_summary_keys()
    clicked = st.button(
        "✨ AI要約を生成", type="primary", key="summary_generate",
        help="Gemini に1回だけリクエストします。同じデータでは再生成せず、保存済みの結果を表示します。",
    )
    if not clicked and full_key not in generated:
        st.caption(
            "ボタンを押すと、項目ごとに代表レビューを選び、全項目の要約を1回のリクエストでまとめて生成します"
            f"（モデル: `{model}`）。"
        )
        return

    selection = _select_and_describe(reviews, mentions, game_name, dataset_key, model)
    if selection.empty:
        st.info("要約に使える代表レビューがありません（どの項目にも分類されたレビューがない可能性があります）。")
        return

    try:
        with st.spinner("AI要約を生成しています..."):
            result = cached_generate_summary(dataset_key, model, PROMPT_VERSION, selection, api_key, game_name)
    except SummaryError as exc:
        if exc.kind == "empty_input":
            st.info(str(exc))
        else:
            st.warning(f"{exc}\n\n{_SUMMARY_ERROR_GUIDE.get(exc.kind, _SUMMARY_ERROR_GUIDE['api_error'])}")
        render_representatives_table(selection)
        return
    generated.add(full_key)

    selection_by_id = {
        str(r["recommendationid"]): r for r in selection.drop_duplicates("recommendationid").to_dict("records")
    }
    cols = st.columns(3)
    for idx, aspect in enumerate(ASPECT_DEFINITIONS):
        row = summary_df[summary_df["id"] == aspect["id"]].iloc[0]
        aspect_summary = result.aspects.get(aspect["id"])
        with cols[idx % 3]:
            with st.container(border=True):
                st.markdown(f"**{aspect['name']}**")
                rate_text = f"{row['positive_rate']}%" if pd.notna(row["positive_rate"]) else "-"
                st.caption(f"言及: {int(row['total'])}件 / 好評率: {rate_text}")
                st.markdown("**良い点**")
                _render_points(aspect_summary.good_points if aspect_summary else [], "👍",
                               "根拠のある良い点は挙げられませんでした。", selection_by_id)
                st.markdown("**悪い点**")
                _render_points(aspect_summary.bad_points if aspect_summary else [], "👎",
                               "根拠のある悪い点は挙げられませんでした。", selection_by_id)
    notes = [f"モデル: {result.model}（プロンプト v{result.prompt_version}）"]
    if result.dropped_points:
        notes.append(f"根拠のレビューIDが入力にない、または根拠がない要約 {result.dropped_points} 件は表示していません")
    st.caption(" ／ ".join(notes))
    render_representatives_table(selection)


# ---------------------------------------------------------------------------
# データのダウンロード
# ---------------------------------------------------------------------------
def render_download_section(files: ExportFiles) -> None:
    """取得データ・集計・メタデータのダウンロードボタンを表示する.

    on_click="ignore" にして、ボタンを押してもアプリを再実行しないようにする。

    Args:
        files: cached_export_files() で生成したファイル一式。
    """
    st.markdown("##### 📥 データをダウンロード")
    st.caption(
        "研究に使う場合は、取得日時・取得条件・分類方式（メタデータJSON）を含む ZIP をおすすめします。"
        "CSV は Excel でそのまま開けます（UTF-8 BOM付き）。"
        "個人を特定し得る情報（SteamID）は含みません。"
    )
    col_zip, col_csv, col_parquet, col_summary = st.columns(4)
    with col_zip:
        st.download_button(
            "📦 一式（ZIP）",
            data=files.bundle_zip,
            file_name=files.bundle_zip_name,
            mime="application/zip",
            type="primary",
            on_click="ignore",
            width="stretch",
            help="レビューCSV・Parquet・項目別集計CSV・メタデータJSONをまとめたもの",
        )
    with col_csv:
        st.download_button(
            "レビュー（CSV）",
            data=files.reviews_csv,
            file_name=files.reviews_csv_name,
            mime="text/csv",
            on_click="ignore",
            width="stretch",
        )
    with col_parquet:
        st.download_button(
            "レビュー（Parquet）",
            data=files.reviews_parquet,
            file_name=files.reviews_parquet_name,
            mime="application/octet-stream",
            on_click="ignore",
            width="stretch",
        )
    with col_summary:
        st.download_button(
            "項目別集計（CSV）",
            data=files.summary_csv,
            file_name=files.summary_csv_name,
            mime="text/csv",
            on_click="ignore",
            width="stretch",
        )


# ---------------------------------------------------------------------------
# UIレイアウト
# ---------------------------------------------------------------------------
MAX_REVIEWS_KEY = "sidebar_max_reviews"
LANGUAGE_KEY = "sidebar_language"
SEARCH_TERM_KEY = "search_term"
MAIN_INPUT_KEY = "main_input"
_LANGUAGE_LABEL_BY_CODE = {code: label for label, code in LANGUAGE_OPTIONS.items()}


def init_from_query_params() -> None:
    """URLの ?app_id=&lang=&max= から、分析対象と取得設定の初期値を入れる（セッションの最初の1回だけ）.

    共有されたURLを開くと、同じゲーム・同じ条件の分析画面がそのまま開くようにする。
    """
    if st.session_state.get("_query_params_loaded"):
        return
    st.session_state["_query_params_loaded"] = True
    params = st.query_params
    app_id = extract_app_id(params.get("app_id", ""))
    if app_id:
        st.session_state["active_target"] = app_id
        st.session_state["last_url_input"] = f"https://store.steampowered.com/app/{app_id}/"
        st.session_state[MAIN_INPUT_KEY] = st.session_state["last_url_input"]
    lang = params.get("lang")
    if lang in _LANGUAGE_LABEL_BY_CODE:
        st.session_state[LANGUAGE_KEY] = _LANGUAGE_LABEL_BY_CODE[lang]
    try:
        max_reviews = int(params.get("max", ""))
        if 100 <= max_reviews <= 2000:
            st.session_state[MAX_REVIEWS_KEY] = max_reviews // 100 * 100
    except ValueError:
        pass


def sync_query_params(app_id: str, language: str, max_reviews: int) -> None:
    """表示中の分析条件をURLに反映する（このURLを共有すれば同じ画面が開く）."""
    wanted = {"app_id": app_id, "lang": language, "max": str(max_reviews)}
    if {k: st.query_params.get(k) for k in wanted} != wanted:
        st.query_params.update(wanted)


def select_game(app_id: str) -> None:
    """検索候補から選んだゲームを分析対象にする."""
    st.session_state["active_target"] = app_id
    st.session_state["last_url_input"] = f"https://store.steampowered.com/app/{app_id}/"
    st.session_state[MAIN_INPUT_KEY] = st.session_state["last_url_input"]
    st.session_state.pop(SEARCH_TERM_KEY, None)


def render_search_results(term: str) -> None:
    """ゲーム名の検索結果を、ヘッダー画像つきの候補として表示する（最大10件）."""
    try:
        with st.spinner(f"「{term}」をSteamストアで検索しています..."):
            candidates = cached_search_store(term)
    except SteamAPIError as exc:
        st.error(
            f"Steamストアの検索に失敗しました: {exc}\n\n"
            "時間をおいて再度お試しいただくか、ストアページのURLまたはAppIDを直接入力してください。"
        )
        return
    if not candidates:
        st.warning(
            f"「{term}」に一致するゲームが見つかりませんでした。"
            "表記を変える（例: 英語名・略称）、またはストアページのURL・AppIDを直接入力してください。"
        )
        return
    st.markdown(f"##### 🔍 「{term}」の検索結果（{len(candidates)}件）— 分析するゲームを選んでください")
    cols = st.columns(3)
    for i, game in enumerate(candidates):
        with cols[i % 3]:
            with st.container(border=True):
                st.image(game["header_image"], width="stretch")
                st.markdown(f"**{game['name']}**")
                st.caption(f"AppID: {game['app_id']} ｜ {game['price']}")
                st.button(
                    "このゲームを分析", key=f"select_game_{game['app_id']}", width="stretch",
                    on_click=select_game, args=(game["app_id"],),
                )


def fetch_reviews_with_progress(
    app_id: str, language: str, max_reviews: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], datetime, datetime]:
    """レビューを取得する。キャッシュにあれば即座に返し、なければ進捗バーと暫定グラフを出しながら取得する.

    st.cache_data の関数の中からは画面を逐次更新できないため、取得結果のキャッシュは app_common の
    TTLCache で明示的に持ち、キャッシュの有無で表示を分けている。

    Raises:
        SteamAPIError: 取得に失敗した場合。
    """
    if is_reviews_cached(app_id, language, max_reviews):
        return cached_fetch_reviews(app_id=app_id, language=language, max_reviews=max_reviews)

    with st.status(
        f"最新レビューを取得しています（最大 {max_reviews:,} 件 / 言語: {language}）...", expanded=True,
    ) as status:
        progress = st.progress(0.0, text=f"0 / {max_reviews:,} 件")
        preview = st.empty()
        last_drawn = {"count": 0}

        def on_progress(fetched: int, total: int) -> None:
            progress.progress(min(fetched / max(total, 1), 1.0), text=f"{fetched:,} / {total:,} 件を取得しました")

        def on_partial(partial: List[Dict[str, Any]]) -> None:
            # 300件ごと（と最初のページ）に、取得済みの分だけで暫定グラフを描き直す
            if last_drawn["count"] and len(partial) - last_drawn["count"] < 300:
                return
            last_drawn["count"] = len(partial)
            aggregation, _, _ = analyze_reviews_keyword_mode(partial)
            fig = build_bar_chart(aggregation.summary)
            fig.update_layout(title=f"暫定: 取得済み {len(partial):,} 件時点の項目別言及数（取得完了で更新されます）")
            preview.plotly_chart(fig, width="stretch", key=f"provisional_chart_{len(partial)}")

        result = cached_fetch_reviews(
            app_id=app_id, language=language, max_reviews=max_reviews,
            progress_callback=on_progress, partial_callback=on_partial,
        )
        preview.empty()
        progress.progress(1.0, text=f"{len(result[0]):,} 件を取得しました")
        status.update(label=f"取得完了: {len(result[0]):,} 件の最新レビュー", state="complete", expanded=False)
    return result


def main() -> None:
    st.title("🎮 Steamレビュー リアルタイム分析（デモ版）")
    st.caption(
        "SteamストアページのURL・AppID・ゲーム名のどれかを入力すると、最新レビューの取得から項目別のグラフ化までを実行します。"
        "（※現在は暫定キーワード方式で分類しています）"
    )
    init_from_query_params()

    # サイドバー：取得設定・キャッシュ破棄
    with st.sidebar:
        st.header("⚙️ 取得設定")
        st.session_state.setdefault(MAX_REVIEWS_KEY, 1500)
        st.session_state.setdefault(LANGUAGE_KEY, list(LANGUAGE_OPTIONS)[0])
        max_reviews = st.slider(
            "最大取得レビュー件数",
            min_value=100,
            max_value=2000,
            step=100,
            key=MAX_REVIEWS_KEY,
            help="数万件あるゲームでも一定時間で終わるよう上限を設けています（既定: 1,500件）。",
        )
        language_label = st.selectbox(
            "レビュー言語",
            options=list(LANGUAGE_OPTIONS),
            key=LANGUAGE_KEY,
            help="日本語レビューが少ないインディーゲーム等の確認用に切り替え可能です。",
        )
        selected_language = LANGUAGE_OPTIONS[language_label]

        st.divider()
        st.subheader("キャッシュ管理")
        st.caption("取得結果は1時間キャッシュされ、同じゲーム・同じ条件なら2回目以降はすぐ表示されます。")
        if st.button("🗑️ キャッシュを破棄して再取得可能にする", width="stretch"):
            clear_all_caches()
            st.success("キャッシュを破棄しました。次に表示するときは Steam から取得し直します。")

        st.divider()
        st.markdown(
            "**現在の実装ステータス**\n"
            "- ✅ URL・AppID・ゲーム名での検索、URL共有（?app_id=）\n"
            "- ✅ Steam APIリアルタイム取得（進捗表示・1時間キャッシュ）\n"
            "- 🟡 項目分類（暫定キーワード方式。埋め込み分類は確認待ち）\n"
            "- ✅ 項目別集計・信頼区間・時系列・セグメント比較・絞り込み\n"
            "- ✅ データ書き出し（CSV / Parquet / ZIP・メタデータ付き）\n"
            "- ✅ 精度評価（annotate / evaluate ページ）\n"
            "- ✅ タイトル比較（compare ページ）\n"
            "- ✅ AI要約（Gemini。GEMINI_API_KEY が必要）\n"
            "- ⏳ 永続キャッシュ・差分更新（保存先の確認待ち）"
        )

    # 入力フォーム（st.formで不要な再実行を抑制）。URL / AppID 以外はゲーム名として検索する
    with st.form("steam_url_form"):
        col_input, col_btn = st.columns([5, 1])
        with col_input:
            st.session_state.setdefault(
                MAIN_INPUT_KEY,
                st.session_state.get("last_url_input", "https://store.steampowered.com/app/2246340/Monster_Hunter_Wilds/"),
            )
            url_input = st.text_input(
                "SteamストアページのURL・AppID・ゲーム名のどれかを入力してください",
                placeholder="例: モンスターハンター / Monster Hunter / 2246340 / https://store.steampowered.com/app/2246340/",
                key=MAIN_INPUT_KEY,
            )
        with col_btn:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("分析する", type="primary", width="stretch")

    if submitted:
        st.session_state["last_url_input"] = url_input
        if extract_app_id(url_input):
            st.session_state["active_target"] = url_input
            st.session_state.pop(SEARCH_TERM_KEY, None)
        elif url_input.strip():
            # URL / AppID でなければゲーム名として検索し、候補から選んでもらう
            st.session_state[SEARCH_TERM_KEY] = url_input.strip()
            st.session_state.pop("active_target", None)

    search_term = st.session_state.get(SEARCH_TERM_KEY)
    if search_term:
        render_search_results(search_term)
        return

    target = st.session_state.get("active_target")
    if not target:
        st.info("上の入力欄にSteamストアページのURL・AppID・ゲーム名のどれかを入力して「分析する」を押してください。")
        return

    app_id = extract_app_id(target)
    if not app_id:
        st.error(
            "入力からAppIDを読み取れませんでした。"
            "`https://store.steampowered.com/app/数字/...` 形式のURL、数字のみのAppID、またはゲーム名を入力してください。"
        )
        return
    sync_query_params(app_id, selected_language, max_reviews)

    # -----------------------------------------------------------------------
    # 段階1: ゲーム基本情報を先に表示（〜数秒）
    # -----------------------------------------------------------------------
    info_container = st.container()
    try:
        with st.spinner("ゲーム情報を取得中..."):
            details = cached_fetch_app_details(app_id=app_id, language=selected_language)
    except SteamAPIError as exc:
        st.error(
            f"ゲーム情報の取得に失敗しました: {exc}\n\n"
            "AppIDが正しいか確認し、時間をおいて再度お試しください。"
        )
        return

    with info_container:
        st.divider()
        col_img, col_meta = st.columns([1.2, 2.5])
        with col_img:
            if details.get("header_image"):
                st.image(details["header_image"], width="stretch")
        with col_meta:
            st.subheader(f"{details['name']} (AppID: {app_id})")
            if details.get("short_description"):
                st.write(details["short_description"])

            score_raw = details.get("review_score_desc", "データなし")
            score_disp = SCORE_DESC_JA_MAP.get(score_raw, score_raw)
            pos_rate_str = (
                f"{details['positive_rate']}%"
                if details["positive_rate"] is not None
                else "-"
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("総合評価（選択言語）", score_disp)
            m2.metric("好評率", pos_rate_str)
            m3.metric("総レビュー数", f"{details['total_reviews']:,} 件")

            dev_text = ", ".join(details.get("developers", [])) or "不明"
            st.caption(
                f"開発元: {dev_text} ｜ 発売日: {details['release_date']} ｜ "
                f"[ストアページを開く]({details['store_url']})"
            )

    # -----------------------------------------------------------------------
    # 段階2: 最新レビューの取得・集計・グラフ表示（LLMなし）
    # -----------------------------------------------------------------------
    st.divider()
    try:
        reviews, review_summary, fetch_started_at, fetch_finished_at = fetch_reviews_with_progress(
            app_id, selected_language, max_reviews,
        )
    except SteamAPIError as exc:
        st.error(
            f"レビューの取得中にエラーが発生しました: {exc}\n\n"
            "時間をおいて再度お試しください。続く場合は、サイドバーの「最大取得レビュー件数」を減らしてください。"
        )
        return
    fetched_at = fetch_finished_at.astimezone(JST).strftime("%Y-%m-%d %H:%M:%S JST")
    # ラベル付け・評価ページの既定値にするため、分析した条件を残す
    remember_last_analysis(app_id, selected_language, max_reviews)

    if not reviews:
        st.warning(
            "選択した条件ではレビューが見つかりませんでした。"
            + (
                "左サイドバーの「レビュー言語」を「全言語 (all)」に変更して再度お試しください。"
                if selected_language != "all"
                else "AppIDが正しいか、ストアページでレビューが公開されているかを確認してください。"
            )
        )
        return

    # -----------------------------------------------------------------------
    # 取得済みデータの絞り込み（APIは呼び直さず、取得済みデータを集計し直すだけ）
    # -----------------------------------------------------------------------
    all_reviews_df = pd.DataFrame(reviews)
    review_filter = render_filter_sidebar(all_reviews_df, f"{app_id}_{selected_language}_{max_reviews}")
    filtered_df = apply_filter(all_reviews_df, review_filter)
    filtered_reviews = [reviews[i] for i in filtered_df.index]
    if not filtered_reviews:
        st.warning(
            f"取得した {len(reviews):,} 件のうち、絞り込み条件に合うレビューがありません。"
            "左サイドバーの「絞り込み」の条件をゆるめてください。"
        )
        return
    aggregation, matched_by_aspect, mentions = analyze_reviews_keyword_mode(filtered_reviews)
    summary_df = aggregation.summary

    # 分析対象（絞り込み後）のサマリー指標
    total_fetched = len(filtered_reviews)
    pos_fetched = sum(1 for r in filtered_reviews if r["voted_up"])
    neg_fetched = total_fetched - pos_fetched
    fetched_pos_rate = round((pos_fetched / total_fetched) * 100, 1)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("分析対象レビュー数", f"{total_fetched:,} 件")
    c2.metric("おすすめ（好評）", f"{pos_fetched:,} 件")
    c3.metric("おすすめしない（不評）", f"{neg_fetched:,} 件")
    c4.metric("最新レビュー好評率", f"{fetched_pos_rate}%")
    if len(filtered_reviews) < len(reviews):
        st.caption(
            f"🔎 絞り込み中: 取得した {len(reviews):,} 件のうち {len(filtered_reviews):,} 件を分析しています"
            f"（{describe_filter(review_filter)}）。すべてのグラフと書き出しに反映されます。"
        )

    # 書き出しファイルとメタデータ（キャッシュ済み。ダウンロードボタンでの再実行でも再生成しない）
    export_files = cached_export_files(
        app_id=app_id,
        language=selected_language,
        max_reviews=max_reviews,
        fetch_finished_at_iso=fetch_finished_at.isoformat(),
        filter_key=review_filter.cache_key(),
        _reviews=filtered_reviews,
        _all_reviews=reviews,
        _filters=review_filter.to_dict(),
        _summary=review_summary,
        _app_name=details["name"],
        _fetch_started_at=fetch_started_at,
        _fetch_finished_at=fetch_finished_at,
    )
    meta = export_files.metadata
    period_text = (
        f"{meta.oldest_review_at_jst[:16].replace('T', ' ')} 〜 "
        f"{meta.newest_review_at_jst[:16].replace('T', ' ')}"
        if meta.oldest_review_at_jst and meta.newest_review_at_jst
        else "不明"
    )
    total_on_steam_text = (
        f"（同じ言語条件でのSteam上の総レビュー数: {meta.total_reviews_on_steam:,} 件）"
        if meta.total_reviews_on_steam
        else ""
    )
    st.info(
        f"このデータは **{fetched_at}** に取得した **最新 {meta.fetched_count:,} 件のサンプル** です"
        f"{total_on_steam_text}。全レビューではありません。\n\n"
        f"- 対象期間（最古〜最新レビューの投稿日時, JST）: {period_text}\n"
        f"- 取得条件: 言語 {meta.language} / 並び順 {meta.review_filter_name} / 上限 {meta.max_reviews:,} 件"
    )

    # 棒グラフと好評・不評の内訳円グラフを並列表示
    col_bar, col_pie = st.columns(2)
    with col_bar:
        st.plotly_chart(build_bar_chart(summary_df), width="stretch")
    with col_pie:
        st.plotly_chart(build_share_pie_chart(summary_df), width="stretch")
        st.caption("※1件のレビューが複数項目に言及する場合があるため、合計は言及件数ベースです")

    # 全体好評率を基準にした項目別の読み取り（信頼区間・不評要因・カバレッジ）
    render_aggregation_section(aggregation)

    with st.expander("📊 項目別集計テーブルを見る"):
        display_df = summary_df[
            ["name", "total", "positive", "negative", "positive_rate",
             "ci_lower", "ci_upper", "diff_from_overall", "is_reference"]
        ].rename(
            columns={
                "name": "評価項目",
                "total": "言及数",
                "positive": "好評",
                "negative": "不評",
                "positive_rate": "好評率 (%)",
                "ci_lower": "95%CI 下限",
                "ci_upper": "95%CI 上限",
                "diff_from_overall": "全体との差 (pt)",
                "is_reference": "参考値",
            }
        )
        st.dataframe(display_df, width="stretch", hide_index=True)

    # 時間とプレイヤー属性による切り分け（区画内の操作は fragment で、その区画だけ再実行する）
    st.divider()
    render_timeseries_section(filtered_df, mentions, all_reviews_df["timestamp_created"])
    st.divider()
    render_segment_section(filtered_df, mentions, review_filter.playtime_bins)

    render_download_section(export_files)

    # -----------------------------------------------------------------------
    # 段階3: AIアスペクト別要約（失敗しても上のグラフはそのまま。このエリアだけ案内を出す）
    # -----------------------------------------------------------------------
    st.divider()
    dataset_key = "|".join([
        app_id, selected_language, str(max_reviews), fetch_finished_at.isoformat(),
        review_filter.cache_key(), CLASSIFIER_NAME, meta.aspect_definitions_sha256,
    ])
    render_summary_section(filtered_reviews, mentions, summary_df, details["name"], dataset_key)

    # -----------------------------------------------------------------------
    # おまけ：項目別に拾われた実レビューの確認タブ（精度検証用）
    # -----------------------------------------------------------------------
    st.divider()
    render_pickup_section(matched_by_aspect)


_PICKUP_SORTS: Dict[str, Tuple[str, str]] = {
    "参考になった順": ("votes_up", "参考になった"),
    "新しい順": ("timestamp_created", "投稿日"),
    "プレイ時間の長い順": ("playtime_forever_hours", "プレイ時間"),
}


@st.fragment
def render_pickup_section(matched_by_aspect: Dict[str, pd.DataFrame]) -> None:
    """項目別に拾われた実レビューの確認（表示件数・並び順の変更は、この区画だけを再実行する）."""
    st.subheader("💬 項目別ピックアップレビュー（現行キーワード分類の確認用）")
    st.caption(
        "※現行方式では「バグは多いが神ゲー」のようなレビューも全体の voted_up で集計されます。"
        "文単位の埋め込み分類（ロードマップ1）に置き換えると改善します。"
    )
    c1, c2 = st.columns(2)
    limit = c1.selectbox("表示件数（好評・不評それぞれ）", [5, 10, 20], index=0, key="pickup_limit")
    sort_label = c2.radio("並び順", list(_PICKUP_SORTS), horizontal=True, key="pickup_sort")
    sort_col, _ = _PICKUP_SORTS[sort_label]

    tabs = st.tabs([aspect["name"] for aspect in ASPECT_DEFINITIONS])
    for tab, aspect in zip(tabs, ASPECT_DEFINITIONS):
        with tab:
            subset = matched_by_aspect.get(aspect["id"], pd.DataFrame())
            if subset.empty:
                st.write("この項目に一致するレビューはありませんでした。")
                continue

            col_pos, col_neg = st.columns(2)
            for col, positive, title in ((col_pos, True, "👍 好評レビュー"), (col_neg, False, "👎 不評レビュー")):
                with col:
                    st.markdown(f"##### {title}（上位{limit}件・{sort_label}）")
                    side = subset[subset["voted_up"] == positive].sort_values(by=sort_col, ascending=False).head(limit)
                    if side.empty:
                        st.caption("該当なし")
                    for _, r in side.iterrows():
                        with st.container(border=True):
                            posted = to_jst_dates(pd.Series([r["timestamp_created"]])).iloc[0]
                            st.caption(
                                f"投稿日: {posted} ｜ プレイ時間: {r['playtime_forever_hours']}時間 ｜ 参考になった: {r['votes_up']}"
                            )
                            text = r["review"]
                            st.text(text[:300] + (" …" if len(text) > 300 else ""))


if __name__ == "__main__":
    main()
