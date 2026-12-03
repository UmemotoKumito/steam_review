"""複数タイトルの比較ページ.

2〜5本のゲーム（同シリーズの旧作と新作、同ジャンルの競合など）を並べ、
全体好評率・項目別好評率・全体好評率との差を比べる。取得は AppID 単位で並列（最大3本同時）に行う。
"""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

from app_common import (
    JST,
    LANGUAGE_OPTIONS,
    PURCHASE_TYPE,
    REVIEW_FILTER,
    REVIEW_TYPE,
    analyze_reviews_keyword_mode,
    cached_fetch_app_details,
    cached_fetch_reviews,
)
from core.compare import (
    MAX_PARALLEL_TITLES,
    MAX_TITLES,
    MIN_TITLES,
    Outcome,
    TitleAnalysis,
    build_aspect_table,
    build_overview_table,
    comparison_caveats,
    parse_title_inputs,
    run_parallel,
    unique_labels,
)
from core.aggregator import MIN_RELIABLE_MENTIONS
from core.dataset import build_dataset_metadata
from core.export import build_zip, to_csv_bytes
from core.keyword_classifier import ASPECT_DEFINITIONS, CLASSIFIER_NAME
from core.steam_client import SteamAPIError, extract_app_id

st.set_page_config(page_title="タイトル比較 | Steamレビュー分析", page_icon="⚖️", layout="wide")

REQUEST_KEY = "compare_request"
_TITLE_COLORS = ["#2E86C1", "#E67E22", "#27AE60", "#8E44AD", "#C0392B"]


# ---------------------------------------------------------------------------
# 取得と集計（1タイトル分。worker スレッドで実行する）
# ---------------------------------------------------------------------------
def analyze_title(app_id: str, language: str, max_reviews: int, ctx: Any) -> TitleAnalysis:
    """1タイトルのレビューを取得して集計する.

    タイトル内のリクエスト間隔（0.5秒）・リトライ（_request_with_retry）は fetch_reviews のまま維持する。
    取得はメインページと同じ st.cache_data を通すので、取得済みのタイトルはAPIを呼ばない。

    Raises:
        SteamAPIError: 取得に失敗した、またはレビューが0件の場合。
    """
    # worker スレッドから st.cache_data を使うため、実行コンテキストを引き継ぐ
    if ctx is not None:
        add_script_run_ctx(threading.current_thread(), ctx)

    reviews, summary, started_at, finished_at = cached_fetch_reviews(
        app_id=app_id, language=language, max_reviews=max_reviews,
    )
    if not reviews:
        raise SteamAPIError(
            "レビューが見つかりませんでした。AppIDが正しいか、レビュー言語の条件を確認してください。"
        )
    try:
        details = cached_fetch_app_details(app_id=app_id, language=language)
        name = details.get("name") or f"Steam App {app_id}"
    except SteamAPIError:
        name = f"Steam App {app_id}"

    aggregation, _, _ = analyze_reviews_keyword_mode(reviews)
    total = summary.get("total_reviews")
    metadata = build_dataset_metadata(
        app_id=app_id, app_name=name, language=language, max_reviews=max_reviews,
        reviews=reviews,
        total_reviews_on_steam=int(total) if total is not None else None,
        fetch_started_at=started_at, fetch_finished_at=finished_at,
        review_filter=REVIEW_FILTER, review_type=REVIEW_TYPE, purchase_type=PURCHASE_TYPE,
        classifier=CLASSIFIER_NAME, aspect_definitions=ASPECT_DEFINITIONS,
    )
    return TitleAnalysis(
        app_id=app_id, name=name, language=language, aggregation=aggregation,
        reviews=reviews, total_reviews_on_steam=metadata.total_reviews_on_steam, metadata=metadata,
    )


def run_comparison(app_ids: List[str], language: str, max_reviews: int) -> List[Outcome]:
    """各タイトルを並列（最大 MAX_PARALLEL_TITLES 本同時）に取得・集計する。進捗を表示する."""
    ctx = get_script_run_ctx()
    with st.status(
        f"{len(app_ids)} タイトルを取得・分析中（最大 {MAX_PARALLEL_TITLES} タイトル同時。取得済みならすぐ終わります）...",
        expanded=True,
    ) as status:
        def on_done(outcome: Outcome) -> None:
            if outcome.ok:
                st.write(f"✅ {outcome.value.name}（{outcome.item}）: {outcome.value.fetched_count:,} 件")
            else:
                st.write(f"⚠️ AppID {outcome.item}: 失敗しました")

        outcomes = run_parallel(
            app_ids, lambda aid: analyze_title(aid, language, max_reviews, ctx), on_done=on_done,
        )
        ok = sum(o.ok for o in outcomes)
        status.update(label=f"取得完了: {ok} / {len(app_ids)} タイトル", state="complete", expanded=False)
    return outcomes


# ---------------------------------------------------------------------------
# グラフ
# ---------------------------------------------------------------------------
def build_grouped_rate_chart(titles: List[TitleAnalysis]) -> go.Figure:
    """項目別好評率のグループ棒グラフ（95%信頼区間つき。参考値の棒は薄くする）."""
    fig = go.Figure()
    names = [a["name"] for a in ASPECT_DEFINITIONS]
    for i, (label, t) in enumerate(zip(unique_labels(titles), titles)):
        s = t.aggregation.summary.set_index("id").reindex([a["id"] for a in ASPECT_DEFINITIONS])
        rate = s["positive_rate"].astype(float)
        fig.add_trace(go.Bar(
            name=f"{label}（全体 {t.aggregation.overall_positive_rate:.1f}%）",
            x=names,
            y=rate,
            marker=dict(
                color=_TITLE_COLORS[i % len(_TITLE_COLORS)],
                opacity=[0.35 if ref else 1.0 for ref in s["is_reference"]],
            ),
            error_y=dict(
                type="data", symmetric=False,
                array=(s["ci_upper"].astype(float) - rate).tolist(),
                arrayminus=(rate - s["ci_lower"].astype(float)).tolist(),
                color="#555555", thickness=1.2, width=4,
            ),
            customdata=s[["ci_lower", "ci_upper", "total"]].to_numpy(),
            hovertemplate=(
                f"{label}<br>%{{x}}<br>好評率: %{{y:.1f}}%"
                "<br>95%信頼区間: %{customdata[0]:.1f}〜%{customdata[1]:.1f}%"
                "<br>言及数: %{customdata[2]:,}件<extra></extra>"
            ),
        ))
    fig.update_layout(
        title="項目別好評率の比較（95%信頼区間）",
        barmode="group",
        yaxis=dict(title="好評率 (%)", range=[0, 105], ticksuffix="%"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=80, b=20),
        height=440,
    )
    return fig


def build_diff_heatmap(aspect_table: pd.DataFrame, labels: List[str]) -> go.Figure:
    """タイトル×項目の「全体好評率との差」のヒートマップ（青=そのタイトルの中で相対的に好評、赤=不評）."""
    ids = [a["id"] for a in ASPECT_DEFINITIONS]
    pivot = aspect_table.pivot(index="title", columns="id", values="diff_from_overall").reindex(index=labels, columns=ids)
    totals = aspect_table.pivot(index="title", columns="id", values="total").reindex(index=labels, columns=ids)
    refs = aspect_table.pivot(index="title", columns="id", values="is_reference").reindex(index=labels, columns=ids)
    z = pivot.astype(float).to_numpy()
    text = [
        [("—" if pd.isna(v) else f"{v:+.1f}pt") + ("※" if bool(r) else "") + f"<br>n={int(n)}"
         for v, n, r in zip(zr, nr, rr)]
        for zr, nr, rr in zip(z, totals.fillna(0).to_numpy(), refs.fillna(True).to_numpy())
    ]
    bound = max(10.0, float(pd.Series(z.ravel()).abs().max(skipna=True) or 0))
    fig = go.Figure(go.Heatmap(
        z=z, x=[a["name"] for a in ASPECT_DEFINITIONS], y=labels, text=text, texttemplate="%{text}",
        colorscale="RdBu", zmid=0, zmin=-bound, zmax=bound, colorbar=dict(title="差 (pt)"),
        hovertemplate="%{y}<br>%{x}<br>全体好評率との差: %{z:+.1f}pt<extra></extra>",
    ))
    fig.update_layout(
        title="項目別「全体好評率との差」（タイトル × 項目）",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=20, r=20, t=60, b=20),
        height=140 + 70 * len(labels),
    )
    return fig


# ---------------------------------------------------------------------------
# 表示
# ---------------------------------------------------------------------------
def render_results(titles: List[TitleAnalysis], language: str) -> None:
    """比較表・グラフ・注意書き・書き出しを表示する."""
    overview = build_overview_table(titles)
    aspects = build_aspect_table(titles)
    labels = unique_labels(titles)

    st.subheader("📋 全体の比較")
    st.dataframe(
        pd.DataFrame({
            "タイトル": overview["title"],
            "AppID": overview["app_id"],
            "取得件数": overview["fetched_count"],
            "Steam上の総数（同じ言語）": overview["total_reviews_on_steam"],
            "全体好評率 (%)": overview["positive_rate"],
            "95%信頼区間": [
                f"{lo:.1f}〜{hi:.1f}" if pd.notna(lo) else "—"
                for lo, hi in zip(overview["ci_lower"], overview["ci_upper"])
            ],
            "取得期間（投稿日, JST）": [
                f"{a} 〜 {b}" if a else "—" for a, b in zip(overview["oldest_date"], overview["newest_date"])
            ],
            "期間の日数": overview["period_days"],
        }),
        width="stretch", hide_index=True,
    )
    notes = comparison_caveats(overview)
    notes.append(
        "どのタイトルも同じキーワード方式で分類しています。キーワードの当たりやすさはタイトルの用語によって違うため、"
        "項目の言及数そのものより、好評率と「全体好評率との差」で比べてください。"
    )
    st.warning("**比較するときの注意**\n\n" + "\n".join(f"- {n}" for n in notes))

    st.plotly_chart(build_grouped_rate_chart(titles), width="stretch")
    st.caption(f"薄い色の棒は言及数が {MIN_RELIABLE_MENTIONS} 件未満の参考値です。エラーバーは95%信頼区間です。")
    st.plotly_chart(build_diff_heatmap(aspects, labels), width="stretch")
    st.caption(
        "各タイトルの中で、項目の好評率がそのタイトル全体の好評率より高い（青）か低い（赤）かを示します。"
        "全体好評率の水準が違うタイトル同士でも、「何が評価を下げているか」を比べられます。"
        f"※は言及数 {MIN_RELIABLE_MENTIONS} 件未満の参考値です。"
    )

    render_downloads(titles, overview, aspects, language)


def render_downloads(
    titles: List[TitleAnalysis], overview: pd.DataFrame, aspects: pd.DataFrame, language: str,
) -> None:
    """比較結果のCSVと、メタデータ込みのZIPを書き出す（P1-2 の書き出し関数を再利用）."""
    st.markdown("##### 📥 比較結果のダウンロード")
    stamp = datetime.now(JST).strftime("%Y%m%d-%H%M%S")
    base = f"compare_{'-'.join(t.app_id for t in titles)}_{language}_{stamp}"
    overview_csv = to_csv_bytes(overview)
    aspects_csv = to_csv_bytes(aspects)
    members = [(f"{base}/{base}_overview.csv", overview_csv), (f"{base}/{base}_aspects.csv", aspects_csv)]
    members += [
        (f"{base}/metadata/{t.app_id}_{language}_metadata.json", t.metadata.to_json().encode("utf-8"))
        for t in titles if t.metadata is not None
    ]
    c1, c2, c3 = st.columns(3)
    c1.download_button("📦 一式（ZIP・メタデータ付き）", data=build_zip(members), file_name=f"{base}.zip",
                       mime="application/zip", type="primary", on_click="ignore", width="stretch",
                       key="compare_download_zip")
    c2.download_button("全体の比較（CSV）", data=overview_csv, file_name=f"{base}_overview.csv",
                       mime="text/csv", on_click="ignore", width="stretch", key="compare_download_overview")
    c3.download_button("項目別の比較（CSV）", data=aspects_csv, file_name=f"{base}_aspects.csv",
                       mime="text/csv", on_click="ignore", width="stretch", key="compare_download_aspects")
    st.caption("ZIP には、タイトルごとの取得日時・取得条件・分類方式（メタデータJSON）も入ります。")


def main() -> None:
    st.title("⚖️ タイトル比較")
    st.caption(
        "2〜5本のゲームを並べて、全体好評率と項目別の評価を比べます"
        "（例: 同シリーズの旧作と新作、同ジャンルの競合タイトル）。"
    )

    with st.form("compare_form"):
        text = st.text_area(
            f"SteamストアページのURL または AppID（1行に1本、{MIN_TITLES}〜{MAX_TITLES}本）",
            value="https://store.steampowered.com/app/2246340/\nhttps://store.steampowered.com/app/582010/",
            height=140, key="compare_input",
        )
        c1, c2 = st.columns(2)
        language_label = c1.selectbox("レビュー言語", list(LANGUAGE_OPTIONS), index=0, key="compare_language")
        max_reviews = c2.number_input("1タイトルあたりの取得上限", min_value=100, max_value=2000,
                                      value=1500, step=100, key="compare_max_reviews")
        submitted = st.form_submit_button("比較する", type="primary")

    if submitted:
        app_ids, invalid, duplicates = parse_title_inputs(text, extract_app_id)
        for raw in invalid:
            st.warning(f"「{raw}」からAppIDを読み取れなかったため、除外しました。")
        if duplicates:
            st.info(f"重複していたAppID（{', '.join(duplicates)}）は1本にまとめました。")
        if len(app_ids) < MIN_TITLES:
            st.error(f"比較するには、読み取れるURL/AppIDを{MIN_TITLES}本以上入力してください。")
            return
        if len(app_ids) > MAX_TITLES:
            st.error(
                f"比較できるのは{MAX_TITLES}本までです（{len(app_ids)}本入力されています）。"
                f"{MAX_TITLES}本以下に減らしてから「比較する」を押してください。"
            )
            return
        st.session_state[REQUEST_KEY] = (tuple(app_ids), LANGUAGE_OPTIONS[language_label], int(max_reviews))

    request = st.session_state.get(REQUEST_KEY)
    if not request:
        st.info("比較したいゲームのURLまたはAppIDを入力して「比較する」を押してください。")
        return

    app_ids, language, max_reviews = request
    outcomes = run_comparison(list(app_ids), language, max_reviews)
    for o in outcomes:
        if not o.ok:
            st.warning(
                f"AppID {o.item} は取得できなかったため、比較から除外しました: {o.error}\n\n"
                "AppIDが正しいか確認し、時間をおいて再度お試しください。"
            )
    titles = [o.value for o in outcomes if o.ok]
    if not titles:
        st.error("どのタイトルも取得できませんでした。AppIDと言語の条件を確認してください。")
        return
    if len(titles) < MIN_TITLES:
        st.info("取得できたタイトルが1本だけのため、比較ではなくそのタイトルの結果だけを表示します。")
    render_results(titles, language)


main()
