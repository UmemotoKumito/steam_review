"""正解ラベル付けページ.

取得済みのレビューから文を層化ランダム抽出し、1件ずつ正解の項目と極性を付ける。
バイアス防止のため、分類器の予測（抽出に使った層）とレビュー全体の評価（おすすめ/おすすめしない）は表示しない。
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from app_common import (
    JST,
    LABELS_KEY,
    LANGUAGE_OPTIONS,
    POLARITY_JA,
    aspect_name,
    cached_fetch_reviews,
    get_last_analysis,
)
from core.annotation import (
    POLARITY_LABELS,
    build_sentence_pool,
    decode_aspects,
    empty_labels,
    labels_to_csv_bytes,
    make_label_record,
    merge_labels,
    read_labels_csv,
    stratified_sample,
    validate_annotator_id,
)
from core.keyword_classifier import ASPECT_IDS, match_aspects
from core.steam_client import SteamAPIError, extract_app_id

st.set_page_config(page_title="ラベル付け | Steamレビュー分析", page_icon="🏷️", layout="wide")

SAMPLE_KEY = "annotation_sample"
POSITION_KEY = "annotation_position"
FLASH_KEY = "annotation_flash"
# ローカル実行時の自動保存先（Streamlit Cloud ではサーバー再起動で消えるので、CSVのダウンロードで保存する）。
# 環境変数 STEAM_REVIEW_ANNOTATION_DIR で変更できる（テストでは一時ディレクトリにする）
ANNOTATION_DIR = Path(
    os.environ.get("STEAM_REVIEW_ANNOTATION_DIR")
    or Path(__file__).resolve().parent.parent / "annotations"
)

_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|>~<])")


def _escape_markdown(text: str) -> str:
    """レビュー本文を Markdown として解釈させないようにエスケープする."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


def _labels() -> pd.DataFrame:
    if LABELS_KEY not in st.session_state:
        st.session_state[LABELS_KEY] = empty_labels()
    return st.session_state[LABELS_KEY]


def _autosave_path(annotator: str) -> Path:
    return ANNOTATION_DIR / f"labels_{annotator}.csv"


def _autosave(annotator: str) -> None:
    """その担当者のラベルをローカルに保存する（失敗しても作業は止めない）."""
    labels = _labels()
    mine = labels[labels["annotator_id"] == annotator]
    try:
        ANNOTATION_DIR.mkdir(exist_ok=True)
        _autosave_path(annotator).write_bytes(labels_to_csv_bytes(mine))
    except OSError:
        pass


def _restore_autosave(annotator: str) -> None:
    """前回ローカルに自動保存したラベルがあれば、初回だけ読み込む."""
    flag = f"annotation_restored_{annotator}"
    if st.session_state.get(flag):
        return
    st.session_state[flag] = True
    path = _autosave_path(annotator)
    if not path.exists():
        return
    try:
        saved = read_labels_csv(path.read_bytes())
    except (OSError, ValueError):
        return
    st.session_state[LABELS_KEY] = merge_labels([_labels(), saved])
    st.session_state[FLASH_KEY] = f"前回自動保存したラベル（{len(saved)}件）を読み込みました。"


# ---------------------------------------------------------------------------
# ① 抽出
# ---------------------------------------------------------------------------
def render_sampling_form() -> None:
    """ラベル付けする文を抽出するフォーム."""
    last = get_last_analysis() or {}
    default_lang = last.get("language", "japanese")
    lang_labels = list(LANGUAGE_OPTIONS)
    lang_index = next((i for i, k in enumerate(lang_labels) if LANGUAGE_OPTIONS[k] == default_lang), 0)

    with st.form("annotation_sample_form"):
        st.markdown("**① ラベル付けする文を抽出する**")
        c1, c2, c3 = st.columns([3, 2, 1])
        target = c1.text_input(
            "SteamストアページのURL または AppID",
            value=last.get("app_id", ""),
            key="annotation_target",
            help="メインページで分析したゲームが既定値になります（取得済みならAPIを再度呼びません）。",
        )
        language_label = c2.selectbox("レビュー言語", lang_labels, index=lang_index, key="annotation_language")
        max_reviews = c3.number_input(
            "取得上限", min_value=100, max_value=2000, step=100,
            value=int(last.get("max_reviews", 1500)), key="annotation_max_reviews",
        )
        c4, c5 = st.columns(2)
        n_per_stratum = c4.number_input(
            "各層から抽出する件数", min_value=1, max_value=50, value=3, key="annotation_n_per_stratum",
            help="分類器が付けた項目ごと（6項目）と「該当なし」から、それぞれこの件数ずつ抽出します。",
        )
        seed = c5.number_input(
            "乱数シード", min_value=0, max_value=2**31 - 1, value=42, key="annotation_seed",
            help="同じデータ・同じシード・同じ件数なら、同じ文が同じ順で抽出されます。",
        )
        submitted = st.form_submit_button("抽出する", type="primary")

    if not submitted:
        return
    app_id = extract_app_id(target)
    if not app_id:
        st.error("AppIDを読み取れませんでした。URL（.../app/数字/...）または数字のみのAppIDを入力してください。")
        return
    language = LANGUAGE_OPTIONS[language_label]
    try:
        with st.spinner("レビューを読み込んでいます（取得済みならすぐ終わります）..."):
            reviews, _, _, _ = cached_fetch_reviews(app_id=app_id, language=language, max_reviews=int(max_reviews))
    except SteamAPIError as exc:
        st.error(
            f"レビューの取得に失敗しました: {exc}\n\n"
            "時間をおいて再度お試しください。続く場合は「取得上限」を減らしてください。"
        )
        return

    pool = build_sentence_pool(reviews, app_id, language)
    sample = stratified_sample(pool, match_aspects, ASPECT_IDS, int(n_per_stratum), int(seed))
    if sample.empty:
        st.warning("ラベル付けできる文がありませんでした。言語や取得上限を変えてお試しください。")
        return
    st.session_state[SAMPLE_KEY] = sample
    st.session_state[POSITION_KEY] = 0
    st.session_state[FLASH_KEY] = (
        f"{len(reviews):,} 件のレビュー（{len(pool):,} 文）から {len(sample)} 文を抽出しました。"
    )
    st.rerun()


# ---------------------------------------------------------------------------
# ② ラベル付け
# ---------------------------------------------------------------------------
def _existing_label(annotator: str, sample_id: str) -> Optional[Dict[str, Any]]:
    labels = _labels()
    hit = labels[(labels["annotator_id"] == annotator) & (labels["sample_id"] == sample_id)]
    return None if hit.empty else hit.iloc[-1].to_dict()


def render_labeling(annotator: str) -> None:
    """抽出した文を1件ずつ表示し、正解ラベルを付けるフォーム."""
    sample: pd.DataFrame = st.session_state[SAMPLE_KEY]
    total = len(sample)
    pos = min(max(int(st.session_state.get(POSITION_KEY, 0)), 0), total - 1)
    item = sample.iloc[pos].to_dict()
    sample_id = str(item["sample_id"])

    labels = _labels()
    done_ids = set(labels.loc[labels["annotator_id"] == annotator, "sample_id"]) & set(sample["sample_id"])
    st.progress(len(done_ids) / total, text=f"ラベル付け済み {len(done_ids)} / {total} 件（{pos + 1} 件目を表示中）")
    if len(done_ids) == total:
        st.success("抽出したすべての文にラベルを付けました。下の「ラベルデータ」からCSVを保存してください。")

    with st.container(border=True):
        st.caption(f"文ID: {sample_id}" + ("　✅ ラベル付け済み" if sample_id in done_ids else ""))
        st.markdown(f"#### {_escape_markdown(str(item['sentence']))}")
        with st.expander("文脈（レビュー全文）を見る"):
            st.text(item.get("review_text", ""))

    existing = _existing_label(annotator, sample_id)
    default_aspects = sorted(decode_aspects(existing["aspects"])) if existing else []
    default_none = bool(existing) and not default_aspects
    default_polarity = list(POLARITY_LABELS).index(existing["polarity"]) if existing else None

    with st.form(f"label_form_{sample_id}"):
        aspects = st.multiselect(
            "この文が述べている評価項目（複数選択可）",
            options=ASPECT_IDS,
            default=default_aspects,
            format_func=aspect_name,
            key=f"label_aspects_{sample_id}",
        )
        is_none = st.checkbox(
            "該当なし（どの評価項目にも当てはまらない）", value=default_none, key=f"label_none_{sample_id}",
        )
        polarity = st.radio(
            "この文の極性",
            options=list(POLARITY_LABELS),
            index=default_polarity,
            format_func=POLARITY_JA.get,
            horizontal=True,
            key=f"label_polarity_{sample_id}",
            help="文そのものの評価を選びます（レビュー全体のおすすめ/おすすめしないではありません）。",
        )
        saved = st.form_submit_button("保存して次へ", type="primary")

    if saved:
        try:
            record = make_label_record(item, annotator, aspects, is_none, polarity, ASPECT_IDS)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state[LABELS_KEY] = merge_labels([labels, pd.DataFrame([record])])
            _autosave(annotator)
            st.session_state[POSITION_KEY] = min(pos + 1, total - 1)
            st.session_state[FLASH_KEY] = f"文ID {sample_id} のラベルを保存しました。"
            st.rerun()

    c_prev, c_next, c_todo = st.columns(3)
    if c_prev.button("← 前へ", disabled=pos == 0, width="stretch", key="annotation_prev"):
        st.session_state[POSITION_KEY] = pos - 1
        st.rerun()
    if c_next.button("次へ（スキップ） →", disabled=pos >= total - 1, width="stretch", key="annotation_next"):
        st.session_state[POSITION_KEY] = pos + 1
        st.rerun()
    remaining = [i for i, sid in enumerate(sample["sample_id"]) if sid not in done_ids]
    if c_todo.button("未ラベルの文へ", disabled=not remaining, width="stretch", key="annotation_todo"):
        st.session_state[POSITION_KEY] = remaining[0]
        st.rerun()


# ---------------------------------------------------------------------------
# ③ ラベルデータ（保存・統合）
# ---------------------------------------------------------------------------
def render_label_data() -> None:
    """ラベルのダウンロード・アップロード（複数人分の統合）と一覧."""
    st.markdown("**③ ラベルデータ（保存・複数人分の統合）**")
    uploads = st.file_uploader(
        "他の担当者のラベルCSVを読み込んで統合する（複数可）",
        type=["csv"], accept_multiple_files=True, key="annotation_uploads",
    )
    merged_files = st.session_state.setdefault("annotation_merged_files", set())
    for upload in uploads or []:
        file_key = (upload.name, upload.size)
        if file_key in merged_files:
            continue
        try:
            incoming = read_labels_csv(upload.getvalue())
        except ValueError as exc:
            st.error(
                f"{upload.name} を読み込めませんでした: {exc}\n\n"
                "このページの「ラベルCSVをダウンロード」で保存したCSVか確認してください（Excelで列を変更していないか）。"
            )
            continue
        st.session_state[LABELS_KEY] = merge_labels([_labels(), incoming])
        merged_files.add(file_key)
        st.success(f"{upload.name} から {len(incoming)} 件のラベルを統合しました。")

    labels = _labels()
    m1, m2, m3 = st.columns(3)
    m1.metric("ラベル件数", f"{len(labels):,} 件")
    m2.metric("文の数", f"{labels['sample_id'].nunique():,} 文")
    m3.metric("担当者数", f"{labels['annotator_id'].nunique():,} 人")

    if labels.empty:
        st.caption("まだラベルがありません。")
        return

    app_id = labels["app_id"].iloc[0]
    language = labels["language"].iloc[0]
    stamp = datetime.now(JST).strftime("%Y%m%d-%H%M")
    st.download_button(
        "📥 ラベルCSVをダウンロード",
        data=labels_to_csv_bytes(labels),
        file_name=f"labels_{app_id}_{language}_{stamp}.csv",
        mime="text/csv",
        on_click="ignore",
        key="annotation_download",
    )
    st.caption(
        f"ローカルで実行している場合は `{ANNOTATION_DIR.name}/labels_<担当者ID>.csv` にも自動保存されます。"
        "Streamlit Cloud ではサーバーの再起動で消えるため、必ずCSVをダウンロードしてください。"
    )
    view = pd.DataFrame({
        "文ID": labels["sample_id"],
        "担当者": labels["annotator_id"],
        "文": labels["sentence"],
        "項目": labels["aspects"].map(lambda v: "、".join(aspect_name(a) for a in sorted(decode_aspects(v))) or "該当なし"),
        "極性": labels["polarity"].map(POLARITY_JA),
        "ラベル付け日時(UTC)": labels["labeled_at"],
    })
    with st.expander(f"ラベルの一覧（{len(labels)}件）"):
        st.dataframe(view, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# ページ本体
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("🏷️ 正解ラベル付け")
    st.caption(
        "分類器の精度を測るため、抽出した文に人手で正解の評価項目と極性を付けます。"
        "付けたラベルは「evaluate」ページで分類器の予測と比較します。"
    )
    with st.expander("📝 ラベル付けのルール", expanded=False):
        st.markdown(
            "- **1文ずつ、その文が何について述べているか**を選びます。複数の項目に触れていれば複数選びます。\n"
            "- どの項目にも当てはまらない文（感想だけ・挨拶など）は「該当なし」を選びます。\n"
            "- 極性は**その文自体の評価**です。「バグは多いが神ゲー」の「バグは多い」は、レビュー全体がおすすめでも「不評」です。\n"
            "- 評価を含まない文（事実の説明など）は「中立」を選びます。\n"
            "- 偏りを防ぐため、分類器の予測やレビュー全体のおすすめ/おすすめしないは表示しません。\n"
            "- 担当者IDは**仮名**（例: A01）にしてください。氏名やメールアドレスは使わないでください。"
        )

    flash = st.session_state.pop(FLASH_KEY, None)
    if flash:
        st.success(flash)

    raw_id = st.text_input("担当者ID（仮名）", key="annotator_id", placeholder="例: A01")
    annotator: Optional[str] = None
    if raw_id.strip():
        try:
            annotator = validate_annotator_id(raw_id)
        except ValueError as exc:
            st.warning(str(exc))
    if annotator:
        _restore_autosave(annotator)

    render_sampling_form()

    st.divider()
    if SAMPLE_KEY not in st.session_state:
        st.info("上のフォームで文を抽出すると、ここでラベル付けを始められます。")
    elif not annotator:
        st.info("担当者ID（仮名）を入力すると、ラベル付けを始められます。")
    else:
        render_labeling(annotator)

    st.divider()
    render_label_data()


main()
