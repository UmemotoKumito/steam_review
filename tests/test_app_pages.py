"""ラベル付けページ・評価ページのテスト（Streamlit AppTest で実際にスクリプトを実行）.

フェイクの Steam API（call_counts フィクスチャ）は tests/conftest.py にある。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app_common import LABELS_KEY
from core.annotation import labels_to_csv_bytes, make_label_record, read_labels_csv
from core.keyword_classifier import ASPECT_IDS

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def annotation_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """自動保存先を一時ディレクトリにする（リポジトリ内に書かない）."""
    monkeypatch.setenv("STEAM_REVIEW_ANNOTATION_DIR", str(tmp_path))
    return tmp_path


def _annotate_page() -> AppTest:
    at = AppTest.from_file(str(ROOT / "pages" / "annotate.py"), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _start_sampling(at: AppTest, annotator: str = "A01") -> AppTest:
    at.text_input(key="annotator_id").input(annotator)
    at.text_input(key="annotation_target").input("2246340")
    next(b for b in at.button if b.label == "抽出する").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _all_text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [e.label for e in at.expander]
    return "\n".join(str(p) for p in parts)


# ---------------------------------------------------------------------------
# ラベル付けページ
# ---------------------------------------------------------------------------
def test_annotate_samples_and_hides_predictions(call_counts: Dict[str, int], annotation_dir: Path) -> None:
    at = _start_sampling(_annotate_page())
    sample: pd.DataFrame = at.session_state["annotation_sample"]
    assert len(sample) > 0
    item = sample.iloc[0]
    text = _all_text(at)
    # 1件目の文が表示されている
    assert any(str(item["sentence"])[:10] in m.value.replace("\\", "") for m in at.markdown)
    # 分類器の予測（抽出の層）を表示しない
    assert "stratum" not in text and "層:" not in text
    card_caption = next(c.value for c in at.caption if c.value.startswith("文ID"))
    assert str(item["stratum"]) not in card_caption
    # 同じ設定なら同じ抽出（再現性）
    first_ids = sample["sample_id"].tolist()
    at2 = _start_sampling(_annotate_page())
    assert at2.session_state["annotation_sample"]["sample_id"].tolist() == first_ids


def test_annotate_save_label_and_autosave(call_counts: Dict[str, int], annotation_dir: Path) -> None:
    at = _start_sampling(_annotate_page())
    sid = at.session_state["annotation_sample"].iloc[0]["sample_id"]
    at.multiselect(key=f"label_aspects_{sid}").set_value(["gameplay"])
    at.radio(key=f"label_polarity_{sid}").set_value("positive")
    next(b for b in at.button if b.label == "保存して次へ").click()
    at.run()
    assert not at.exception

    labels: pd.DataFrame = at.session_state[LABELS_KEY]
    assert len(labels) == 1
    row = labels.iloc[0]
    assert (row["sample_id"], row["annotator_id"], row["aspects"], row["polarity"]) == (sid, "A01", "gameplay", "positive")
    assert at.session_state["annotation_position"] == 1
    # ローカル自動保存（一時ディレクトリ）
    saved = read_labels_csv((annotation_dir / "labels_A01.csv").read_bytes())
    assert saved["sample_id"].tolist() == [sid]
    # ダウンロードボタン（再実行しない設定）
    buttons = at.get("download_button")
    assert len(buttons) == 1 and buttons[0].proto.ignore_rerun


def test_annotate_rejects_incomplete_label(call_counts: Dict[str, int], annotation_dir: Path) -> None:
    at = _start_sampling(_annotate_page())
    next(b for b in at.button if b.label == "保存して次へ").click()   # 何も選ばずに保存
    at.run()
    assert any("項目を1つ以上選ぶか" in e.value for e in at.error)
    assert at.session_state[LABELS_KEY].empty


def test_annotate_rejects_personal_annotator_id(call_counts: Dict[str, int], annotation_dir: Path) -> None:
    at = _annotate_page()
    at.text_input(key="annotator_id").input("taro@example.com")
    at.run()
    assert any("仮名" in w.value for w in at.warning)


# ---------------------------------------------------------------------------
# 評価ページ
# ---------------------------------------------------------------------------
def _labels_for_evaluation() -> pd.DataFrame:
    """2人分のダミーラベル（κ も表示されるよう同じ文に付ける）."""
    items = [
        ("1-0", "fpsが低くてクラッシュする", True),
        ("1-1", "でも神ゲー", True),
        ("2-0", "ストーリーが最高", False),
        ("3-0", "友達と遊んだ", True),
    ]
    gold = {"1-0": (["performance"], "negative"), "1-1": (["gameplay"], "positive"),
            "2-0": (["story"], "positive"), "3-0": ([], "neutral")}
    rows = []
    stamp = datetime(2026, 11, 26, 7, 0, tzinfo=timezone.utc)
    for annotator in ("A01", "B02"):
        for sid, sentence, up in items:
            aspects, polarity = gold[sid]
            if annotator == "B02" and sid == "2-0":
                polarity = "neutral"     # 1件だけ意見が割れる
            item = {"sample_id": sid, "app_id": "2246340", "language": "japanese",
                    "recommendationid": sid.split("-")[0], "sentence_index": int(sid.split("-")[1]),
                    "sentence": sentence, "review_voted_up": up, "sample_seed": 42, "n_per_stratum": 3}
            rows.append(make_label_record(item, annotator, aspects, not aspects, polarity, ASPECT_IDS, stamp))
    return pd.DataFrame(rows)


def test_evaluate_page_shows_metrics(call_counts: Dict[str, int]) -> None:
    at = AppTest.from_file(str(ROOT / "pages" / "evaluate.py"), default_timeout=60)
    at.session_state[LABELS_KEY] = _labels_for_evaluation()
    at.run()
    assert not at.exception, [e.value for e in at.exception]

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["文の数"] == "4 文" and metrics["担当者数"] == "2 人"

    frames = [d.value for d in at.dataframe]
    comparison = next(f for f in frames if "マクロF1 (%)" in f.columns)
    assert comparison["分類器"].tolist() == ["キーワード方式 (keyword-v0)"]
    agreement = next(f for f in frames if "極性の κ" in f.columns)
    assert agreement["共通の文数"].tolist() == [4]
    assert agreement["極性の一致率 (%)"].tolist() == [75.0]

    heatmaps = [json.loads(c.proto.spec) for c in at.get("plotly_chart")]
    assert heatmaps and heatmaps[0]["data"][0]["type"] == "heatmap"
    assert len(at.get("download_button")) == 4   # 一致率・指標・混同行列・誤分類


def test_evaluate_page_without_labels() -> None:
    at = AppTest.from_file(str(ROOT / "pages" / "evaluate.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert any("正解ラベルがありません" in i.value for i in at.info)


def test_labels_csv_contains_no_personal_or_prediction_columns() -> None:
    data = labels_to_csv_bytes(_labels_for_evaluation()).decode("utf-8-sig")
    columns = data.splitlines()[0].split(",")
    assert not any("steamid" in c for c in columns)
    # 抽出に使った層（=分類器の予測）の列を持たない（n_per_stratum は抽出件数の設定値）
    assert "stratum" not in columns and "stratum_size" not in columns
