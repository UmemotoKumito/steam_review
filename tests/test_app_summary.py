"""メインページのAI要約エリアのテスト（Gemini はモック。Streamlit AppTest で実際にスクリプトを実行）.

フェイクの Steam API（call_counts フィクスチャ）は tests/conftest.py にある。
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List

import pytest
from streamlit.testing.v1 import AppTest

from core import summarizer
from tests.conftest import ROOT_DIR


@pytest.fixture(autouse=True)
def no_gemini_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """開発者の環境変数 GEMINI_API_KEY がテストに影響しないようにする."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def _ids_by_aspect(request_input: str) -> Dict[str, List[str]]:
    """プロンプトから、項目ごとの入力レビューIDを取り出す（モックの応答を作るため）."""
    ids: Dict[str, List[str]] = {}
    current = None
    for line in request_input.splitlines():
        m = re.match(r"## 評価項目: (\w+)", line)
        if m:
            current = m.group(1)
            ids[current] = []
            continue
        m = re.match(r"\[(\w+)\]", line)
        if m and current:
            ids[current].append(m.group(1))
    return ids


@pytest.fixture
def fake_gemini(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    """make_gemini_generate_fn を差し替える。mode で応答を切り替え、呼び出し回数を数える."""
    state: Dict[str, Any] = {"calls": 0, "mode": "ok", "keys": []}

    def factory(api_key: str, timeout_sec: float = 60.0) -> Callable[[Dict[str, Any]], str]:
        state["keys"].append(api_key)

        def generate(request: Dict[str, Any]) -> str:
            state["calls"] += 1
            state["request"] = request
            if state["mode"] == "rate_limit":
                err = Exception("too many requests")
                err.status_code = 429  # type: ignore[attr-defined]
                raise err
            if state["mode"] == "invalid_json":
                return "not json"
            aspects = []
            for aid, ids in _ids_by_aspect(request["input"]).items():
                good = [{"text": f"{aid} の良い点", "evidence_ids": ids[:1]}] if ids else []
                bad = [{"text": f"{aid} の存在しないID", "evidence_ids": ["no-such-id"]}]
                aspects.append({"aspect_id": aid, "good_points": good, "bad_points": bad})
            return json.dumps({"aspects": aspects}, ensure_ascii=False)

        return generate

    monkeypatch.setattr(summarizer, "make_gemini_generate_fn", factory)
    return state


def _run(secrets: Dict[str, str] | None = None) -> AppTest:
    at = AppTest.from_file(str(ROOT_DIR / "app_live.py"), default_timeout=60)
    at.session_state["active_target"] = "2246340"
    for k, v in (secrets or {}).items():
        at.secrets[k] = v
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _click_generate(at: AppTest) -> None:
    next(b for b in at.button if b.label == "✨ AI要約を生成").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_without_api_key_app_still_works(call_counts: Dict[str, int], fake_gemini: Dict[str, Any]) -> None:
    at = _run()
    assert any("APIキーが必要です" in i.value for i in at.info)
    assert not any(b.label == "✨ AI要約を生成" for b in at.button)
    # グラフ・集計・ダウンロードはそのまま
    assert len(at.get("plotly_chart")) >= 3
    assert len(at.get("download_button")) == 4
    assert any("AIによる要約で、誤りを含む可能性があります" in c.value for c in at.caption)
    # 代表レビューの選定は必要になるまで行わない（トグルをオンにすると一覧が出る）
    assert not any(e.label.startswith("要約に使う代表レビュー") for e in at.expander)
    at.toggle(key="summary_show_representatives").set_value(True)
    at.run()
    assert not at.exception
    assert any(e.label.startswith("要約に使う代表レビュー") for e in at.expander)
    assert any(c.value.startswith("1回のリクエスト") for c in at.caption)
    assert fake_gemini["calls"] == 0


def test_generate_summary_with_evidence(call_counts: Dict[str, int], fake_gemini: Dict[str, Any]) -> None:
    at = _run({"GEMINI_API_KEY": "test-key"})
    assert fake_gemini["calls"] == 0                       # ボタンを押すまで呼ばない
    _click_generate(at)
    assert fake_gemini["calls"] == 1 and fake_gemini["keys"] == ["test-key"]
    assert fake_gemini["request"]["store"] is False

    labels = [e.label for e in at.expander]
    good = [l for l in labels if l.startswith("👍") and "の良い点" in l]
    assert good, labels
    # 入力にないIDを根拠にした悪い点は表示しない
    assert not any("存在しないID" in l for l in labels)
    assert any("表示していません" in c.value for c in at.caption)
    # 根拠レビューの本文（st.text）が表示される
    assert any(c.value.startswith("レビューID ") for c in at.caption)
    assert len(at.text) > 0


def test_summary_is_not_regenerated_for_same_dataset(call_counts: Dict[str, int], fake_gemini: Dict[str, Any]) -> None:
    at = _run({"GEMINI_API_KEY": "test-key"})
    _click_generate(at)
    at.run()
    _click_generate(at)
    assert fake_gemini["calls"] == 1
    # 別のセッション（新しいAppTest）でも、生成済みなら自動で表示し、APIは呼ばない
    at2 = _run({"GEMINI_API_KEY": "test-key"})
    assert any(e.label.startswith("👍") for e in at2.expander)
    assert fake_gemini["calls"] == 1


@pytest.mark.parametrize(("mode", "message"), [
    ("rate_limit", "レート制限"),
    ("invalid_json", "JSONとして読めませんでした"),
])
def test_summary_errors_show_warning_only(
    call_counts: Dict[str, int], fake_gemini: Dict[str, Any], mode: str, message: str,
) -> None:
    fake_gemini["mode"] = mode
    at = _run({"GEMINI_API_KEY": "test-key"})
    _click_generate(at)
    assert any(message in w.value for w in at.warning)
    assert len(at.get("plotly_chart")) >= 3                # グラフはそのまま
    # 失敗はキャッシュしないので、再度押すと呼び直す
    fake_gemini["mode"] = "ok"
    _click_generate(at)
    assert fake_gemini["calls"] == 2
    assert any(e.label.startswith("👍") for e in at.expander)
