"""app_live.py のダウンロード機能のテスト（Streamlit AppTest で実際にスクリプトを実行）.

ダウンロードボタンを押したときの再実行で、Steam API の再取得や
書き出しファイルの再生成が走らないことを確認する。
フェイクの Steam API（call_counts フィクスチャ）は tests/conftest.py にある。
"""

from __future__ import annotations

from typing import Dict

from tests.conftest import run_app


def test_download_buttons_are_shown(call_counts: Dict[str, int]) -> None:
    at = run_app()
    buttons = at.get("download_button")
    assert len(buttons) == 4
    labels = [b.proto.label for b in buttons]
    assert labels == ["📦 一式（ZIP）", "レビュー（CSV）", "レビュー（Parquet）", "項目別集計（CSV）"]
    # 押しても再実行しない設定
    assert all(b.proto.ignore_rerun for b in buttons)


def test_sample_notice_is_shown(call_counts: Dict[str, int]) -> None:
    at = run_app()
    notices = [i.value for i in at.info if "サンプル" in i.value]
    assert notices, "「最新N件のサンプル」の注記が表示されていない"
    assert "最新 5 件のサンプル" in notices[0]
    assert "対象期間" in notices[0]
    assert "19,985" in notices[0]


def test_rerun_does_not_refetch_or_rebuild(call_counts: Dict[str, int]) -> None:
    at = run_app()
    assert call_counts == {"fetch_reviews": 1, "fetch_app_details": 1, "build_export_files": 1}

    # ダウンロードボタン押下時と同じく、スクリプト全体を再実行する
    at.run()
    at.run()
    assert not at.exception
    assert call_counts == {"fetch_reviews": 1, "fetch_app_details": 1, "build_export_files": 1}
