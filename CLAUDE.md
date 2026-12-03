# Steamレビュー分析アプリ — プロジェクト指示

## 概要
SteamストアのURLまたはAppIDを入力すると、最新レビューを取得し、評価項目（アスペクト）別に好評/不評を集計・可視化するStreamlitアプリ。
現在は「ライブデモ版」で、静的CSV読み込み型から「API取得→分析→可視化をアプリ内で完結する動的統合型」へ移行中。

## 構成
- `app_live.py` — Streamlit UI。エントリポイント（`streamlit run app_live.py`）。暫定キーワード分類・Plotlyグラフ・キャッシュ層もここにある。
- `core/steam_client.py` — Steam API クライアント。UIに依存しない純粋なロジック層。AppID抽出 / ゲーム情報取得 / レビュー取得。
- `core/__init__.py` — パッケージ定義。
- `requirements.txt` — streamlit>=1.40, pandas>=2.2, plotly>=5.22, requests>=2.32。

## 設計ルール
- **層を分ける**: Steam APIやデータ処理・分類ロジックは `core/` に置き、Streamlit（`st.*`）をimportしない。UIは `app_live.py` に集約。
- **レビュー取得APIは `IUserReviewsService/GetAppReviews/v1/` を使う**（コード上の記載では旧 `store.steampowered.com/appreviews` は2026-10-22に廃止）。パラメータは `input_json` にJSONで渡し、レスポンスは `{"response": {...}}` でラップされる。`STEAM_API_KEY` 環境変数があれば自動付与、なければ匿名呼び出し。
- **ページネーションはcursor依存のため逐次取得**。並列化する場合は複数AppIDや言語単位など、cursorに依存しない単位で行う。
- **API呼び出しは `_request_with_retry` を経由**し、429/5xx・空レスポンス・非JSONへのリトライとバックオフを維持する。リクエスト間隔（既定0.5秒）を削らない。
- **部分失敗で全体を止めない**: ストア詳細が取れなくてもレビュー分析は続行、AI要約が失敗してもグラフは表示する、というフォールバック方針を守る。エラーは `SteamAPIError` で上げ、UI側で `st.error` / `st.warning` に変換する。
- 取得上限は既定1,500件（UIで100〜2,000）。重複は `recommendationid` で除外。
- キャッシュは現状 `st.cache_data(ttl=3600)`。永続キャッシュ導入時は `cached_fetch_*` 関数の中身だけを差し替える。

## コーディング規約
- Python 3.10+ 相当、`from __future__ import annotations`、型ヒント必須。
- docstringとコメント、UI文言は日本語。関数docstringはGoogleスタイル（Args / Returns）。
- 変数・関数名は英語のsnake_case。セクション区切りは既存の `# ----` コメント形式に合わせる。
- UI文言はユーザー向けに丁寧な日本語で、エラー時は次に何をすればよいかを書く。

## 今後のロードマップ（コード内TODOと技術提案書より）
1. **分類の高度化**: 暫定キーワード方式（`ASPECT_DEFINITIONS`）→ `taxonomy.yaml` + `core/classifier.py` による**文単位・埋め込み分類**（fastembed / Sentence Transformers）。「バグは多いが神ゲー」のような混在レビューを文単位で正しく扱うのが目的。
2. **集計の分離**: 集計ロジックを `core/aggregator.py` へ。
3. **AI要約**: `core/summarizer.py`。各アスペクトの代表レビュー20〜30件から、1リクエスト・JSON出力で「良い点/悪い点」を生成（コード上はGemini想定）。
4. **永続キャッシュ・差分更新**: `core/cache.py`。コード上はSupabase想定、提案書はDuckDB/SQLite。前回取得以降の差分のみ追加取得する。
5. **データ処理の高速化（提案書）**: Polars + Parquetへの移行。
6. **UI/UX（提案書）**: `@st.fragment` で部分再描画、`st.empty()` でプログレッシブ更新（例: 100件ごと）、静的PNGを廃止しPlotlyで動的描画。
7. **動的ルーティング（提案書）**: ゲーム名検索 → Storefront APIでAppID解決 → ダッシュボード自動構築。

## 技術選定の前提
- Streamlit Cloud（メモリ約1GB）での稼働を想定。重いLLM推論をアプリ内に載せない。推論が必要なら外部API（Gemini、RunPod、HF Endpoints等）に分離し、ローカル実行に限っては llama-cpp-python + GGUF を使う（vLLMは使わない）。
- 生成よりも埋め込み＋類似度で済むところは埋め込みを優先し、コストと速度を抑える。
- 提案書とコード内コメントで想定技術が異なる箇所（Supabase vs DuckDB/SQLite など）は、実装前にユーザーに確認する。

## 認証情報
- APIキーはコードやリポジトリに書かない。`.streamlit/secrets.toml`（.gitignore 済み。見本は `.streamlit/secrets.toml.example`）か環境変数で渡す。Streamlit Cloud では Settings → Secrets に設定する。
- `GEMINI_API_KEY`: AI要約（`core/summarizer.py`）用。未設定なら要約エリアだけ案内を出し、他は動く。モデルは環境変数 `GEMINI_MODEL` で変更可（既定 `gemini-3.5-flash-lite`）。
- `STEAM_API_KEY`: 任意。未設定なら匿名で Steam API を呼ぶ。
- core/ はキーを引数で受け取り、`st.secrets` を直接読まない（読み出しは `app_common.get_gemini_api_key()`）。

## 作業時の注意
- 新しい依存を追加したら `requirements.txt` を更新する。
- 動作確認は `streamlit run app_live.py`。既定のテスト対象は Monster Hunter Wilds（AppID 2246340）。
- 変更は小さく分け、既存のフォールバック・リトライ挙動を壊していないか確認する。
