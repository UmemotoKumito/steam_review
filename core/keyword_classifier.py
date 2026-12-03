"""暫定キーワード方式の分類器（keyword-v0）.

項目ごとのキーワードが本文に含まれるかどうかで、レビューまたは文を評価項目に分類する。
UI（Streamlit等）に依存しない純粋なロジック層として設計している。

Note:
    将来的に taxonomy.yaml + core/classifier.py（文単位・埋め込み分類）へ置き換える予定。
    ASPECT_DEFINITIONS の内容はデータセットのメタデータにハッシュとして記録されるため、
    キーワードを変えたら CLASSIFIER_NAME の版も上げること。
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

import pandas as pd

# 分類方式とそのバージョン（データセットのメタデータ・評価結果に記録する）
CLASSIFIER_NAME = "keyword-v0"

# ---------------------------------------------------------------------------
# 項目定義（app_live.py から移設。内容は変更していない）
# ---------------------------------------------------------------------------
ASPECT_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "id": "performance",
        "name": "動作性能・バグ",
        "description": "FPS、処理落ち、クラッシュ、最適化、バグに関する評価",
        "keywords": [
            "fps", "処理落ち", "クラッシュ", "最適化", "重い", "軽い",
            "バグ", "フリーズ", "エラー", "ロード", "フレームレート", "カクつく",
            "動作", "スペック", "落ちる",
        ],
    },
    {
        "id": "gameplay",
        "name": "ゲーム性・面白さ",
        "description": "戦闘、システム、やり込み要素、テンポなどの中核的な面白さ",
        "keywords": [
            "面白い", "おもしろい", "楽しい", "たのしい", "神ゲー", "クソゲー",
            "戦闘", "アクション", "システム", "やり込み", "やりこみ", "テンポ",
            "バランス", "難易度", "単調", "飽き", "作業", "爽快", "中毒",
        ],
    },
    {
        "id": "story",
        "name": "ストーリー・世界観",
        "description": "物語、キャラクター、演出、世界観の魅力",
        "keywords": [
            "ストーリー", "物語", "シナリオ", "キャラ", "キャラクター",
            "世界観", "演出", "感動", "伏線", "雰囲気", "翻訳", "ローカライズ",
        ],
    },
    {
        "id": "graphics_audio",
        "name": "グラフィック・音楽",
        "description": "映像美、アートデザイン、BGM、効果音の評価",
        "keywords": [
            "グラフィック", "グラ", "映像", "綺麗", "きれい", "美しい",
            "bgm", "音楽", "サウンド", "曲", "効果音", "se", "ボイス", "声優",
        ],
    },
    {
        "id": "ui_controls",
        "name": "UI・操作性",
        "description": "インターフェース、操作感、カメラ、チュートリアル",
        "keywords": [
            "ui", "操作性", "操作", "キーコンフィグ", "コントローラー", "パッド",
            "マウス", "カメラ", "チュートリアル", "見にくい", "見やすい",
            "使いにくい", "使いやすい", "不親切", "親切", "メニュー",
        ],
    },
    {
        "id": "volume_price",
        "name": "ボリューム・価格",
        "description": "プレイ時間、コスパ、価格設定、DLC・課金要素",
        "keywords": [
            "ボリューム", "価格", "値段", "セール", "コスパ", "高い", "安い",
            "時間", "短い", "長い", "課金", "dlc", "ガチャ", "フルプライス",
        ],
    },
]

ASPECT_IDS: List[str] = [aspect["id"] for aspect in ASPECT_DEFINITIONS]


# ---------------------------------------------------------------------------
# 分類
# ---------------------------------------------------------------------------
def match_aspects(
    text: str, aspects: Iterable[Dict[str, Any]] = ASPECT_DEFINITIONS,
) -> List[str]:
    """本文にキーワードを含む項目IDのリストを返す（大文字小文字は区別しない部分一致）.

    Args:
        text: レビュー本文または1文。
        aspects: 項目定義（既定: ASPECT_DEFINITIONS）。

    Returns:
        該当した項目IDのリスト（定義順）。該当なしなら空リスト。
    """
    lowered = (text or "").lower()
    return [
        aspect["id"]
        for aspect in aspects
        if any(keyword.lower() in lowered for keyword in aspect["keywords"])
    ]


_KEYWORDS_BY_ID: Dict[str, List[str]] = {
    aspect["id"]: [kw.lower() for kw in aspect["keywords"]] for aspect in ASPECT_DEFINITIONS
}


def matches_aspect(text: str, aspect_id: str) -> bool:
    """本文が1つの項目のキーワードを含むか（match_aspects より速い。代表レビューの該当文探しに使う）."""
    keywords = _KEYWORDS_BY_ID.get(aspect_id, [])
    lowered = (text or "").lower()
    return any(keyword in lowered for keyword in keywords)


def classify_reviews(
    reviews: List[Dict[str, Any]],
    aspects: Iterable[Dict[str, Any]] = ASPECT_DEFINITIONS,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """レビュー単位でキーワード分類する.

    Args:
        reviews: normalize_review() 済みのレビューのリスト。
        aspects: 項目定義（既定: ASPECT_DEFINITIONS）。

    Returns:
        (分類結果, 項目ID → 該当レビューのDataFrame)。
        分類結果は core.aggregator の共通形式（レビュー×該当項目ごとに1行）。
        キーワード方式では項目ごとの極性を判定できないため、極性はレビュー全体の voted_up。
    """
    aspects = list(aspects)
    mention_columns = ["recommendationid", "aspect_id", "polarity"]
    if not reviews:
        return pd.DataFrame(columns=mention_columns), {}

    df = pd.DataFrame(reviews)
    matched_ids = df["review"].fillna("").map(lambda text: set(match_aspects(text, aspects)))

    matched_by_aspect: Dict[str, pd.DataFrame] = {}
    mention_frames: List[pd.DataFrame] = []
    for aspect in aspects:
        subset = df[matched_ids.map(lambda ids: aspect["id"] in ids)].copy()
        matched_by_aspect[aspect["id"]] = subset
        mention_frames.append(pd.DataFrame({
            "recommendationid": subset["recommendationid"].astype(str),
            "aspect_id": aspect["id"],
            "polarity": subset["voted_up"].map({True: "positive", False: "negative"}),
        }))

    mentions = pd.concat(mention_frames, ignore_index=True)[mention_columns]
    return mentions, matched_by_aspect


def predict_sentences(
    items: pd.DataFrame,
    aspects: Iterable[Dict[str, Any]] = ASPECT_DEFINITIONS,
) -> pd.DataFrame:
    """文ごとに項目と極性を予測する（評価用。core.evaluation の予測形式で返す）.

    項目は文の本文にキーワードを当てて決める。極性はキーワード方式では判定できないため、
    その文を含むレビュー全体の voted_up を使う（ベースライン方式A）。

    Args:
        items: "sample_id", "sentence", "review_voted_up" 列を持つDataFrame。

    Returns:
        "sample_id", "pred_aspects"（項目IDのリスト。該当なしは空リスト）,
        "pred_polarity"（"positive" / "negative"）列を持つDataFrame。
    """
    aspects = list(aspects)
    return pd.DataFrame({
        "sample_id": items["sample_id"].astype(str),
        "pred_aspects": items["sentence"].fillna("").map(lambda text: match_aspects(text, aspects)),
        "pred_polarity": items["review_voted_up"].map(
            lambda up: "positive" if bool(up) else "negative"
        ),
    })
