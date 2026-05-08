"""ml/trainer.py

스크리닝 성공 예측 ML 학습 모듈.

데이터 준비:
    screening_log.csv  (피처)
  + backtest/results/*.csv (레이블)
  → ticker + screening_date 기준 조인

학습:
    XGBoost 이진 분류 (성공=1 / 실패=0)
    train 80% / test 20%

저장:
    ml/models/screener_model.pkl
    ml/models/feature_columns.json

출력:
    Feature Importance 상위 15개 콘솔 + ml/reports/feature_importance.png
    혼동행렬 콘솔 출력
    예측력 낮은 지표 3개

사용법:
    python ml/trainer.py
    python ml/trainer.py --min-samples 50   # 최소 샘플 수 조정
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 피처 컬럼 정의
# ---------------------------------------------------------------------------

# 개별 지표 (Boolean → 0/1)
_INDICATOR_COLS = [
    # 추세
    "ma_aligned", "ichimoku_ok", "adx_ok", "grid_ok",
    # 타이밍
    "rsi_ok", "macd_ok", "stoch_ok", "bb_ok", "cci_ok", "co_ok",
    # 모멘텀·패턴
    "surge_ok", "psych_ok", "disparity_ok", "tlb_ok", "pnf_ok", "rc_ok",
    # 진입 타이밍
    "entry_near_ma20", "entry_near_ma60", "entry_near_bb_low", "entry_near_support",
]

# 집계 점수 (numeric)
_SCORE_COLS = [
    "s2_score", "s3_score", "s4_score", "entry_score", "total_score",
]

ALL_FEATURE_COLS = _INDICATOR_COLS + _SCORE_COLS


# ---------------------------------------------------------------------------
# 데이터 로드 & 조인
# ---------------------------------------------------------------------------

def _load_screening_log() -> pd.DataFrame:
    path = Path("data/screening_log.csv")
    if not path.exists():
        print("오류: data/screening_log.csv 파일이 없습니다.")
        print("  python main.py 를 먼저 실행해 스크리닝 데이터를 쌓아주세요.")
        sys.exit(1)
    df = pd.read_csv(path, dtype={"ticker": str})
    df["screening_date"] = df["screening_date"].astype(str)
    return df


def _load_backtest_results() -> pd.DataFrame:
    result_dir = Path("backtest/results")
    if not result_dir.exists():
        print("오류: backtest/results/ 폴더가 없습니다.")
        print("  python backtest/validator.py --days 5 를 먼저 실행해주세요.")
        sys.exit(1)

    csv_files = sorted(result_dir.glob("*.csv"))
    if not csv_files:
        print("오류: backtest/results/ 에 CSV 파일이 없습니다.")
        print("  python backtest/validator.py --days 5 를 먼저 실행해주세요.")
        sys.exit(1)

    frames = []
    for f in csv_files:
        try:
            frames.append(pd.read_csv(f, dtype={"ticker": str}))
        except Exception as e:
            print(f"  [경고] {f.name} 읽기 실패: {e}")

    if not frames:
        print("오류: 읽을 수 있는 백테스트 CSV가 없습니다.")
        sys.exit(1)

    df = pd.concat(frames, ignore_index=True)
    df["screening_date"] = df["screening_date"].astype(str)
    # 중복 제거: 같은 ticker + screening_date 는 최신 파일 우선
    df = df.drop_duplicates(subset=["ticker", "screening_date"], keep="last")
    return df


def _build_dataset(min_samples: int) -> tuple[pd.DataFrame, pd.Series]:
    """screening_log + backtest 결과를 조인하여 (X, y) 반환."""
    log_df  = _load_screening_log()
    back_df = _load_backtest_results()

    # 레이블 정제: 데이터없음 제외, 성공=1 / 실패=0
    back_df = back_df[back_df["result"].isin(["✅ 성공", "❌ 실패"])].copy()
    back_df["label"] = (back_df["result"] == "✅ 성공").astype(int)

    # 조인
    merged = pd.merge(
        log_df,
        back_df[["ticker", "screening_date", "label", "return_pct"]],
        on=["ticker", "screening_date"],
        how="inner",
    )

    if len(merged) == 0:
        print("오류: screening_log.csv 와 backtest 결과의 공통 데이터가 없습니다.")
        print("  ticker + screening_date 가 일치하는 행이 필요합니다.")
        sys.exit(1)

    print(f"  조인 결과: {len(merged)}행  "
          f"(성공 {merged['label'].sum()}건 / 실패 {(merged['label']==0).sum()}건)")

    if len(merged) < min_samples:
        print(f"\n학습 불가: 데이터가 {len(merged)}개로 최소 {min_samples}개에 못 미칩니다.")
        print("  스크리닝과 백테스트를 더 쌓은 뒤 다시 실행해주세요.")
        print(f"  (--min-samples {len(merged)} 옵션으로 강제 실행도 가능합니다)")
        sys.exit(0)

    # 피처 컬럼 확인 및 추출
    available = [c for c in ALL_FEATURE_COLS if c in merged.columns]
    missing   = [c for c in ALL_FEATURE_COLS if c not in merged.columns]
    if missing:
        print(f"  [경고] 피처 컬럼 누락 {len(missing)}개: {missing[:5]}{'...' if len(missing)>5 else ''}")

    X = merged[available].fillna(0).astype(float)
    y = merged["label"]

    return X, y


# ---------------------------------------------------------------------------
# 학습
# ---------------------------------------------------------------------------

def _train(X: pd.DataFrame, y: pd.Series) -> tuple:
    """XGBoost 학습 후 (model, X_test, y_test, X_train, y_train) 반환."""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("오류: xgboost 패키지가 없습니다. pip install xgboost")
        sys.exit(1)

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if y.nunique() > 1 else None
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train)

    return model, X_test, y_test, X_train, y_train


# ---------------------------------------------------------------------------
# 평가
# ---------------------------------------------------------------------------

def _evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix,
    )

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy" : accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall"   : recall_score(y_test, y_pred, zero_division=0),
        "f1"       : f1_score(y_test, y_pred, zero_division=0),
        "cm"       : confusion_matrix(y_test, y_pred),
    }

    print(f"\n  Accuracy : {metrics['accuracy']:.3f}")
    print(f"  Precision: {metrics['precision']:.3f}")
    print(f"  Recall   : {metrics['recall']:.3f}")
    print(f"  F1 Score : {metrics['f1']:.3f}")

    cm = metrics["cm"]
    print("\n  혼동행렬 (Confusion Matrix)")
    print("              예측 실패  예측 성공")
    if cm.shape == (2, 2):
        print(f"  실제 실패      {cm[0][0]:>5}      {cm[0][1]:>5}")
        print(f"  실제 성공      {cm[1][0]:>5}      {cm[1][1]:>5}")

    return metrics


# ---------------------------------------------------------------------------
# Feature Importance 출력 + 이미지 저장
# ---------------------------------------------------------------------------

def _report_importance(model, feature_names: list[str]) -> None:
    importance = model.feature_importances_
    pairs = sorted(zip(feature_names, importance), key=lambda x: x[1], reverse=True)

    top15   = pairs[:15]
    bottom3 = pairs[-3:]

    # 콘솔 출력
    print("\n  Feature Importance 상위 15개")
    print("  " + "─" * 42)
    max_imp = top15[0][1] if top15 else 1
    for rank, (name, imp) in enumerate(top15, 1):
        bar = "█" * int(imp / max_imp * 20)
        print(f"  {rank:>2}. {name:<22} {imp:.4f}  {bar}")

    print("\n  현재 스크리너에서 예측력 낮은 지표 3개")
    print("  " + "─" * 42)
    for name, imp in bottom3:
        print(f"  ▼ {name:<22} {imp:.4f}  → 가중치 하향 검토 권장")

    # 이미지 저장
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.font_manager as fm

        # 한글 폰트 설정 (없으면 영문 표시)
        korean_fonts = [f.name for f in fm.fontManager.ttflist
                        if any(k in f.name for k in ("Malgun", "NanumGothic", "AppleGothic", "Noto Sans CJK"))]
        if korean_fonts:
            plt.rcParams["font.family"] = korean_fonts[0]
        plt.rcParams["axes.unicode_minus"] = False

        names  = [p[0] for p in top15]
        values = [p[1] for p in top15]

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(names[::-1], values[::-1], color="steelblue")
        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
        ax.set_xlabel("Feature Importance (XGBoost gain)")
        ax.set_title("스크리너 지표별 예측 기여도 (상위 15개)")
        ax.set_xlim(0, max(values) * 1.2)
        plt.tight_layout()

        report_dir = Path("ml/reports")
        report_dir.mkdir(parents=True, exist_ok=True)
        img_path = report_dir / "feature_importance.png"
        plt.savefig(img_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\n  이미지 저장: {img_path}")
    except Exception as e:
        print(f"\n  [경고] 이미지 저장 실패: {e}")


# ---------------------------------------------------------------------------
# 모델·피처 목록 저장
# ---------------------------------------------------------------------------

def _save_artifacts(model, feature_names: list[str]) -> None:
    model_dir = Path("ml/models")
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path   = model_dir / "screener_model.pkl"
    feature_path = model_dir / "feature_columns.json"

    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    with open(feature_path, "w", encoding="utf-8") as f:
        json.dump(feature_names, f, ensure_ascii=False, indent=2)

    print(f"\n  모델 저장: {model_path}")
    print(f"  피처 목록: {feature_path}")


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def run(min_samples: int) -> None:
    try:
        from sklearn.model_selection import train_test_split  # noqa: F401
    except ImportError:
        print("오류: scikit-learn 패키지가 없습니다. pip install scikit-learn")
        sys.exit(1)

    print("\nML 학습 시작")
    print("─" * 50)

    # ── 1. 데이터 준비 ──────────────────────────────────────────────────────
    print("[1/4] 데이터 로드 및 조인 중...")
    X, y = _build_dataset(min_samples)
    feature_names = list(X.columns)
    print(f"  피처 수: {len(feature_names)}개  |  샘플 수: {len(X)}개")

    # ── 2. 학습 ─────────────────────────────────────────────────────────────
    print("\n[2/4] XGBoost 학습 중...")
    model, X_test, y_test, X_train, y_train = _train(X, y)
    print(f"  학습 샘플: {len(X_train)}개  |  테스트 샘플: {len(X_test)}개")

    # ── 3. 평가 ─────────────────────────────────────────────────────────────
    print("\n[3/4] 모델 평가")
    _evaluate(model, X_test, y_test)

    # ── 4. Feature Importance ───────────────────────────────────────────────
    print("\n[4/4] Feature Importance 분석")
    _report_importance(model, feature_names)

    # ── 저장 ────────────────────────────────────────────────────────────────
    _save_artifacts(model, feature_names)

    print("\nML 학습 완료")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="스크리닝 성공 예측 XGBoost 학습",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python ml/trainer.py
  python ml/trainer.py --min-samples 50
        """,
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=100,
        help="학습에 필요한 최소 샘플 수 (기본값: 100)",
    )
    args = parser.parse_args()
    run(min_samples=args.min_samples)


if __name__ == "__main__":
    main()
