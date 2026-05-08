"""ml/analyzer.py

ML 모델 오류 패턴 분석 모듈.

분석 항목:
  1. False Positive  — 성공 예측 → 실제 실패 종목의 평균 지표값
  2. False Negative  — 실패 예측 → 실제 성공 종목의 평균 지표값
  3. 업종별 실제 성공률
  4. 점수대별(0-3 / 4-6 / 7-9 / 10+) 실제 성공률
  5. 진입타이밍(즉시가능 vs 대기중) 실제 성공률 차이

출력:
  - 콘솔 요약
  - ml/reports/analysis_YYYYMMDD.txt

사전 조건:
  python ml/trainer.py 로 모델이 학습돼 있어야 함.

사용법:
  python ml/analyzer.py
"""

from __future__ import annotations

import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

# trainer.py 의 피처 정의 재사용
sys.path.insert(0, str(Path(__file__).parent.parent))
from ml.trainer import ALL_FEATURE_COLS, _INDICATOR_COLS


# ---------------------------------------------------------------------------
# 데이터 로드
# ---------------------------------------------------------------------------

def _load_model_and_features() -> tuple:
    """저장된 모델과 피처 컬럼 목록을 로드한다."""
    model_path   = Path("ml/models/screener_model.pkl")
    feature_path = Path("ml/models/feature_columns.json")

    if not model_path.exists():
        print("오류: ml/models/screener_model.pkl 이 없습니다.")
        print("  python ml/trainer.py 를 먼저 실행해주세요.")
        sys.exit(1)

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    with open(feature_path, "r", encoding="utf-8") as f:
        feature_cols = json.load(f)

    return model, feature_cols


def _load_full_dataset() -> pd.DataFrame:
    """screening_log + backtest 결과를 조인해 전체 데이터셋을 반환한다.

    backtest 의 sector / timing / pass_stage 컬럼도 함께 포함한다.
    """
    log_path = Path("data/screening_log.csv")
    if not log_path.exists():
        print("오류: data/screening_log.csv 파일이 없습니다.")
        sys.exit(1)

    result_dir = Path("backtest/results")
    csv_files  = sorted(result_dir.glob("*.csv")) if result_dir.exists() else []
    if not csv_files:
        print("오류: backtest/results/ 에 CSV 파일이 없습니다.")
        print("  python backtest/validator.py --days 5 를 먼저 실행해주세요.")
        sys.exit(1)

    log_df  = pd.read_csv(log_path, dtype={"ticker": str})
    log_df["screening_date"] = log_df["screening_date"].astype(str)

    frames = [pd.read_csv(f, dtype={"ticker": str}) for f in csv_files]
    back_df = pd.concat(frames, ignore_index=True)
    back_df["screening_date"] = back_df["screening_date"].astype(str)
    back_df = back_df.drop_duplicates(subset=["ticker", "screening_date"], keep="last")

    # 성공/실패만 유지
    back_df = back_df[back_df["result"].isin(["✅ 성공", "❌ 실패"])].copy()
    back_df["label"] = (back_df["result"] == "✅ 성공").astype(int)

    # 메타 컬럼 표준화 (validator 저장 컬럼명)
    back_df = back_df.rename(columns={
        "timing"    : "bt_timing",
        "pass_stage": "bt_pass_stage",
        "sector"    : "bt_sector",
        "total_score": "bt_total_score",
    })

    keep_cols = ["ticker", "screening_date", "label", "return_pct",
                 "bt_timing", "bt_pass_stage", "bt_sector", "bt_total_score"]
    keep_cols = [c for c in keep_cols if c in back_df.columns]

    merged = pd.merge(log_df, back_df[keep_cols], on=["ticker", "screening_date"], how="inner")

    if merged.empty:
        print("오류: screening_log 와 backtest 결과의 공통 데이터가 없습니다.")
        sys.exit(1)

    print(f"  전체 샘플: {len(merged)}행  "
          f"(성공 {merged['label'].sum()}건 / 실패 {(merged['label']==0).sum()}건)")
    return merged


# ---------------------------------------------------------------------------
# 분석 함수들
# ---------------------------------------------------------------------------

def _analyze_error_patterns(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    """FP / FN 종목의 평균 지표값을 계산한다."""
    fp = df[df["error_type"] == "FP"]  # 성공 예측 → 실제 실패
    fn = df[df["error_type"] == "FN"]  # 실패 예측 → 실제 성공
    tp = df[df["error_type"] == "TP"]  # 정답 (성공 예측 → 실제 성공)
    tn = df[df["error_type"] == "TN"]  # 정답 (실패 예측 → 실제 실패)

    indicator_cols = [c for c in _INDICATOR_COLS if c in feature_cols]

    def _avg(subset: pd.DataFrame) -> dict:
        if subset.empty:
            return {}
        return {col: round(float(subset[col].mean()), 3) for col in indicator_cols if col in subset.columns}

    return {
        "fp": {"count": len(fp), "avg": _avg(fp)},
        "fn": {"count": len(fn), "avg": _avg(fn)},
        "tp": {"count": len(tp), "avg": _avg(tp)},
        "tn": {"count": len(tn), "avg": _avg(tn)},
    }


def _analyze_sector(df: pd.DataFrame) -> pd.DataFrame:
    """업종별 성공률을 계산한다."""
    sector_col = "bt_sector"
    if sector_col not in df.columns:
        return pd.DataFrame()

    df2 = df[df[sector_col].notna() & (df[sector_col] != "")].copy()
    if df2.empty:
        return pd.DataFrame()

    result = (
        df2.groupby(sector_col)["label"]
        .agg(총건수="count", 성공건수="sum")
        .reset_index()
    )
    result["성공률_%"] = (result["성공건수"] / result["총건수"] * 100).round(1)
    result = result.sort_values("성공률_%", ascending=False)
    return result


def _analyze_score_band(df: pd.DataFrame) -> pd.DataFrame:
    """점수대별(0-3, 4-6, 7-9, 10+) 실제 성공률을 계산한다."""
    score_col = "total_score" if "total_score" in df.columns else "bt_total_score"
    if score_col not in df.columns:
        return pd.DataFrame()

    bins   = [-1, 3, 6, 9, 100]
    labels = ["0-3점", "4-6점", "7-9점", "10점+"]
    df2 = df.copy()
    df2["점수대"] = pd.cut(df2[score_col].fillna(0), bins=bins, labels=labels)

    result = (
        df2.groupby("점수대", observed=True)["label"]
        .agg(총건수="count", 성공건수="sum")
        .reset_index()
    )
    result["성공률_%"] = (result["성공건수"] / result["총건수"] * 100).round(1)
    return result


def _analyze_timing(df: pd.DataFrame) -> pd.DataFrame:
    """진입타이밍 유무별 실제 성공률을 계산한다."""
    timing_col = "bt_timing" if "bt_timing" in df.columns else None
    if timing_col is None:
        # screening_log 의 entry_near_support 사용
        if "entry_near_support" in df.columns:
            df2 = df.copy()
            df2["타이밍"] = df2["entry_near_support"].map(
                {True: "즉시가능", False: "대기중", 1: "즉시가능", 0: "대기중"}
            ).fillna("대기중")
        else:
            return pd.DataFrame()
    else:
        df2 = df.copy()
        df2["타이밍"] = df2[timing_col].fillna("대기중")

    result = (
        df2.groupby("타이밍")["label"]
        .agg(총건수="count", 성공건수="sum")
        .reset_index()
    )
    result["성공률_%"] = (result["성공건수"] / result["총건수"] * 100).round(1)
    result = result.sort_values("성공률_%", ascending=False)
    return result


# ---------------------------------------------------------------------------
# 리포트 포맷터
# ---------------------------------------------------------------------------

def _fmt_section(title: str, width: int = 56) -> str:
    return f"\n{'='*width}\n  {title}\n{'='*width}"


def _fmt_indicator_diff(fp_avg: dict, fn_avg: dict, tp_avg: dict) -> str:
    """FP·FN·TP 세 그룹의 지표별 평균값 비교표를 반환한다."""
    all_keys = sorted(set(list(fp_avg.keys()) + list(fn_avg.keys()) + list(tp_avg.keys())))
    if not all_keys:
        return "  데이터 없음\n"

    lines = ["  {:<24} {:>8} {:>8} {:>8}".format("지표", "FP(오예측)", "FN(미포착)", "TP(정답)")]
    lines.append("  " + "─" * 52)
    for k in all_keys:
        fp_v = f"{fp_avg.get(k, 0):.3f}"
        fn_v = f"{fn_avg.get(k, 0):.3f}"
        tp_v = f"{tp_avg.get(k, 0):.3f}"
        lines.append(f"  {k:<24} {fp_v:>8} {fn_v:>8} {tp_v:>8}")
    return "\n".join(lines) + "\n"


def _fmt_table(df: pd.DataFrame, cols: list[str]) -> str:
    if df.empty:
        return "  데이터 없음\n"
    lines = []
    # 헤더
    header = "  " + "  ".join(f"{c:<14}" for c in cols)
    lines.append(header)
    lines.append("  " + "─" * (len(cols) * 16))
    for _, row in df.iterrows():
        line = "  " + "  ".join(f"{str(row[c]):<14}" for c in cols)
        lines.append(line)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def run() -> None:
    print("\nML 오류 패턴 분석 시작")
    print("─" * 50)

    # ── 모델·피처 로드 ─────────────────────────────────────────────────────
    print("[1/5] 모델 및 데이터 로드 중...")
    model, feature_cols = _load_model_and_features()
    df = _load_full_dataset()

    # ── 예측 및 오류 분류 ──────────────────────────────────────────────────
    print("[2/5] 예측 및 오류 분류 중...")
    available = [c for c in feature_cols if c in df.columns]
    X = df[available].fillna(0).astype(float)
    y = df["label"]

    y_pred = model.predict(X)
    df = df.copy()
    df["y_pred"] = y_pred

    def _error_type(row):
        if row["y_pred"] == 1 and row["label"] == 0:
            return "FP"
        if row["y_pred"] == 0 and row["label"] == 1:
            return "FN"
        if row["y_pred"] == 1 and row["label"] == 1:
            return "TP"
        return "TN"

    df["error_type"] = df.apply(_error_type, axis=1)

    fp_cnt = (df["error_type"] == "FP").sum()
    fn_cnt = (df["error_type"] == "FN").sum()
    tp_cnt = (df["error_type"] == "TP").sum()
    tn_cnt = (df["error_type"] == "TN").sum()
    total  = len(df)
    acc    = (tp_cnt + tn_cnt) / total * 100 if total else 0

    # ── 각 분석 실행 ───────────────────────────────────────────────────────
    print("[3/5] 오류 패턴 분석 중...")
    error_stats = _analyze_error_patterns(df, feature_cols)

    print("[4/5] 업종/점수대/타이밍 분석 중...")
    sector_df  = _analyze_sector(df)
    score_df   = _analyze_score_band(df)
    timing_df  = _analyze_timing(df)

    # ── 리포트 구성 ────────────────────────────────────────────────────────
    print("[5/5] 리포트 생성 중...")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines   = []

    lines.append(f"스크리너 ML 오류 패턴 분석 리포트")
    lines.append(f"생성일시: {now_str}")
    lines.append(f"총 샘플: {total}건  |  정확도: {acc:.1f}%")

    # ── 1. 전체 요약 ───────────────────────────────────────────────────────
    lines.append(_fmt_section("1. 예측 결과 요약"))
    lines.append(f"  ✅ TP (성공 예측 → 실제 성공)  : {tp_cnt:>4}건")
    lines.append(f"  ❌ FP (성공 예측 → 실제 실패)  : {fp_cnt:>4}건  ← 과잉 진입 위험")
    lines.append(f"  ⬆  FN (실패 예측 → 실제 성공)  : {fn_cnt:>4}건  ← 놓친 기회")
    lines.append(f"  ─  TN (실패 예측 → 실제 실패)  : {tn_cnt:>4}건")
    lines.append("")
    lines.append(f"  정밀도(FP 관리): TP/(TP+FP) = {tp_cnt/(tp_cnt+fp_cnt)*100:.1f}%" if (tp_cnt+fp_cnt) else "  정밀도: N/A")
    lines.append(f"  재현율(FN 관리): TP/(TP+FN) = {tp_cnt/(tp_cnt+fn_cnt)*100:.1f}%" if (tp_cnt+fn_cnt) else "  재현율: N/A")

    # ── 2. FP / FN 지표 비교 ──────────────────────────────────────────────
    lines.append(_fmt_section("2. FP·FN·TP 그룹별 평균 지표값"))
    lines.append("  FP: 스크리너가 성공이라 예측했지만 실제로는 실패한 종목")
    lines.append("  FN: 스크리너가 실패라 예측했지만 실제로는 성공한 종목")
    lines.append("  TP: 스크리너가 성공이라 예측하고 실제로도 성공한 종목")
    lines.append("")
    fp_avg = error_stats["fp"]["avg"]
    fn_avg = error_stats["fn"]["avg"]
    tp_avg = error_stats["tp"]["avg"]
    lines.append(_fmt_indicator_diff(fp_avg, fn_avg, tp_avg))

    # FP 특징 요약
    if fp_avg and tp_avg:
        fp_higher = [k for k in fp_avg if fp_avg.get(k, 0) > tp_avg.get(k, 0) + 0.1]
        fp_lower  = [k for k in fp_avg if fp_avg.get(k, 0) < tp_avg.get(k, 0) - 0.1]
        if fp_higher:
            lines.append(f"  ▶ FP 종목이 TP 대비 높은 지표: {', '.join(fp_higher[:5])}")
            lines.append(f"    → 해당 지표 단독 통과는 신뢰도 낮음. 추가 조건 필요")
        if fp_lower:
            lines.append(f"  ▶ FP 종목이 TP 대비 낮은 지표: {', '.join(fp_lower[:5])}")
            lines.append(f"    → 해당 지표도 함께 충족해야 실제 성공 가능성 높아짐")

    # FN 특징 요약
    if fn_avg and tp_avg:
        fn_higher = [k for k in fn_avg if fn_avg.get(k, 0) > tp_avg.get(k, 0) + 0.1]
        if fn_higher:
            lines.append(f"\n  ▶ FN 종목이 TP 대비 높은 지표: {', '.join(fn_higher[:5])}")
            lines.append(f"    → 현재 스크리너가 이 지표에 충분한 가중치를 주지 않을 가능성")

    # ── 3. 업종별 성공률 ──────────────────────────────────────────────────
    lines.append(_fmt_section("3. 업종별 실제 성공률"))
    if not sector_df.empty:
        lines.append(_fmt_table(sector_df, ["bt_sector", "총건수", "성공건수", "성공률_%"]))
        best   = sector_df.iloc[0]
        worst  = sector_df.iloc[-1]
        lines.append(f"  ▶ 성공률 최고 업종: {best['bt_sector']} ({best['성공률_%']}%)")
        lines.append(f"  ▶ 성공률 최저 업종: {worst['bt_sector']} ({worst['성공률_%']}%)")
    else:
        lines.append("  업종 데이터 없음 (Notion 업종 컬럼 확인 필요)")

    # ── 4. 점수대별 성공률 ────────────────────────────────────────────────
    lines.append(_fmt_section("4. 점수대별 실제 성공률"))
    if not score_df.empty:
        lines.append(_fmt_table(score_df, ["점수대", "총건수", "성공건수", "성공률_%"]))
        best_band = score_df.loc[score_df["성공률_%"].idxmax()]
        lines.append(f"  ▶ 가장 유효한 점수대: {best_band['점수대']} (성공률 {best_band['성공률_%']}%)")
        # 낮은 점수대가 높으면 경고
        if len(score_df) >= 2:
            low_band  = score_df[score_df["점수대"] == "0-3점"]
            high_band = score_df[score_df["점수대"] == "10점+"]
            if not low_band.empty and not high_band.empty:
                if float(low_band["성공률_%"].iloc[0]) > float(high_band["성공률_%"].iloc[0]):
                    lines.append("  ⚠ 낮은 점수대의 성공률이 높은 점수대보다 높음 → 점수 산정 기준 재검토 권장")
    else:
        lines.append("  점수 데이터 없음")

    # ── 5. 진입타이밍 성공률 ─────────────────────────────────────────────
    lines.append(_fmt_section("5. 진입타이밍별 실제 성공률"))
    if not timing_df.empty:
        lines.append(_fmt_table(timing_df, ["타이밍", "총건수", "성공건수", "성공률_%"]))
        t_rows = timing_df.set_index("타이밍")["성공률_%"]
        if "즉시가능" in t_rows and "대기중" in t_rows:
            diff = float(t_rows["즉시가능"]) - float(t_rows["대기중"])
            if diff > 5:
                lines.append(f"  ▶ 진입타이밍이 성공률을 {diff:+.1f}%p 높임 → 타이밍 필터 유효")
            elif diff < -5:
                lines.append(f"  ⚠ 진입타이밍 즉시가능이 오히려 {abs(diff):.1f}%p 낮음 → 타이밍 조건 재검토 권장")
            else:
                lines.append(f"  ─ 진입타이밍 유무의 성공률 차이 미미({diff:+.1f}%p)")
    else:
        lines.append("  타이밍 데이터 없음")

    # ── 오류 종목 목록 ────────────────────────────────────────────────────
    lines.append(_fmt_section("6. 오류 종목 목록 (FP / FN 각 최대 20건)"))
    for err, label in [("FP", "성공 예측 → 실패"), ("FN", "실패 예측 → 성공")]:
        subset = df[df["error_type"] == err][["ticker", "screening_date", "return_pct"]].head(20)
        lines.append(f"\n  [{err}] {label}  ({len(df[df['error_type']==err])}건)")
        if subset.empty:
            lines.append("  없음")
        else:
            for _, row in subset.iterrows():
                ret = f"{row['return_pct']:+.2f}%" if pd.notna(row.get("return_pct")) else "N/A"
                lines.append(f"  {row['ticker']}  {row['screening_date']}  {ret}")

    report_text = "\n".join(lines)

    # ── 콘솔 요약 출력 ────────────────────────────────────────────────────
    print()
    print(f"  전체: {total}건  정확도: {acc:.1f}%")
    print(f"  TP {tp_cnt}건  FP {fp_cnt}건  FN {fn_cnt}건  TN {tn_cnt}건")

    if not timing_df.empty:
        print()
        for _, row in timing_df.iterrows():
            print(f"  [{row['타이밍']:6}] 성공률 {row['성공률_%']:5.1f}%  ({int(row['성공건수'])}/{int(row['총건수'])}건)")

    if not score_df.empty:
        print()
        for _, row in score_df.iterrows():
            print(f"  [{row['점수대']:6}] 성공률 {row['성공률_%']:5.1f}%  ({int(row['성공건수'])}/{int(row['총건수'])}건)")

    # ── 파일 저장 ─────────────────────────────────────────────────────────
    report_dir  = Path("ml/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"analysis_{datetime.now().strftime('%Y%m%d')}.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"\n  리포트 저장: {report_path}")
    print("\n분석 완료")


if __name__ == "__main__":
    run()
