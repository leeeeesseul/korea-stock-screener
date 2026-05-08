"""backtest/analyzer.py

백테스트 결과 분석기.
축적된 backtest/results/*.csv 를 읽어 조건별 선별력을 분석하고
filter.py 임계값 조정 권고안을 출력한다.

사용법:
    python backtest/analyzer.py
    python backtest/analyzer.py --threshold 3.0
    python backtest/analyzer.py --min-samples 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# 조건 컬럼 정의
# ---------------------------------------------------------------------------

TREND_COLS    = ["ma_aligned", "ichimoku_ok", "adx_ok", "grid_ok"]
TIMING_COLS   = ["rsi_ok", "macd_ok", "stoch_ok", "bb_ok", "cci_ok", "co_ok"]
MOMENTUM_COLS = ["surge_ok", "psych_ok", "disparity_ok", "tlb_ok", "pnf_ok", "rc_ok"]
ENTRY_COLS    = ["entry_near_support"]
ALL_COND_COLS = TREND_COLS + TIMING_COLS + MOMENTUM_COLS + ENTRY_COLS

STAGE_SCORE_COLS = ["s2_score", "s3_score", "s4_score", "total_score"]

# 그룹명 매핑
_GROUP = {
    **{c: "추세"   for c in TREND_COLS},
    **{c: "타이밍" for c in TIMING_COLS},
    **{c: "모멘텀" for c in MOMENTUM_COLS},
    **{c: "진입"   for c in ENTRY_COLS},
}

# 현재 filter.py 임계값
_CURRENT_THRESHOLDS = {
    "s2": {"total": len(TREND_COLS),    "require": 2},
    "s3": {"total": len(TIMING_COLS),   "require": 3},
    "s4": {"total": len(MOMENTUM_COLS), "require": 2},
}


# ---------------------------------------------------------------------------
# 데이터 로드
# ---------------------------------------------------------------------------

def load_results(results_dir: str = "backtest/results") -> pd.DataFrame:
    """백테스트 결과를 읽어 하나의 DataFrame으로 반환한다.

    우선순위:
      1. accumulated.csv  (accumulator.py 가 생성, 멀티 기간 데이터)
      2. backtest_*.csv   (validator.py 가 생성, 단일 기간 데이터)
    두 소스 모두 있으면 합쳐서 반환한다.
    """
    frames = []

    # 1. accumulated.csv
    acc_path = Path(results_dir) / "accumulated.csv"
    if acc_path.exists():
        try:
            df = pd.read_csv(acc_path, dtype={"ticker": str})
            df["_source"] = "accumulated"
            frames.append(df)
            print(f"  accumulated.csv: {len(df)}행")
        except Exception as e:
            print(f"  [경고] accumulated.csv 읽기 실패: {e}")

    # 2. backtest_*.csv
    csv_files = sorted(Path(results_dir).glob("backtest_*.csv"))
    for f in csv_files:
        try:
            df = pd.read_csv(f, dtype={"ticker": str})
            df["_source"] = "validator"
            frames.append(df)
        except Exception as e:
            print(f"  [경고] {f.name} 읽기 실패: {e}")
    if csv_files:
        print(f"  backtest_*.csv: {len(csv_files)}개 파일")

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)

    # 중복 제거 기준: horizon 컬럼 있으면 (ticker, screening_date, horizon), 없으면 (ticker, screening_date)
    if "horizon" in combined.columns:
        combined = combined.drop_duplicates(
            subset=["ticker", "screening_date", "horizon"], keep="last"
        )
    else:
        combined = combined.drop_duplicates(
            subset=["ticker", "screening_date"], keep="last"
        )

    print(f"  → 합계: {len(combined)}행 (중복 제거 후)")
    return combined


def _filter_valid(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """수익률이 있는 행만 남기고 success 컬럼을 추가한다."""
    df = df[df["return_pct"].notna()].copy()
    df["success"] = (df["return_pct"] >= threshold).astype(int)
    return df


# ---------------------------------------------------------------------------
# 1. 조건별 성공률 (Lift 분석)
# ---------------------------------------------------------------------------

def condition_lift(df: pd.DataFrame, min_samples: int = 5) -> pd.DataFrame:
    """조건 플래그별 성공률과 lift를 계산한다.

    lift = (조건 True일 때 성공률) / (전체 성공률)
    lift > 1 이면 해당 조건이 성공 예측에 유리한 신호.

    Returns:
        DataFrame with columns:
            condition, group, true_n, true_success_rate,
            false_n, false_success_rate, lift, delta
        lift 내림차순 정렬
    """
    base_rate = df["success"].mean()
    rows = []

    for col in ALL_COND_COLS:
        if col not in df.columns:
            continue
        col_df = df[df[col].notna()].copy()
        col_df[col] = col_df[col].astype(bool)

        true_df  = col_df[col_df[col]]
        false_df = col_df[~col_df[col]]

        if len(true_df) < min_samples:
            continue

        true_rate  = true_df["success"].mean()
        false_rate = false_df["success"].mean() if len(false_df) >= min_samples else None
        lift       = true_rate / base_rate if base_rate > 0 else None
        delta      = (true_rate - false_rate) if false_rate is not None else None

        rows.append({
            "condition"        : col,
            "group"            : _GROUP.get(col, "-"),
            "true_n"           : len(true_df),
            "true_success_rate": round(true_rate * 100, 1),
            "false_n"          : len(false_df),
            "false_success_rate": round(false_rate * 100, 1) if false_rate is not None else None,
            "lift"             : round(lift, 2) if lift is not None else None,
            "delta"            : round(delta * 100, 1) if delta is not None else None,
        })

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values("lift", ascending=False, na_position="last")


# ---------------------------------------------------------------------------
# 2. 점수-수익률 상관관계
# ---------------------------------------------------------------------------

def _spearman(x: pd.Series, y: pd.Series) -> float:
    """scipy 없이 Spearman 상관계수를 계산한다."""
    rx = x.rank()
    ry = y.rank()
    return float(rx.corr(ry))


def score_return_corr(df: pd.DataFrame) -> dict:
    """단계별 점수와 수익률 간의 Spearman 상관계수를 계산한다."""
    result = {}
    for col in STAGE_SCORE_COLS:
        if col not in df.columns:
            continue
        valid = df[[col, "return_pct"]].dropna()
        if len(valid) < 5:
            continue
        corr = _spearman(valid[col], valid["return_pct"])
        result[col] = round(corr, 3)
    return result


# ---------------------------------------------------------------------------
# 3. 임계값 권고안
# ---------------------------------------------------------------------------

def _best_threshold(df: pd.DataFrame, score_col: str, max_val: int) -> tuple[int, float]:
    """score_col >= k 조건에서 성공률이 가장 높은 k를 찾는다.

    Returns: (best_k, best_success_rate)
    """
    best_k, best_rate = 0, 0.0
    for k in range(1, max_val + 1):
        sub = df[df[score_col] >= k]
        if len(sub) < 5:
            continue
        rate = sub["success"].mean()
        if rate > best_rate:
            best_rate = rate
            best_k = k
    return best_k, round(best_rate * 100, 1)


def recommend_thresholds(df: pd.DataFrame) -> list[dict]:
    """s2/s3/s4 각 단계에서 성공률을 최대화하는 임계값 권고안을 반환한다."""
    stage_map = {
        "s2": ("s2_score", len(TREND_COLS)),
        "s3": ("s3_score", len(TIMING_COLS)),
        "s4": ("s4_score", len(MOMENTUM_COLS)),
    }
    recs = []
    for stage, (col, total) in stage_map.items():
        if col not in df.columns:
            continue
        current = _CURRENT_THRESHOLDS[stage]["require"]
        best_k, best_rate = _best_threshold(df, col, total)
        if best_k == 0:
            continue
        change = best_k - current
        recs.append({
            "stage"          : stage,
            "current"        : current,
            "recommended"    : best_k,
            "change"         : change,
            "success_rate_at_rec": best_rate,
            "note"           : (
                "유지" if change == 0
                else f"{'강화 ↑' if change > 0 else '완화 ↓'} ({current} → {best_k})"
            ),
        })
    return recs


# ---------------------------------------------------------------------------
# 4. 성공 vs 실패 조건 분포
# ---------------------------------------------------------------------------

def condition_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """성공/실패 그룹별로 각 조건이 True인 비율을 비교한다."""
    avail = [c for c in ALL_COND_COLS if c in df.columns]
    if not avail:
        return pd.DataFrame()

    success_df = df[df["success"] == 1]
    fail_df    = df[df["success"] == 0]

    rows = []
    for col in avail:
        s_rate = success_df[col].astype(float).mean() * 100 if len(success_df) > 0 else 0
        f_rate = fail_df[col].astype(float).mean() * 100 if len(fail_df) > 0 else 0
        rows.append({
            "condition"   : col,
            "group"       : _GROUP.get(col, "-"),
            "success_%"   : round(s_rate, 1),
            "fail_%"      : round(f_rate, 1),
            "gap"         : round(s_rate - f_rate, 1),
        })

    return pd.DataFrame(rows).sort_values("gap", ascending=False)


# ---------------------------------------------------------------------------
# 5. 리포트 출력
# ---------------------------------------------------------------------------

def _bar(val: float, max_val: float = 100, width: int = 20) -> str:
    filled = int(width * val / max_val) if max_val > 0 else 0
    return "#" * filled + "." * (width - filled)


def print_report(df: pd.DataFrame, threshold: float, min_samples: int) -> None:
    total   = len(df)
    success = df["success"].sum()
    base    = df["success"].mean() * 100

    print("\n" + "=" * 60)
    print("  백테스트 선별력 분석 리포트")
    print("=" * 60)
    print(f"  분석 대상: {total}건  |  성공: {int(success)}건  |  전체 성공률: {base:.1f}%")
    print(f"  성공 기준: 수익률 >= +{threshold}%  |  최소 샘플: {min_samples}건")

    # ── 1. 점수-수익률 상관관계 ─────────────────────────────────────────────
    print("\n[1] 점수 ↔ 수익률 Spearman 상관계수")
    corrs = score_return_corr(df)
    if corrs:
        for col, r in corrs.items():
            bar = _bar(abs(r) * 100, max_val=100, width=15)
            direction = "+" if r >= 0 else "-"
            print(f"  {col:<15} r={direction}{abs(r):.3f}  {bar}")
    else:
        print("  (데이터 부족)")

    # ── 2. 조건별 Lift ─────────────────────────────────────────────────────
    print("\n[2] 조건별 선별력 (True일 때 성공률 / 전체 성공률 = lift)")
    lift_df = condition_lift(df, min_samples=min_samples)
    if lift_df.empty:
        print("  (조건 플래그 데이터 부족 — 스크리닝 재실행 후 validator 실행 필요)")
    else:
        print(f"  {'조건':<20} {'그룹':<6} {'True N':>6} {'성공률(T)':>9} {'성공률(F)':>9} {'lift':>6} {'delta':>7}")
        print("  " + "-" * 65)
        for _, row in lift_df.iterrows():
            t_rate = f"{row['true_success_rate']:.1f}%" if pd.notna(row['true_success_rate']) else "-"
            f_rate = f"{row['false_success_rate']:.1f}%" if pd.notna(row['false_success_rate']) else "-"
            lift   = f"{row['lift']:.2f}" if pd.notna(row['lift']) else "-"
            delta  = f"{row['delta']:+.1f}%" if pd.notna(row['delta']) else "-"
            flag   = " ★" if (pd.notna(row['lift']) and row['lift'] >= 1.3) else ""
            print(
                f"  {row['condition']:<20} {row['group']:<6} "
                f"{int(row['true_n']):>6} {t_rate:>9} {f_rate:>9} {lift:>6} {delta:>7}{flag}"
            )
        print("  ★ lift ≥ 1.3 : 유의미한 양의 선별력")

    # ── 3. 성공 vs 실패 조건 분포 ──────────────────────────────────────────
    print("\n[3] 성공/실패 그룹별 조건 충족률 (gap = 성공 - 실패)")
    dist_df = condition_distribution(df)
    if dist_df.empty:
        print("  (데이터 부족)")
    else:
        top = dist_df[dist_df["gap"].abs() >= 5].head(10)
        if top.empty:
            top = dist_df.head(8)
        print(f"  {'조건':<20} {'그룹':<6} {'성공%':>7} {'실패%':>7} {'gap':>7}")
        print("  " + "-" * 48)
        for _, row in top.iterrows():
            tag = " ↑" if row["gap"] >= 10 else (" ↓" if row["gap"] <= -10 else "")
            print(
                f"  {row['condition']:<20} {row['group']:<6} "
                f"{row['success_%']:>6.1f}% {row['fail_%']:>6.1f}% {row['gap']:>+7.1f}%{tag}"
            )

    # ── 4. 임계값 권고안 ────────────────────────────────────────────────────
    print("\n[4] filter.py 임계값 권고안")
    recs = recommend_thresholds(df)
    if not recs:
        print("  (단계별 점수 데이터 부족)")
    else:
        for rec in recs:
            print(
                f"  {rec['stage']} (현재 >={rec['current']})  →  "
                f"권고 >={rec['recommended']}   {rec['note']}   "
                f"(권고값 적중률 {rec['success_rate_at_rec']:.1f}%)"
            )

    # ── 5. 개선 우선순위 요약 ────────────────────────────────────────────────
    print("\n[5] 개선 우선순위")
    if not lift_df.empty:
        high_lift = lift_df[lift_df["lift"] >= 1.3]["condition"].tolist()
        low_lift  = lift_df[lift_df["lift"] < 0.8]["condition"].tolist()
        if high_lift:
            print(f"  강화 검토 (lift ≥ 1.3): {', '.join(high_lift)}")
        if low_lift:
            print(f"  약화 검토 (lift < 0.8): {', '.join(low_lift)}")
        if not high_lift and not low_lift:
            print("  유의미한 lift 차이 없음 (데이터 더 필요)")

    print("\n  * 최소 100건 이상 축적 후 권고안 신뢰도가 높아집니다.")
    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="백테스트 결과 선별력 분석기",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python backtest/analyzer.py
  python backtest/analyzer.py --threshold 3.0
  python backtest/analyzer.py --min-samples 10
        """,
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=3.0,
        help="성공 판정 수익률 임계값 %% (기본값: 3.0)",
    )
    parser.add_argument(
        "--min-samples", "-n",
        type=int,
        default=5,
        help="조건별 분석에 필요한 최소 샘플 수 (기본값: 5)",
    )
    args = parser.parse_args()

    print("백테스트 결과 로딩 중...")
    raw_df = load_results()
    if raw_df.empty:
        print("오류: backtest/results/ 에 CSV 파일이 없습니다.")
        print("먼저 python backtest/validator.py 를 실행하세요.")
        return

    df = _filter_valid(raw_df, threshold=args.threshold)
    if df.empty:
        print("오류: 수익률 데이터가 있는 행이 없습니다.")
        return

    print_report(df, threshold=args.threshold, min_samples=args.min_samples)


if __name__ == "__main__":
    main()
