"""backtest/pattern_miner.py

패턴 발굴기.
백테스트 누적 데이터에서 성공 예측의 공통 조건 조합을 찾고
스크리닝 조건 추가 권고안을 생성한다.

분석 항목:
  1. 연속 등장(consecutive_days) vs 성공률
  2. 단일·복합 조건 패턴 발굴 (lift, coverage, frequency)
  3. 공통 패턴이 성공 종목 전체에 해당하는지 coverage 검증
  4. 2회 이상 등장 + 기준 충족 패턴 → 신규 스크리닝 조건 권고

사용법:
    python backtest/pattern_miner.py
    python backtest/pattern_miner.py --min-lift 1.3 --min-count 2 --depth 2
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd

from analyzer import load_results, _filter_valid, ALL_COND_COLS, _GROUP


# ---------------------------------------------------------------------------
# 파라미터
# ---------------------------------------------------------------------------

MIN_LIFT    = 1.3   # 최소 lift (패턴이 베이스라인보다 N배 더 성공)
MIN_COUNT   = 2     # 성공 인스턴스 최소 횟수
MIN_RECALL  = 0.30  # 성공 종목 중 패턴이 커버하는 최소 비율 (30%)
MAX_DEPTH   = 2     # 최대 조건 조합 수 (1 = 단일, 2 = 쌍)


# ---------------------------------------------------------------------------
# 1. 연속 등장 효과 분석
# ---------------------------------------------------------------------------

def analyze_consecutive(df: pd.DataFrame) -> pd.DataFrame:
    """consecutive_days 구간별 성공률을 계산한다.

    Returns:
        DataFrame with: consecutive_group, count, success_n, success_rate, lift
    """
    if "consecutive_days" not in df.columns:
        return pd.DataFrame()

    df = df.copy()
    df["consec_group"] = df["consecutive_days"].apply(
        lambda x: "1일(신규)" if x == 1
        else "2일" if x == 2
        else "3일" if x == 3
        else "4일+"
        if pd.notna(x) else "미상"
    )

    base_rate = df["success"].mean()
    rows = []
    for grp in ["1일(신규)", "2일", "3일", "4일+"]:
        sub = df[df["consec_group"] == grp]
        if len(sub) == 0:
            continue
        rate = sub["success"].mean()
        rows.append({
            "연속등장"   : grp,
            "건수"       : len(sub),
            "성공"       : int(sub["success"].sum()),
            "성공률"     : round(rate * 100, 1),
            "lift"       : round(rate / base_rate, 2) if base_rate > 0 else None,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. 패턴 발굴 (단일 + 복합 조건)
# ---------------------------------------------------------------------------

def _available_cond_cols(df: pd.DataFrame) -> list[str]:
    """df에 존재하는 조건 플래그 컬럼만 반환한다."""
    return [c for c in ALL_COND_COLS if c in df.columns and df[c].notna().sum() > 0]


def find_patterns(
    df:        pd.DataFrame,
    max_depth: int   = MAX_DEPTH,
    min_lift:  float = MIN_LIFT,
    min_count: int   = MIN_COUNT,
    min_recall: float = MIN_RECALL,
) -> list[dict]:
    """성공 종목에서 공통으로 나타나는 조건 조합을 발굴한다.

    알고리즘:
      - 각 조건(또는 조건 조합)이 True인 행만 추출
      - precision = P(success | 조건 충족)
      - recall    = P(조건 충족 | success)  — 얼마나 많은 성공 종목을 커버하는가
      - lift      = precision / 전체 성공률
      - count     = 조건 충족 & 성공인 행 수

    Returns:
        list of dict (lift 내림차순):
            pattern, depth, conditions, n_total, n_success,
            precision(%), recall(%), lift, group_label
    """
    cond_cols = _available_cond_cols(df)
    if not cond_cols:
        return []

    base_rate = df["success"].mean()
    n_success_total = int(df["success"].sum())
    results = []

    for depth in range(1, max_depth + 1):
        for combo in combinations(cond_cols, depth):
            # 조합 내 모든 조건이 True인 행
            mask = pd.Series(True, index=df.index)
            for col in combo:
                mask = mask & (df[col].fillna(False).astype(bool))

            sub = df[mask]
            n_total   = len(sub)
            n_succ    = int(sub["success"].sum())

            if n_succ < min_count:
                continue

            precision = n_succ / n_total if n_total > 0 else 0
            recall    = n_succ / n_success_total if n_success_total > 0 else 0
            lift      = precision / base_rate if base_rate > 0 else 0

            if lift < min_lift or recall < min_recall:
                continue

            groups = list(dict.fromkeys(_GROUP.get(c, "기타") for c in combo))
            results.append({
                "pattern"   : " + ".join(combo),
                "depth"     : depth,
                "conditions": list(combo),
                "n_total"   : n_total,
                "n_success" : n_succ,
                "precision" : round(precision * 100, 1),
                "recall"    : round(recall * 100, 1),
                "lift"      : round(lift, 2),
                "groups"    : " / ".join(groups),
            })

    return sorted(results, key=lambda x: (-x["lift"], -x["n_success"]))


# ---------------------------------------------------------------------------
# 3. 공통 패턴 Coverage 검증
# ---------------------------------------------------------------------------

def check_coverage(
    patterns: list[dict],
    df:       pd.DataFrame,
) -> list[dict]:
    """패턴별로 성공 종목 전체에 대한 커버리지를 재확인한다.

    추가 항목:
      - covers_all: 성공 종목 100%를 커버하는가
      - covers_80pct: 성공 종목 80% 이상을 커버하는가
      - false_alarm_rate: 패턴 충족 중 실패 비율 (낮을수록 좋음)
    """
    success_df = df[df["success"] == 1]
    enriched = []

    for p in patterns:
        mask = pd.Series(True, index=success_df.index)
        for col in p["conditions"]:
            mask = mask & (success_df[col].fillna(False).astype(bool))

        covered_n = int(mask.sum())
        total_success = len(success_df)

        # 실패 케이스에서의 충족 비율
        fail_df = df[df["success"] == 0]
        fail_mask = pd.Series(True, index=fail_df.index)
        for col in p["conditions"]:
            fail_mask = fail_mask & (fail_df[col].fillna(False).astype(bool))
        false_alarm = round(fail_mask.sum() / len(fail_df) * 100, 1) if len(fail_df) > 0 else None

        enriched.append({
            **p,
            "covered_n"        : covered_n,
            "total_success"    : total_success,
            "covers_all"       : covered_n == total_success,
            "covers_80pct"     : (covered_n / total_success >= 0.8) if total_success > 0 else False,
            "false_alarm_rate" : false_alarm,
        })

    return enriched


# ---------------------------------------------------------------------------
# 4. 신규 조건 권고안
# ---------------------------------------------------------------------------

def recommend_new_conditions(patterns: list[dict]) -> list[dict]:
    """패턴 분석 결과에서 스크리닝 조건 추가를 권고한다.

    기준 (AND):
      - depth == 1 (단일 조건): 단순하고 해석 가능
      - lift >= 1.5
      - recall >= 40% (성공 종목의 40% 이상 커버)
      - n_success >= 2 (2회 이상 관찰)
      - false_alarm_rate < 50% (실패 종목 중 절반 미만에서 충족)
    """
    recs = []
    for p in patterns:
        if p["depth"] != 1:
            continue
        if p["lift"] < 1.5:
            continue
        if p["recall"] < 40:
            continue
        if p["n_success"] < 2:
            continue
        fa = p.get("false_alarm_rate")
        if fa is not None and fa >= 50:
            continue

        col     = p["conditions"][0]
        group   = _GROUP.get(col, "기타")
        recs.append({
            "condition"   : col,
            "group"       : group,
            "lift"        : p["lift"],
            "recall"      : p["recall"],
            "precision"   : p["precision"],
            "n_success"   : p["n_success"],
            "false_alarm" : p.get("false_alarm_rate"),
            "action"      : f"filter.py에서 {_group_to_stage(group)} 단계 조건으로 추가 검토",
        })

    return sorted(recs, key=lambda x: -x["lift"])


def _group_to_stage(group: str) -> str:
    return {"추세": "s2(추세)", "타이밍": "s3(타이밍)", "모멘텀": "s4(모멘텀)", "진입": "진입타이밍"}.get(group, group)


# ---------------------------------------------------------------------------
# 5. 리포트 출력
# ---------------------------------------------------------------------------

def print_pattern_report(
    df:        pd.DataFrame,
    max_depth: int   = MAX_DEPTH,
    min_lift:  float = MIN_LIFT,
    min_count: int   = MIN_COUNT,
    min_recall: float = MIN_RECALL,
) -> None:
    total   = len(df)
    n_succ  = int(df["success"].sum())
    base    = df["success"].mean() * 100

    print("\n" + "=" * 65)
    print("  패턴 발굴 리포트")
    print("=" * 65)
    print(f"  분석: {total}건  성공: {n_succ}건  전체 성공률: {base:.1f}%")

    # ── 1. 연속 등장 효과 ───────────────────────────────────────────────────
    print("\n[1] 연속 등장 일수 vs 성공률")
    consec_df = analyze_consecutive(df)
    if consec_df.empty:
        print("  (consecutive_days 데이터 없음 — 스크리닝 재실행 필요)")
    else:
        print(f"  {'연속등장':<10} {'건수':>5} {'성공':>5} {'성공률':>8} {'lift':>7}")
        print("  " + "-" * 38)
        for _, row in consec_df.iterrows():
            lift_str = f"{row['lift']:.2f}" if pd.notna(row['lift']) else "-"
            flag = "  ★" if (pd.notna(row['lift']) and row['lift'] >= 1.3) else ""
            print(
                f"  {row['연속등장']:<10} {row['건수']:>5} {row['성공']:>5} "
                f"{row['성공률']:>7.1f}% {lift_str:>7}{flag}"
            )
        print("  ★ lift ≥ 1.3: 연속 등장이 성공 예측에 유의미")

    # ── 2. 패턴 발굴 ────────────────────────────────────────────────────────
    print(f"\n[2] 공통 패턴 발굴 (lift≥{min_lift}, 성공{min_count}회↑, coverage≥{min_recall*100:.0f}%)")
    raw_patterns = find_patterns(df, max_depth=max_depth, min_lift=min_lift,
                                  min_count=min_count, min_recall=min_recall)

    if not raw_patterns:
        print("  (기준 충족 패턴 없음 — 데이터 더 필요)")
    else:
        patterns = check_coverage(raw_patterns, df)
        print(
            f"  {'패턴':<35} {'성공/전체':>10} {'정밀도':>8} "
            f"{'커버리지':>9} {'lift':>6} {'오경보':>7}"
        )
        print("  " + "-" * 78)
        for p in patterns[:10]:
            cov_badge = "✓전체" if p["covers_all"] else ("✓80%" if p["covers_80pct"] else "    ")
            fa_str    = f"{p['false_alarm_rate']:.0f}%" if p.get("false_alarm_rate") is not None else "-"
            print(
                f"  {p['pattern']:<35} "
                f"{p['n_success']:>4}/{p['n_total']:<5} "
                f"{p['precision']:>7.1f}% "
                f"{p['recall']:>7.1f}% {cov_badge} "
                f"{p['lift']:>6.2f} "
                f"{fa_str:>7}"
            )

    # ── 3. 공통점이 성공 종목 모두에 해당하는지 ─────────────────────────────
    if raw_patterns:
        full_cover = [p for p in check_coverage(raw_patterns, df) if p["covers_all"]]
        print(f"\n[3] 성공 종목 전체 커버 패턴: {len(full_cover)}개")
        if full_cover:
            for p in full_cover[:5]:
                print(f"  ✓ {p['pattern']}  (lift={p['lift']:.2f}, 성공{p['n_success']}건 전부 포함)")
        else:
            print("  (없음 — 일부 성공 종목에만 해당하는 패턴들)")
    else:
        print("\n[3] 전체 커버 패턴: 없음")

    # ── 4. 신규 조건 권고안 ─────────────────────────────────────────────────
    print(f"\n[4] 신규 스크리닝 조건 권고안 (단일 조건, 2회↑ 등장, lift≥1.5, recall≥40%)")
    if raw_patterns:
        enriched = check_coverage(raw_patterns, df)
        recs = recommend_new_conditions(enriched)
        if recs:
            for r in recs:
                fa_str = f"{r['false_alarm']:.0f}%" if r["false_alarm"] is not None else "-"
                print(
                    f"  ★ [{r['group']}] {r['condition']:<22} "
                    f"lift={r['lift']:.2f}  recall={r['recall']:.0f}%  "
                    f"오경보={fa_str}"
                )
                print(f"    → {r['action']}")
        else:
            print("  (권고 기준 충족 패턴 없음)")
    else:
        print("  (패턴 데이터 없음)")

    print("\n  * 최소 50건(성공 10건↑) 이상 축적 후 권고안 신뢰도 높아짐")
    print("=" * 65)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="백테스트 패턴 발굴기")
    parser.add_argument("--min-lift",   type=float, default=MIN_LIFT,
                        help=f"최소 lift (기본값: {MIN_LIFT})")
    parser.add_argument("--min-count",  type=int,   default=MIN_COUNT,
                        help=f"최소 성공 횟수 (기본값: {MIN_COUNT})")
    parser.add_argument("--min-recall", type=float, default=MIN_RECALL,
                        help=f"최소 recall (기본값: {MIN_RECALL})")
    parser.add_argument("--depth",      type=int,   default=MAX_DEPTH,
                        help=f"최대 조건 조합 수 (기본값: {MAX_DEPTH})")
    parser.add_argument("--threshold",  type=float, default=3.0,
                        help="성공 기준 수익률 %% (기본값: 3.0)")
    args = parser.parse_args()

    print("백테스트 데이터 로딩 중...")
    raw_df = load_results()
    if raw_df.empty:
        print("오류: 백테스트 결과가 없습니다. accumulator.py를 먼저 실행하세요.")
        return

    df = _filter_valid(raw_df, threshold=args.threshold)
    if df.empty or df["success"].sum() < 2:
        print(f"오류: 성공 케이스가 2건 미만입니다. 데이터를 더 쌓아주세요.")
        return

    print_pattern_report(
        df,
        max_depth  = args.depth,
        min_lift   = args.min_lift,
        min_count  = args.min_count,
        min_recall = args.min_recall,
    )


if __name__ == "__main__":
    main()
