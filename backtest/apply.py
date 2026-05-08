"""backtest/apply.py

백테스트 분석 결과 → filter_config.json 자동 반영기.

수행 작업:
  1. accumulated.csv + backtest_*.csv 로드
  2. recommend_thresholds()  → s2/s3/s4 임계값 갱신
  3. condition_lift()        → lift 기반 조건 가중치 갱신
       lift >= WEIGHT_HIGH_LIFT  → weight 2 (강한 선별력)
       lift <  WEIGHT_LOW_LIFT   → weight 0 (역효과, 비활성화)
       else                       → weight 1 (기본)
  4. 변경 사항은 change_log 에 기록

안전장치:
  - 최소 샘플 수(기본 50) 미달 시 임계값 변경 안 함
  - 가중치는 더 낮은 기준(기본 20) 적용 (단순 우선순위 참고용)
  - --dry-run: 변경 내용 출력만, 파일 쓰기 없음

사용법:
  python backtest/apply.py
  python backtest/apply.py --dry-run
  python backtest/apply.py --min-samples 30 --threshold 3.0
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# sys.path 설정 — 어느 위치에서 실행해도 analyzer.py 임포트 가능하게
_ROOT   = Path(__file__).parent.parent   # stock-screener/
_BT_DIR = Path(__file__).parent          # stock-screener/backtest/
for _p in [str(_ROOT), str(_BT_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

_CONFIG_PATH = _ROOT / "filter_config.json"

# ── 파라미터 ────────────────────────────────────────────────────────────────
MIN_SAMPLES_THRESHOLD = 50    # 임계값 변경에 필요한 최소 샘플 수
MIN_SAMPLES_WEIGHT    = 20    # 가중치 변경에 필요한 최소 샘플 수
WEIGHT_HIGH_LIFT      = 1.5   # lift 이상 → weight 2
WEIGHT_LOW_LIFT       = 0.8   # lift 미만 → weight 0


# ---------------------------------------------------------------------------
# config 읽기 / 쓰기
# ---------------------------------------------------------------------------

def _load_config() -> dict:
    if _CONFIG_PATH.exists():
        try:
            with _CONFIG_PATH.open(encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"  [경고] filter_config.json 읽기 실패: {e} — 기본값 사용")
    return {
        "thresholds":        {"s2": 2, "s3": 3, "s4": 2},
        "condition_weights": {},
        "change_log":        [],
    }


def _save_config(cfg: dict) -> None:
    with _CONFIG_PATH.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 핵심 로직
# ---------------------------------------------------------------------------

def compute_updates(
    df,
    threshold:         float = 3.0,
    min_samples_thr:   int   = MIN_SAMPLES_THRESHOLD,
    min_samples_wt:    int   = MIN_SAMPLES_WEIGHT,
) -> dict:
    """분석 결과로부터 갱신할 항목을 계산해 반환한다.

    Returns:
        {
          "new_thresholds":        {"s2": int, "s3": int, "s4": int},
          "new_weights":           {"condition_name": int, ...},
          "threshold_skip_reason": str | None,  # 샘플 부족 시 사유
        }
    """
    from analyzer import recommend_thresholds, condition_lift

    n = len(df)

    # ── 1. 임계값 ────────────────────────────────────────────────────────────
    threshold_skip = None
    new_thresholds = None

    if n < min_samples_thr:
        threshold_skip = f"샘플 {n}건 < 최소 {min_samples_thr}건 — 임계값 변경 보류"
    else:
        recs = recommend_thresholds(df)
        if recs:
            new_thresholds = {r["stage"]: r["recommended"] for r in recs}

    # ── 2. 가중치 ────────────────────────────────────────────────────────────
    new_weights: dict[str, int] = {}

    if n >= min_samples_wt:
        lift_df = condition_lift(df, min_samples=5)
        for _, row in lift_df.iterrows():
            lift = row.get("lift")
            if lift is None:
                continue
            cond = row["condition"]
            if lift >= WEIGHT_HIGH_LIFT:
                new_weights[cond] = 2
            elif lift < WEIGHT_LOW_LIFT:
                new_weights[cond] = 0
            # else: 기본값(1) — config에 기록하지 않음

    return {
        "new_thresholds":        new_thresholds,
        "new_weights":           new_weights,
        "threshold_skip_reason": threshold_skip,
        "n_samples":             n,
    }


def apply_updates(
    updates: dict,
    cfg:     dict,
    dry_run: bool = False,
) -> tuple[dict, list[str]]:
    """updates를 cfg에 병합하고 변경 요약 로그를 반환한다.

    Returns: (updated_cfg, change_summary_lines)
    """
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    changes: list[str] = []

    # ── 임계값 반영 ──────────────────────────────────────────────────────────
    if updates["threshold_skip_reason"]:
        changes.append(f"⚠  임계값: {updates['threshold_skip_reason']}")
    elif updates["new_thresholds"]:
        for stage, rec_val in updates["new_thresholds"].items():
            cur_val = cfg["thresholds"].get(stage, "?")
            if cur_val != rec_val:
                changes.append(
                    f"✓  임계값 변경: {stage} {cur_val} → {rec_val}"
                    f"  (샘플 {updates['n_samples']}건 기반)"
                )
                if not dry_run:
                    cfg["thresholds"][stage] = rec_val
                    cfg.setdefault("change_log", []).append({
                        "ts":      now,
                        "type":    "threshold",
                        "field":   stage,
                        "from":    cur_val,
                        "to":      rec_val,
                        "samples": updates["n_samples"],
                    })
            else:
                changes.append(f"–  임계값 유지: {stage} = {cur_val}")

    # ── 가중치 반영 ──────────────────────────────────────────────────────────
    if updates["new_weights"]:
        old_weights = cfg.get("condition_weights", {})
        for cond, new_wt in updates["new_weights"].items():
            old_wt = old_weights.get(cond, 1)
            if old_wt != new_wt:
                changes.append(
                    f"✓  가중치 변경: {cond} {old_wt} → {new_wt}"
                )
                if not dry_run:
                    cfg.setdefault("condition_weights", {})[cond] = new_wt
                    cfg.setdefault("change_log", []).append({
                        "ts":      now,
                        "type":    "weight",
                        "field":   cond,
                        "from":    old_wt,
                        "to":      new_wt,
                        "samples": updates["n_samples"],
                    })
            else:
                changes.append(f"–  가중치 유지: {cond} = {new_wt}")
    else:
        if updates["n_samples"] < MIN_SAMPLES_WEIGHT:
            changes.append(
                f"⚠  가중치: 샘플 {updates['n_samples']}건 < 최소 {MIN_SAMPLES_WEIGHT}건 — 변경 보류"
            )
        else:
            changes.append("–  가중치 변경 없음 (모든 조건 lift 정상 범위)")

    if not dry_run:
        cfg["updated_at"]       = now
        cfg["based_on_samples"] = updates["n_samples"]

    return cfg, changes


# ---------------------------------------------------------------------------
# 진입점
# ---------------------------------------------------------------------------

def run(
    threshold:       float = 3.0,
    min_samples_thr: int   = MIN_SAMPLES_THRESHOLD,
    min_samples_wt:  int   = MIN_SAMPLES_WEIGHT,
    dry_run:         bool  = False,
    trade_type:      str   = "swing",
) -> None:
    """백테스트 결과를 분석해 filter_config.json을 갱신하고 Notion에 기록한다.

    Args:
        trade_type: "swing" | "intraday" — Notion 기준이력 DB 매매유형 구분
    """
    from analyzer import load_results, _filter_valid

    print("\n" + "─" * 55)
    print("  [APPLY] 백테스트 권고 → filter_config.json 반영")
    if dry_run:
        print("  ※ dry-run 모드 — 파일은 변경되지 않습니다.")
    print("─" * 55)

    raw_df = load_results()
    if raw_df.empty:
        print("  데이터 없음 — 스킵")
        return

    df = _filter_valid(raw_df, threshold=threshold)
    if df.empty:
        print("  유효 데이터 없음 — 스킵")
        return

    print(f"  분석 대상: {len(df)}건  성공률: {df['success'].mean()*100:.1f}%")

    updates = compute_updates(
        df,
        threshold=threshold,
        min_samples_thr=min_samples_thr,
        min_samples_wt=min_samples_wt,
    )

    cfg = _load_config()
    prev_log_len = len(cfg.get("change_log", []))

    cfg, changes = apply_updates(updates, cfg, dry_run=dry_run)

    print("\n  변경 사항:")
    for line in changes:
        print(f"    {line}")

    if not dry_run:
        _save_config(cfg)
        print(f"\n  → {_CONFIG_PATH} 갱신 완료")

        # 이번 실행에서 새로 추가된 change_log 항목만 Notion에 업로드
        new_entries = cfg.get("change_log", [])[prev_log_len:]
        if new_entries:
            from notion_criteria_uploader import upload_criteria_changes
            upload_criteria_changes(new_entries, trade_type=trade_type)
    else:
        print("\n  (dry-run: 실제 저장 안 함)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="백테스트 권고안 → filter_config.json 자동 반영",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python backtest/apply.py                # 실제 반영
  python backtest/apply.py --dry-run      # 미리보기 (파일 변경 없음)
  python backtest/apply.py --min-samples 30
        """,
    )
    parser.add_argument("--dry-run", "-n", action="store_true",
                        help="변경 내용만 출력, 파일 저장 안 함")
    parser.add_argument("--threshold", "-t", type=float, default=3.0,
                        help="성공 기준 수익률 %% (기본값: 3.0)")
    parser.add_argument("--min-samples", type=int, default=MIN_SAMPLES_THRESHOLD,
                        help=f"임계값 변경 최소 샘플 수 (기본값: {MIN_SAMPLES_THRESHOLD})")
    parser.add_argument("--min-weight-samples", type=int, default=MIN_SAMPLES_WEIGHT,
                        help=f"가중치 변경 최소 샘플 수 (기본값: {MIN_SAMPLES_WEIGHT})")
    parser.add_argument("--trade-type", choices=["swing", "intraday"], default="swing",
                        help="Notion 기준이력 DB 매매유형 구분 (기본값: swing)")
    args = parser.parse_args()

    run(
        threshold       = args.threshold,
        min_samples_thr = args.min_samples,
        min_samples_wt  = args.min_weight_samples,
        dry_run         = args.dry_run,
        trade_type      = args.trade_type,
    )


if __name__ == "__main__":
    main()
