"""backtest/auto_check.py

5 거래일 간격 자동 백테스트 + 패턴 분석 + filter_config 갱신 실행기.

마지막 실행일을 backtest/.last_check 에 저장하고,
5 거래일이 경과했으면 자동으로 아래 순서를 실행한다:
  1. accumulator   — 신규 (종목 × horizon) 조합 주가 조회 및 누적
  2. analyzer      — 조건별 lift, 점수-수익률 상관관계
  3. pattern_miner — 공통 패턴 발굴 + 신규 조건 권고
  4. apply         — 권고안 → filter_config.json 자동 반영 (screener/filter.py 에서 로드)

사용법:
    python backtest/auto_check.py              # 5일 조건 확인 후 실행
    python backtest/auto_check.py --force      # 조건 무시하고 강제 실행
    python backtest/auto_check.py --days 3     # 3일 간격으로 변경
    python backtest/auto_check.py --dry-run    # apply 단계를 dry-run으로 (파일 변경 없음)
    python backtest/auto_check.py --threshold 3.0 --horizon 1 2 3 5 10
"""

from __future__ import annotations

import sys
import io
# Windows cp949 터미널에서 유니코드 출력 오류 방지
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import argparse
from datetime import datetime, timedelta
from pathlib import Path

LAST_CHECK_FILE = Path("backtest/.last_check")
DEFAULT_INTERVAL = 5   # 거래일 기준 (영업일만 카운트)


# ---------------------------------------------------------------------------
# 마지막 실행일 관리
# ---------------------------------------------------------------------------

def _is_weekday(dt: datetime) -> bool:
    return dt.weekday() < 5


def _trading_days_since(date_str: str) -> int:
    """date_str 이후 오늘까지의 거래일(평일) 수를 반환한다."""
    past = datetime.strptime(date_str, "%Y-%m-%d")
    today = datetime.today()
    count = 0
    cur = past + timedelta(days=1)
    while cur.date() <= today.date():
        if _is_weekday(cur):
            count += 1
        cur += timedelta(days=1)
    return count


def load_last_check() -> str | None:
    """마지막 실행일(YYYY-MM-DD)을 반환한다. 없으면 None."""
    if not LAST_CHECK_FILE.exists():
        return None
    try:
        return LAST_CHECK_FILE.read_text().strip()
    except Exception:
        return None


def save_last_check() -> None:
    LAST_CHECK_FILE.parent.mkdir(parents=True, exist_ok=True)
    LAST_CHECK_FILE.write_text(datetime.today().strftime("%Y-%m-%d"))


def should_run(interval: int) -> tuple[bool, str]:
    """실행 여부와 이유를 반환한다."""
    last = load_last_check()
    if last is None:
        return True, "최초 실행"
    elapsed = _trading_days_since(last)
    if elapsed >= interval:
        return True, f"마지막 실행({last}) 이후 {elapsed} 거래일 경과"
    remaining = interval - elapsed
    return False, f"마지막 실행({last}) 이후 {elapsed} 거래일 경과 (아직 {remaining}일 남음)"


# ---------------------------------------------------------------------------
# 단계별 실행
# ---------------------------------------------------------------------------

def run_accumulator(horizons: list[int], threshold: float, max_date: str | None = None) -> None:
    print("\n" + "─" * 50)
    print("  [STEP 1] 누적 백테스트 실행 (accumulator)")
    print("─" * 50)
    from accumulator import run as acc_run
    acc_run(horizons=horizons, threshold=threshold, max_date=max_date)


def run_analyzer(threshold: float) -> None:
    print("\n" + "─" * 50)
    print("  [STEP 2] 선별력 분석 (analyzer)")
    print("─" * 50)
    from analyzer import load_results, _filter_valid, print_report
    raw_df = load_results()
    if raw_df.empty:
        print("  데이터 없음 — 스킵")
        return
    df = _filter_valid(raw_df, threshold=threshold)
    if df.empty:
        print("  유효 데이터 없음 — 스킵")
        return
    print_report(df, threshold=threshold, min_samples=3)


def run_pattern_miner(threshold: float) -> None:
    print("\n" + "─" * 50)
    print("  [STEP 3] 패턴 발굴 (pattern_miner)")
    print("─" * 50)
    from analyzer import load_results, _filter_valid
    from pattern_miner import print_pattern_report
    raw_df = load_results()
    if raw_df.empty:
        print("  데이터 없음 — 스킵")
        return
    df = _filter_valid(raw_df, threshold=threshold)
    if df.empty or int(df["success"].sum()) < 2:
        print(f"  성공 케이스 2건 미만 — 스킵 (현재 {int(df['success'].sum()) if not df.empty else 0}건)")
        return
    print_pattern_report(df)


def run_apply(threshold: float, dry_run: bool = False, trade_type: str = "swing") -> None:
    print("\n" + "─" * 50)
    print("  [STEP 4] 권고안 → filter_config.json 반영 (apply)")
    print("─" * 50)
    from apply import run as apply_run
    apply_run(threshold=threshold, dry_run=dry_run, trade_type=trade_type)


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def run(
    force:      bool       = False,
    interval:   int        = DEFAULT_INTERVAL,
    horizons:   list[int]  = None,
    threshold:  float      = 3.0,
    dry_run:    bool       = False,
    trade_type: str        = "swing",
    max_date:   str | None = None,
) -> None:
    if horizons is None:
        horizons = [1, 2, 3, 5, 10]

    print("=" * 50)
    print("  자동 백테스트 & 패턴 분석")
    print("=" * 50)

    ok, reason = should_run(interval)

    if force:
        print(f"  강제 실행 모드 (--force)")
    elif ok:
        print(f"  실행 조건 충족: {reason}")
    else:
        print(f"  실행 조건 미충족: {reason}")
        print("  --force 옵션으로 강제 실행할 수 있습니다.")
        return

    try:
        run_accumulator(horizons, threshold, max_date=max_date)
        run_analyzer(threshold)
        run_pattern_miner(threshold)
        run_apply(threshold, dry_run=dry_run, trade_type=trade_type)
        save_last_check()
        print("\n" + "=" * 50)
        print("  자동 분석 완료")
        print(f"  다음 자동 실행: {interval} 거래일 후")
        print("=" * 50)
    except Exception as e:
        print(f"\n[오류] 자동 분석 중 오류 발생: {e}")
        raise


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="5거래일 간격 자동 백테스트 + 패턴 분석",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python backtest/auto_check.py
  python backtest/auto_check.py --force
  python backtest/auto_check.py --days 3 --threshold 3.0
  python backtest/auto_check.py --force --horizon 1 2 3 5
        """,
    )
    parser.add_argument("--force", "-f", action="store_true",
                        help="5일 조건 무시하고 강제 실행")
    parser.add_argument("--dry-run", "-n", action="store_true",
                        help="apply 단계를 dry-run으로 실행 (filter_config.json 변경 없음)")
    parser.add_argument("--days", "-d", type=int, default=DEFAULT_INTERVAL,
                        help=f"실행 간격 (거래일, 기본값: {DEFAULT_INTERVAL})")
    parser.add_argument("--horizon", "-H", type=int, nargs="+",
                        default=[1, 2, 3, 5, 10],
                        help="검증할 거래일 목록 (기본값: 1 2 3 5 10)")
    parser.add_argument("--threshold", "-t", type=float, default=3.0,
                        help="성공 기준 수익률 %% (기본값: 3.0)")
    parser.add_argument("--max-date", type=str, default=None,
                        help="백테스트 검증 최대 날짜 (YYYY-MM-DD, 기본값: 오늘)")
    args = parser.parse_args()

    run(
        force     = args.force,
        interval  = args.days,
        horizons  = sorted(set(args.horizon)),
        threshold = args.threshold,
        dry_run   = args.dry_run,
        max_date  = args.max_date,
    )


if __name__ == "__main__":
    main()
