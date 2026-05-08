"""backtest/accumulator.py

멀티 기간 백테스트 누적기.

screening_log.csv 의 모든 날짜에 대해 1~N 거래일 후 수익률을 계산하고
backtest/results/accumulated.csv 에 누적 저장한다.

이미 계산된 (ticker, screening_date, horizon) 조합은 스킵하므로
매일 실행해도 안전하다 (idempotent).

데이터 증가 방식:
    스크리닝 1회 (50종목) × horizon 5 → 250행 추가
    매일 실행 → 데이터가 빠르게 쌓임

사용법:
    python backtest/accumulator.py
    python backtest/accumulator.py --horizon 5 --threshold 3.0
"""

from __future__ import annotations

import argparse
import signal
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from pykrx import stock


# ---------------------------------------------------------------------------
# pykrx 호출 타임아웃 래퍼
# ---------------------------------------------------------------------------

class _TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _TimeoutError()


def _get_ohlcv_with_timeout(date_fmt: str, ticker: str, seconds: int = 10):
    """pykrx get_market_ohlcv를 타임아웃 포함해 호출한다."""
    old = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(seconds)
    try:
        return stock.get_market_ohlcv(date_fmt, date_fmt, ticker)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)

from validator import CONDITION_COLS


# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

ACCUMULATED_CSV = Path("backtest/results/accumulated.csv")
SCREENING_LOG   = Path("data/screening_log.csv")

# 기본 horizon 목록 (N 거래일 후)
DEFAULT_HORIZONS = [1, 2, 3, 5, 10]


# ---------------------------------------------------------------------------
# 날짜 유틸
# ---------------------------------------------------------------------------

def _is_weekday(dt: datetime) -> bool:
    return dt.weekday() < 5


def _advance_trading_days(start: str, n: int) -> str:
    """start 날짜에서 n 거래일(평일) 후의 날짜를 반환한다.

    주말만 건너뜀 (공휴일은 미적용 — pykrx 조회 시 실제 거래일로 보정).
    """
    dt = datetime.strptime(start, "%Y-%m-%d")
    count = 0
    while count < n:
        dt += timedelta(days=1)
        if _is_weekday(dt):
            count += 1
    return dt.strftime("%Y-%m-%d")


def _today() -> str:
    return datetime.today().strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# 주가 조회 (pykrx)
# ---------------------------------------------------------------------------

def _get_close(ticker: str, date_str: str, lookback: int = 5) -> tuple[float | None, str | None]:
    """date_str 당일 또는 이전 lookback 평일 내 가장 가까운 거래일 종가를 반환한다."""
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    for i in range(lookback):
        candidate = (dt - timedelta(days=i)).strftime("%Y-%m-%d")
        date_fmt  = candidate.replace("-", "")
        try:
            df = _get_ohlcv_with_timeout(date_fmt, ticker, seconds=10)
            if df is not None and not df.empty:
                price = float(df["종가"].iloc[-1])
                if price > 0:
                    return price, candidate
        except (_TimeoutError, Exception):
            pass
    return None, None


# ---------------------------------------------------------------------------
# 스크리닝 로그 읽기
# ---------------------------------------------------------------------------

def load_screening_log() -> pd.DataFrame:
    """data/screening_log.csv 를 읽어 반환한다. 없으면 빈 DataFrame."""
    if not SCREENING_LOG.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(SCREENING_LOG, dtype={"ticker": str})
    except Exception as e:
        print(f"  [경고] screening_log.csv 읽기 실패: {e}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# 누적 파일 관리
# ---------------------------------------------------------------------------

def load_accumulated() -> pd.DataFrame:
    """accumulated.csv 를 읽어 반환한다. 없으면 빈 DataFrame."""
    if not ACCUMULATED_CSV.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(ACCUMULATED_CSV, dtype={"ticker": str})
    except Exception as e:
        print(f"  [경고] accumulated.csv 읽기 실패: {e}")
        return pd.DataFrame()


def _save_accumulated(df: pd.DataFrame) -> None:
    ACCUMULATED_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ACCUMULATED_CSV, index=False, encoding="utf-8-sig")


def _already_done(done_set: set, ticker: str, screening_date: str, horizon: int) -> bool:
    return (ticker, screening_date, horizon) in done_set


# ---------------------------------------------------------------------------
# 메인 실행
# ---------------------------------------------------------------------------

def run(
    horizons:  list[int]    = DEFAULT_HORIZONS,
    threshold: float        = 3.0,
    max_date:  str | None   = None,
) -> None:
    today = max_date if max_date else _today()

    # ── 스크리닝 로그 로드 ─────────────────────────────────────────────────
    log_df = load_screening_log()
    if log_df.empty:
        print("오류: data/screening_log.csv 가 없습니다. 먼저 스크리닝을 실행하세요.")
        return

    screening_dates = sorted(log_df["screening_date"].unique())
    print(f"스크리닝 날짜: {len(screening_dates)}개  |  종목 수: {len(log_df)}행")
    print(f"horizon: {horizons}  |  성공 기준: +{threshold}%")
    if max_date:
        print(f"최대 검증일: {max_date} (지정됨)")

    # ── 기존 누적 데이터 로드 → 이미 완료된 조합 파악 ────────────────────
    acc_df = load_accumulated()
    if acc_df.empty:
        done_set: set[tuple] = set()
    else:
        done_set = set(
            zip(acc_df["ticker"], acc_df["screening_date"], acc_df["horizon"])
        )
    print(f"기존 누적: {len(acc_df)}행  |  완료 조합: {len(done_set)}개\n")

    new_rows: list[dict] = []
    skipped = total_pairs = 0

    for screening_date in screening_dates:
        day_df = log_df[log_df["screening_date"] == screening_date]

        for horizon in horizons:
            verify_date = _advance_trading_days(screening_date, horizon)

            # 검증일이 기준일보다 미래면 스킵
            if verify_date > today:
                continue

            for _, row in day_df.iterrows():
                ticker = str(row["ticker"])
                total_pairs += 1

                if _already_done(done_set, ticker, screening_date, horizon):
                    skipped += 1
                    continue

                # 기준가 (스크리닝일 종가)
                base_price, actual_base = _get_close(ticker, screening_date)
                # 검증가 (horizon일 후 종가)
                curr_price, actual_curr = _get_close(ticker, verify_date)

                if base_price and curr_price:
                    return_pct = (curr_price - base_price) / base_price * 100
                    result     = "✅ 성공" if return_pct >= threshold else "❌ 실패"
                else:
                    return_pct = None
                    result     = "⏳ 데이터없음"

                new_row: dict = {
                    "ticker"          : ticker,
                    "name"            : str(row.get("name", ticker)),
                    "screening_date"  : screening_date,
                    "verify_date"     : verify_date,
                    "actual_base_date": actual_base,
                    "actual_curr_date": actual_curr,
                    "horizon"         : horizon,
                    "base_price"      : base_price,
                    "current_price"   : curr_price,
                    "return_pct"      : round(return_pct, 4) if return_pct is not None else None,
                    "result"          : result,
                    "threshold"       : threshold,
                    "total_score"     : int(row["total_score"]) if pd.notna(row.get("total_score")) else None,
                    "timing"          : "즉시가능" if row.get("entry_near_support") else "대기중",
                    "pass_stage"      : (
                        "전통과" if (
                            bool(row.get("stage2")) and bool(row.get("stage3")) and bool(row.get("stage4"))
                        ) else "부분"
                    ),
                }

                # 조건 플래그 추가
                for col in CONDITION_COLS:
                    if col in row.index and pd.notna(row[col]):
                        new_row[col] = int(row[col]) if col.endswith("_score") else bool(row[col])
                    else:
                        new_row[col] = None

                new_rows.append(new_row)
                done_set.add((ticker, screening_date, horizon))

            # 날짜 × horizon 진행 출력
            new_in_batch = sum(
                1 for r in new_rows
                if r["screening_date"] == screening_date and r["horizon"] == horizon
            )
            if new_in_batch > 0:
                print(
                    f"  [{screening_date}] +{horizon}일({verify_date})  "
                    f"신규 {new_in_batch}건",
                    flush=True,
                )

    # ── 저장 ──────────────────────────────────────────────────────────────
    if new_rows:
        new_df = pd.DataFrame(new_rows)
        combined = pd.concat([acc_df, new_df], ignore_index=True) if not acc_df.empty else new_df
        _save_accumulated(combined)

        success = new_df[new_df["result"] == "✅ 성공"]
        valid   = new_df[new_df["return_pct"].notna()]
        acc_pct = len(success) / len(valid) * 100 if len(valid) else 0
        avg_ret = valid["return_pct"].mean() if len(valid) else 0

        print(f"\n신규 추가: {len(new_rows)}행  (스킵: {skipped}건 / 전체: {total_pairs}건)")
        print(f"신규 성공률: {len(success)}/{len(valid)} = {acc_pct:.1f}%  |  평균수익률: {avg_ret:+.2f}%")
        print(f"누적 총계: {len(acc_df) + len(new_rows)}행")
        print(f"저장 완료: {ACCUMULATED_CSV}")
    else:
        print(f"\n신규 추가 없음 (스킵: {skipped}건). 모든 조합이 이미 계산되었습니다.")
        print(f"현재 누적: {len(acc_df)}행")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="멀티 기간 백테스트 누적기",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python backtest/accumulator.py
  python backtest/accumulator.py --horizon 1 2 3 5 10
  python backtest/accumulator.py --threshold 3.0
        """,
    )
    parser.add_argument(
        "--horizon", "-H",
        type=int,
        nargs="+",
        default=DEFAULT_HORIZONS,
        help=f"검증할 거래일 목록 (기본값: {DEFAULT_HORIZONS})",
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=3.0,
        help="성공 판정 수익률 임계값 %% (기본값: 3.0)",
    )
    args = parser.parse_args()
    run(horizons=sorted(set(args.horizon)), threshold=args.threshold)


if __name__ == "__main__":
    main()
