# 단일 종목 분석 진입점
# OHLCV 수집 → 지표 계산 → 재무 수집 → 신호 생성 → 타점 분석 → 차트 저장 → 리포트 출력

import argparse
import sys

from data.fetcher import get_ohlcv

from indicators.trend    import calc_moving_average, calc_ichimoku, calc_dmi_adx, calc_grid_chart
from indicators.timing   import calc_rsi, calc_macd, calc_stochastic, calc_bollinger, calc_cci, calc_co
from indicators.momentum import calc_volume_surge, calc_psychology_line, calc_disparity
from indicators.pattern  import calc_three_line_break

from analysis.fundamental import get_fundamental
from analysis.signal      import generate_signal
from analysis.chart       import draw_chart
from analysis.report      import print_report
from analysis.targets     import (
    find_support, find_resistance,
    find_buy_points, find_sell_points,
    find_stop_loss, find_target_price,
)
from output.notion_uploader import upload_to_notion, append_analysis_to_page


# ---------------------------------------------------------------------------
# 단계별 실행 헬퍼
# ---------------------------------------------------------------------------

def _step(label: str, fn, *args, **kwargs):
    """fn(*args, **kwargs)를 실행하고 결과를 반환한다.
    예외 발생 시 메시지를 출력하고 None을 반환한다.
    """
    try:
        result = fn(*args, **kwargs)
        return result
    except Exception as e:
        print(f"  [건너뜀] {label}: {e}")
        return None


# ---------------------------------------------------------------------------
# 분석 흐름
# ---------------------------------------------------------------------------

def analyze(
    ticker:            str,
    days:              int  = 120,
    notion:            bool = False,
    market:            str  = "KOSPI",
    append_to_page_id: str | None = None,
) -> None:
    """단일 종목 전체 분석을 순서대로 실행한다."""

    ticker = ticker.strip().upper()
    print(f"\n종목 분석 시작: {ticker}")
    print("=" * 44)

    # ── 1. OHLCV 수집 ────────────────────────────────────────────────────
    print("[1/7] OHLCV 수집 중...")
    df = _step("OHLCV 수집", get_ohlcv, ticker, days=days)
    if df is None or df.empty:
        print(f"  오류: {ticker} 데이터를 가져올 수 없습니다. 종목코드를 확인해주세요.")
        sys.exit(1)
    print(f"  완료: {len(df)}일치 데이터 ({df.index[0].strftime('%Y-%m-%d')} ~ {df.index[-1].strftime('%Y-%m-%d')})")

    # ── 2. 지표 계산 ─────────────────────────────────────────────────────
    print("[2/7] 기술적 지표 계산 중...")
    indicators: dict = {}

    _CALC_SPECS = [
        ("ma",               calc_moving_average),
        ("ichimoku",         calc_ichimoku),
        ("dmi",              calc_dmi_adx),
        ("grid",             calc_grid_chart),
        ("rsi",              calc_rsi),
        ("macd",             calc_macd),
        ("stochastic",       calc_stochastic),
        ("bollinger",        calc_bollinger),
        ("cci",              calc_cci),
        ("co",               calc_co),
        ("volume_surge",     calc_volume_surge),
        ("psychology",       calc_psychology_line),
        ("disparity",        calc_disparity),
        ("three_line_break", calc_three_line_break),
    ]

    for key, fn in _CALC_SPECS:
        result = _step(key, fn, df)
        indicators[key] = result if result is not None else {}

    success_count = sum(1 for v in indicators.values() if v)
    print(f"  완료: {success_count}/{len(_CALC_SPECS)}개 지표 계산")

    # ── 3. 재무 정보 수집 ────────────────────────────────────────────────
    print("[3/7] 재무 정보 수집 중...")
    fund = _step("재무 정보", get_fundamental, ticker)
    if fund is None:
        fund = {}
    filled = sum(1 for v in fund.values() if v is not None and v != [])
    print(f"  완료: {filled}/{len(fund)}개 항목 수집")

    # ── 4. 매매 신호 생성 ────────────────────────────────────────────────
    print("[4/7] 종합 신호 생성 중...")
    signal = _step("신호 생성", generate_signal, indicators)
    if signal is None:
        signal = {"opinion": "N/A", "score": 0, "reasons": [], "signals": []}
    print(f"  완료: {signal.get('opinion')} ({signal.get('score'):.0f}점)")

    # ── 5. 매매 타점 계산 ────────────────────────────────────────────────
    print("[5/7] 매매 타점 계산 중...")
    targets = None
    try:
        support    = find_support(df, indicators)
        resistance = find_resistance(df, indicators)
        buy_result  = find_buy_points(df, indicators, support)
        sell_result = find_sell_points(df, indicators, resistance)
        # find_buy/sell_points 반환값에서 실제 리스트 추출
        buy_pts  = buy_result.get("buy_points",  [])
        sell_pts = sell_result.get("sell_points", [])
        stop_loss  = find_stop_loss(buy_result, df)
        target_prc = find_target_price(buy_result, resistance, df, indicators)

        targets = {
            "support":      support,
            "resistance":   resistance,
            "buy_points":   buy_pts,
            "sell_points":  sell_pts,
            "stop_loss":    stop_loss,
            "target_price": target_prc,
        }
        sl_price = stop_loss.get("stop_loss") if isinstance(stop_loss, dict) else stop_loss
        print(f"  완료: 매수타점 {len(buy_pts)}개 / 매도타점 {len(sell_pts)}개 / 손절 {sl_price}")
    except Exception as e:
        print(f"  [건너뜀] 타점 분석: {e}")

    # ── 6. 차트 생성 ─────────────────────────────────────────────────────
    print("[6/7] 차트 생성 중...")
    chart_path = _step("차트 생성", draw_chart, df, ticker, targets)
    if chart_path:
        print(f"  완료: {chart_path}")
    else:
        print("  건너뜀: 차트 생성 실패")

    # ── 7. 리포트 출력 ───────────────────────────────────────────────────
    print("[7/7] 리포트 생성 중...")
    print()
    _step("리포트 출력", print_report, ticker, signal, fund, chart_path, targets)

    # ── 8. Notion 업로드 ─────────────────────────────────────────────────
    if append_to_page_id:
        # 스크리닝 페이지 내부에 분석 블록 직접 추가
        print("[Notion] 스크리닝 페이지에 분석 내용 추가 중...")
        append_analysis_to_page(
            page_id=append_to_page_id,
            signal=signal, fundamental=fund,
            targets=targets, chart_path=chart_path,
            market=market, ticker=ticker,
        )
        print("  완료: 스크리닝 페이지에 분석 내용 추가됨")

    elif notion:
        print("[Notion] 분석 DB에 업로드 중...")
        try:
            import FinanceDataReader as fdr
            df_list = fdr.StockListing("KRX")
            row = df_list[df_list["Code"] == ticker]
            name = str(row["Name"].iloc[0]) if not row.empty else ticker
        except Exception:
            name = ticker

        page_url = upload_to_notion(
            ticker=ticker, name=name,
            signal=signal, fundamental=fund,
            targets=targets, chart_path=chart_path,
            market=market,
        )
        if page_url:
            print(f"  완료: {page_url}")
        else:
            print("  실패: .env 설정을 확인하세요")


# ---------------------------------------------------------------------------
# CLI 진입점
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="한국 주식 단일 종목 분석기",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python analyze.py --ticker 005930
  python analyze.py --ticker 000660 --days 180
  python analyze.py               # 실행 후 종목코드 직접 입력
        """,
    )
    parser.add_argument(
        "--ticker", "-t",
        type=str,
        default=None,
        help="분석할 종목 코드 (예: 005930)",
    )
    parser.add_argument(
        "--days", "-d",
        type=int,
        default=120,
        help="OHLCV 조회 기간 (기본값: 120일)",
    )
    parser.add_argument(
        "--notion",
        action="store_true",
        help="분석 완료 후 Notion에 자동 업로드",
    )
    args = parser.parse_args()

    ticker = args.ticker
    if not ticker:
        try:
            ticker = input("종목 코드를 입력하세요: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n취소됐습니다.")
            sys.exit(0)

    if not ticker:
        print("종목 코드가 입력되지 않았습니다.")
        sys.exit(1)

    analyze(ticker, days=args.days, notion=args.notion)


if __name__ == "__main__":
    main()
