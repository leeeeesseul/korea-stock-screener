# 스크리닝 필터 모듈
# 계산된 지표를 기반으로 조건에 맞는 종목을 걸러내는 로직을 담당한다.
# 4단계(기본→추세→타이밍→모멘텀·패턴)로 종목을 순차 필터링한다.
#
# 임계값·조건 가중치는 filter_config.json (프로젝트 루트) 에서 읽는다.
# backtest/apply.py 가 분석 결과를 바탕으로 이 파일을 자동 갱신한다.

import json
from pathlib import Path

import pandas as pd

from data.fetcher import get_ohlcv, get_market_cap, is_valid_ticker


# ---------------------------------------------------------------------------
# filter_config.json 로드 (모듈 임포트 시 1회)
# ---------------------------------------------------------------------------

def _load_filter_config() -> dict:
    """프로젝트 루트의 filter_config.json 을 읽어 반환한다. 없으면 기본값."""
    cfg_path = Path(__file__).parent.parent / "filter_config.json"
    if cfg_path.exists():
        try:
            with cfg_path.open(encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"thresholds": {"s2": 2, "s3": 3, "s4": 2}, "condition_weights": {}}


_CFG = _load_filter_config()

# 임계값
_S2_MIN: int = _CFG.get("thresholds", {}).get("s2", 2)
_S3_MIN: int = _CFG.get("thresholds", {}).get("s3", 3)
_S4_MIN: int = _CFG.get("thresholds", {}).get("s4", 2)

# 조건 가중치 (기록 없으면 1)
_WEIGHTS: dict[str, int] = _CFG.get("condition_weights", {})

from indicators.trend   import calc_moving_average, calc_ichimoku, calc_dmi_adx, calc_grid_chart
from indicators.timing  import calc_rsi, calc_macd, calc_stochastic, calc_bollinger, calc_cci, calc_co
from indicators.momentum import calc_volume_surge, calc_psychology_line, calc_disparity
from indicators.pattern  import calc_three_line_break, calc_pnf, calc_reverse_clock


# ---------------------------------------------------------------------------
# 내부: 단일 종목 지표 계산
# ---------------------------------------------------------------------------

def _calc_all(ticker: str, days: int) -> dict | None:
    """OHLCV를 받아 모든 지표를 계산하고 dict로 반환한다. 실패 시 None."""
    df  = get_ohlcv(ticker, days=days)
    cap = get_market_cap(ticker)

    if df is None or df.empty:
        return None

    # 최근 거래량 (직전 영업일)
    last_volume = int(df["거래량"].iloc[-1])

    try:
        ma   = calc_moving_average(df)
        ic   = calc_ichimoku(df)
        dmi  = calc_dmi_adx(df)
        grid = calc_grid_chart(df)

        rsi  = calc_rsi(df)
        macd = calc_macd(df)
        sto  = calc_stochastic(df)
        bb   = calc_bollinger(df)
        cci  = calc_cci(df)
        co   = calc_co(df)

        vs   = calc_volume_surge(df)
        pl   = calc_psychology_line(df)
        dp   = calc_disparity(df)
        tlb  = calc_three_line_break(df)
        pnf  = calc_pnf(df)
        rc   = calc_reverse_clock(df)
    except Exception:
        return None

    # ── 진입 타이밍: 현재가가 주요 지지선 근처(3% 이내)이고 반등 중인지 확인 ──
    # 조건 1: 지지선과 이격 3% 이내 (기존 5% → 3% 강화)
    # 조건 2: 현재가 >= 지지선 (지지선 위에 있어야 함 — 뚫고 내려가는 중 제외)
    # 조건 3: 종가 > 시가 (당일 양봉 — 반등 확인)
    close   = float(df["종가"].iloc[-1])
    open_   = float(df["시가"].iloc[-1])
    ma20    = ma.get("ma20")  or 0
    ma60    = ma.get("ma60")  or 0
    bb_lo   = bb.get("lower") or 0
    is_bullish = close > open_

    def _near(val: float, thr: float = 0.03) -> bool:
        return bool(
            val and val > 0
            and abs(close - val) / val <= thr   # 3% 이내
            and close >= val                    # 지지선 위에 있어야 함
            and is_bullish                      # 당일 양봉 (반등 확인)
        )

    entry_near_ma20    = _near(ma20)
    entry_near_ma60    = _near(ma60)
    entry_near_bb_low  = _near(bb_lo)
    entry_near_support = entry_near_ma20 or entry_near_ma60 or entry_near_bb_low

    return {
        "volume": last_volume,
        "market_cap": cap,
        # ── 추세 ──────────────────────────────────────────
        "ma_aligned":        ma.get("is_aligned", False),
        "ichimoku_ok":       ic.get("above_cloud", False) and ic.get("tenkan_gt_kijun", False),
        "adx_ok":            dmi.get("is_trending_up", False),
        "grid_ok":           (grid.get("above_count") or 0) >= 4,
        # ── 타이밍 ────────────────────────────────────────
        "rsi_ok":            rsi.get("in_zone", False),
        "macd_ok":           macd.get("golden_cross", False) or macd.get("hist_increasing", False),
        "stoch_ok":          sto.get("golden_cross", False),
        "bb_ok":             bb.get("squeeze", False) or bb.get("breakout_up", False),
        "cci_ok":            cci.get("oversold_bounce", False),
        "co_ok":             co.get("zero_cross_up", False),
        # ── 모멘텀·패턴 ───────────────────────────────────
        "surge_ok":          vs.get("is_surge", False),
        "psych_ok":          pl.get("in_zone", False),
        "disparity_ok":      dp.get("in_zone", False),
        "tlb_ok":            tlb.get("is_reversal_to_up", False),
        "pnf_ok":            pnf.get("double_top_breakout", False),
        "rc_ok":             rc.get("is_buy_phase", False),
        # ── 진입 타이밍 ───────────────────────────────────
        "entry_near_ma20"   : entry_near_ma20,
        "entry_near_ma60"   : entry_near_ma60,
        "entry_near_bb_low" : entry_near_bb_low,
        "entry_near_support": entry_near_support,
    }


# ---------------------------------------------------------------------------
# 내부: 4단계 필터 적용
# ---------------------------------------------------------------------------

def _w(cond_name: str) -> int:
    """조건 이름에 대응하는 가중치를 반환한다 (기본값 1)."""
    return _WEIGHTS.get(cond_name, 1)


def _apply_stages(row: dict) -> dict:
    """지표 dict를 받아 4단계 통과 여부와 점수를 계산한다.

    임계값과 조건 가중치는 filter_config.json (backtest/apply.py 가 자동 갱신)
    에서 읽은 모듈 상수(_S2_MIN, _S3_MIN, _S4_MIN, _WEIGHTS)를 사용한다.
    """

    # 1단계: 기본 조건 (전부 통과해야 함)
    cap = row.get("market_cap") or 0
    s1 = (
        row["volume"] >= 100_000          # 거래량 10만주 이상
        and cap >= 50_000_000_000          # 시가총액 500억 이상
    )

    # 2단계: 추세 (가중치 합산 후 _S2_MIN 이상)
    s2_score = (
        int(bool(row["ma_aligned"]))   * _w("ma_aligned")
        + int(bool(row["ichimoku_ok"])) * _w("ichimoku_ok")
        + int(bool(row["adx_ok"]))      * _w("adx_ok")
        + int(bool(row["grid_ok"]))     * _w("grid_ok")
    )
    s2 = s2_score >= _S2_MIN

    # 3단계: 타이밍 (가중치 합산 후 _S3_MIN 이상)
    s3_score = (
        int(bool(row["rsi_ok"]))   * _w("rsi_ok")
        + int(bool(row["macd_ok"])) * _w("macd_ok")
        + int(bool(row["stoch_ok"])) * _w("stoch_ok")
        + int(bool(row["bb_ok"]))   * _w("bb_ok")
        + int(bool(row["cci_ok"]))  * _w("cci_ok")
        + int(bool(row["co_ok"]))   * _w("co_ok")
    )
    s3 = s3_score >= _S3_MIN

    # 4단계: 모멘텀·패턴 (가중치 합산 후 _S4_MIN 이상)
    s4_score = (
        int(bool(row["surge_ok"]))      * _w("surge_ok")
        + int(bool(row["psych_ok"]))     * _w("psych_ok")
        + int(bool(row["disparity_ok"])) * _w("disparity_ok")
        + int(bool(row["tlb_ok"]))       * _w("tlb_ok")
        + int(bool(row["pnf_ok"]))       * _w("pnf_ok")
        + int(bool(row["rc_ok"]))        * _w("rc_ok")
    )
    s4 = s4_score >= _S4_MIN

    # 진입 타이밍 보너스: 현재가가 지지선 근처일 때 +1~3점
    entry_score = (
        int(row.get("entry_near_ma20",    False))
        + int(row.get("entry_near_ma60",   False))
        + int(row.get("entry_near_bb_low", False))
    )
    total_score = s2_score + s3_score + s4_score + entry_score

    return {
        "stage1": s1,
        "stage2": s2, "s2_score": s2_score,
        "stage3": s3, "s3_score": s3_score,
        "stage4": s4, "s4_score": s4_score,
        "entry_score": entry_score,
        "total_score": total_score,
    }


# ---------------------------------------------------------------------------
# 공개: 스크리너 실행
# ---------------------------------------------------------------------------

def run_screener(
    tickers: list[str],
    days: int = 120,
    progress_fn=None,
) -> pd.DataFrame:
    """종목 리스트를 받아 4단계 스크리닝을 수행하고 결과 DataFrame을 반환한다.

    처리 흐름:
        tickers → (유효 종목 확인) → 지표 계산 → 4단계 필터 → DataFrame 정렬 반환

    Args:
        tickers:     종목 코드 리스트
        days:        OHLCV 조회 기간 (기본값 120일)
        progress_fn: (current, total, ticker) 를 받는 콜백 함수 (선택).
                     None이면 기본 텍스트 진행 표시를 출력한다.

    Returns:
        DataFrame columns:
            ticker       — 종목 코드
            volume       — 최근 거래량
            market_cap   — 시가총액 (원)
            stage1~4     — 각 단계 통과 여부 (bool)
            s2~s4_score  — 각 단계 통과 조건 수
            total_score  — 전체 점수 (최대 16)
            ma_aligned, ichimoku_ok, adx_ok, grid_ok         — 추세 조건
            rsi_ok, macd_ok, stoch_ok, bb_ok, cci_ok, co_ok  — 타이밍 조건
            surge_ok, psych_ok, disparity_ok, tlb_ok,
            pnf_ok, rc_ok                                     — 모멘텀·패턴 조건

        전 단계 통과 종목을 total_score 내림차순으로 정렬.
        stage1 미통과 종목은 제외.
    """
    total = len(tickers)
    results = []

    for idx, ticker in enumerate(tickers, 1):
        if progress_fn:
            progress_fn(idx, total, ticker)
        else:
            print(f"\r[{idx:>4}/{total}] {ticker} 처리 중...", end="", flush=True)

        # 유효 종목 확인 (관리종목·거래정지 제외)
        if not is_valid_ticker(ticker):
            continue

        indicators = _calc_all(ticker, days)
        if indicators is None:
            continue

        stages = _apply_stages(indicators)

        # 1단계 미통과 종목 제외
        if not stages["stage1"]:
            continue

        row = {"ticker": ticker, **indicators, **stages}
        results.append(row)

    print(f"\r완료: {total}개 종목 처리, {len(results)}개 1단계 통과              ")

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)

    # 컬럼 순서 정리
    front_cols = [
        "ticker", "stage1", "stage2", "stage3", "stage4",
        "total_score", "s2_score", "s3_score", "s4_score", "entry_score",
        "volume", "market_cap",
    ]
    trend_cols   = ["ma_aligned", "ichimoku_ok", "adx_ok", "grid_ok"]
    timing_cols  = ["rsi_ok", "macd_ok", "stoch_ok", "bb_ok", "cci_ok", "co_ok"]
    moment_cols  = ["surge_ok", "psych_ok", "disparity_ok", "tlb_ok", "pnf_ok", "rc_ok"]
    entry_cols   = ["entry_near_ma20", "entry_near_ma60", "entry_near_bb_low", "entry_near_support"]
    ordered_cols = front_cols + trend_cols + timing_cols + moment_cols + entry_cols
    df = df[ordered_cols]

    # 전 단계 통과 종목 → total_score 내림차순 정렬
    all_pass = df["stage2"] & df["stage3"] & df["stage4"]
    df_pass  = df[all_pass].sort_values("total_score", ascending=False)
    df_rest  = df[~all_pass].sort_values("total_score", ascending=False)
    df = pd.concat([df_pass, df_rest], ignore_index=True)

    return df
