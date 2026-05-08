# 타이밍 지표 모듈
# RSI, MACD, 스토캐스틱, 볼린저밴드, CCI, Chaikin Oscillator 등
# 매매 타이밍을 판단하는 지표를 계산한다.
# 입력값: pykrx get_ohlcv()가 반환하는 DataFrame (컬럼: 시가, 고가, 저가, 종가, 거래량)
# ta 라이브러리를 최대한 활용한다.

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD, CCIIndicator
from ta.volatility import BollingerBands
from ta.volume import AccDistIndexIndicator


# ---------------------------------------------------------------------------
# 내부 유틸
# ---------------------------------------------------------------------------

def _validate(df: pd.DataFrame, min_rows: int) -> bool:
    """데이터가 충분한지 확인한다."""
    return df is not None and len(df) >= min_rows


def _col(df: pd.DataFrame) -> tuple:
    """OHLCV 컬럼을 float Series로 반환한다."""
    return (
        df["시가"].astype(float),
        df["고가"].astype(float),
        df["저가"].astype(float),
        df["종가"].astype(float),
        df["거래량"].astype(float),
    )


def _last(series: pd.Series) -> float | None:
    """시리즈 마지막 유효값을 float으로 반환한다."""
    val = series.iloc[-1]
    return round(float(val), 2) if not np.isnan(val) else None


def _prev(series: pd.Series) -> float | None:
    """시리즈 마지막에서 두 번째 유효값을 float으로 반환한다."""
    if len(series) < 2:
        return None
    val = series.iloc[-2]
    return round(float(val), 2) if not np.isnan(val) else None


# ---------------------------------------------------------------------------
# 1. RSI
# ---------------------------------------------------------------------------

def calc_rsi(df: pd.DataFrame, period: int = 14) -> dict:
    """RSI(14일)와 적정 구간 여부를 반환한다.

    매수 적정 구간: 40 <= RSI <= 65

    Args:
        df:     OHLCV DataFrame (최소 period + 1 행)
        period: RSI 계산 기간 (기본값 14)

    Returns:
        {
            "rsi":          float | None,   # 현재 RSI 값 (0~100)
            "in_zone":      bool,           # 40 <= RSI <= 65
        }
    """
    empty = {"rsi": None, "in_zone": False}
    if not _validate(df, period + 1):
        return empty

    _, _, _, close, _ = _col(df)
    rsi_s = RSIIndicator(close=close, window=period).rsi()
    rsi = _last(rsi_s)

    return {
        "rsi":     rsi,
        "in_zone": 40 <= rsi <= 65 if rsi is not None else False,
    }


# ---------------------------------------------------------------------------
# 2. MACD
# ---------------------------------------------------------------------------

def calc_macd(df: pd.DataFrame,
              fast: int = 12, slow: int = 26, signal: int = 9) -> dict:
    """MACD선·시그널선·히스토그램과 골든크로스 여부를 반환한다.

    골든크로스 조건: 전일 MACD < 시그널  →  당일 MACD > 시그널
    히스토그램 증가: 당일 히스토그램 > 전일 히스토그램

    Args:
        df:     OHLCV DataFrame (최소 slow + signal 행)
        fast:   단기 EMA 기간 (기본값 12)
        slow:   장기 EMA 기간 (기본값 26)
        signal: 시그널 EMA 기간 (기본값 9)

    Returns:
        {
            "macd":             float | None,
            "signal":           float | None,
            "histogram":        float | None,
            "golden_cross":     bool,   # 당일 골든크로스 발생
            "hist_increasing":  bool,   # 히스토그램 전일 대비 증가
        }
    """
    empty = {
        "macd": None, "signal": None, "histogram": None,
        "golden_cross": False, "hist_increasing": False,
    }
    if not _validate(df, slow + signal):
        return empty

    _, _, _, close, _ = _col(df)
    ind = MACD(close=close, window_fast=fast, window_slow=slow, window_sign=signal)

    macd_s  = ind.macd()
    signal_s = ind.macd_signal()
    hist_s  = ind.macd_diff()

    macd      = _last(macd_s)
    sig_val   = _last(signal_s)
    histogram = _last(hist_s)

    prev_macd = _prev(macd_s)
    prev_sig  = _prev(signal_s)
    prev_hist = _prev(hist_s)

    golden_cross = (
        prev_macd is not None and prev_sig is not None
        and macd is not None and sig_val is not None
        and prev_macd <= prev_sig and macd > sig_val
    )
    hist_increasing = (
        histogram is not None and prev_hist is not None
        and histogram > prev_hist
    )

    return {
        "macd":            macd,
        "signal":          sig_val,
        "histogram":       histogram,
        "golden_cross":    golden_cross,
        "hist_increasing": hist_increasing,
    }


# ---------------------------------------------------------------------------
# 3. 스토캐스틱
# ---------------------------------------------------------------------------

def calc_stochastic(df: pd.DataFrame,
                    window: int = 14, smooth_k: int = 3, smooth_d: int = 3) -> dict:
    """스토캐스틱 %K·%D와 골든크로스·과매도 반등 여부를 반환한다.

    골든크로스 조건: 전일 %K < %D  →  당일 %K > %D
    과매도 반등 조건: %K가 20 이하였다가 20을 상향 돌파 (전일 %K <= 20 and 당일 %K > 20)

    Args:
        df:       OHLCV DataFrame (최소 window + smooth_k 행)
        window:   %K 기간 (기본값 14)
        smooth_k: %K 평활 기간 (기본값 3)
        smooth_d: %D 평활 기간 (기본값 3, ta 라이브러리는 smooth_window 단일 파라미터 사용)

    Returns:
        {
            "k":                float | None,   # 현재 %K
            "d":                float | None,   # 현재 %D
            "golden_cross":     bool,           # %K가 %D를 상향 돌파
            "oversold_bounce":  bool,           # 과매도 구간에서 20 상향 돌파
        }
    """
    empty = {"k": None, "d": None, "golden_cross": False, "oversold_bounce": False}
    if not _validate(df, window + smooth_k):
        return empty

    _, high, low, close, _ = _col(df)
    # ta의 StochasticOscillator: stoch()=%K(smoothed), stoch_signal()=%D
    ind = StochasticOscillator(high=high, low=low, close=close,
                               window=window, smooth_window=smooth_k)
    k_s = ind.stoch()
    d_s = ind.stoch_signal()

    k      = _last(k_s)
    d      = _last(d_s)
    prev_k = _prev(k_s)
    prev_d = _prev(d_s)

    golden_cross = (
        prev_k is not None and prev_d is not None
        and k is not None and d is not None
        and prev_k <= prev_d and k > d
    )
    oversold_bounce = (
        prev_k is not None and k is not None
        and prev_k <= 20 and k > 20
    )

    return {
        "k":               k,
        "d":               d,
        "golden_cross":    golden_cross,
        "oversold_bounce": oversold_bounce,
    }


# ---------------------------------------------------------------------------
# 4. 볼린저밴드
# ---------------------------------------------------------------------------

def calc_bollinger(df: pd.DataFrame, window: int = 20, std: int = 2) -> dict:
    """볼린저밴드 상·중·하단과 수축·상단 돌파 여부를 반환한다.

    밴드 수축 조건: 현재 밴드폭(hband - lband)이 최근 window 봉 중 최솟값
    상단 돌파 조건: 현재 종가 > 상단 밴드

    Args:
        df:     OHLCV DataFrame (최소 window * 2 행)
        window: 이동평균 기간 (기본값 20)
        std:    표준편차 배수 (기본값 2)

    Returns:
        {
            "upper":        float | None,   # 상단 밴드
            "middle":       float | None,   # 중간 밴드 (20일 MA)
            "lower":        float | None,   # 하단 밴드
            "bandwidth":    float | None,   # 밴드폭 (upper - lower)
            "squeeze":      bool,           # 밴드 수축 여부
            "breakout_up":  bool,           # 상단 돌파 여부
        }
    """
    empty = {
        "upper": None, "middle": None, "lower": None,
        "bandwidth": None, "squeeze": False, "breakout_up": False,
    }
    if not _validate(df, window * 2):
        return empty

    _, _, _, close, _ = _col(df)
    ind = BollingerBands(close=close, window=window, window_dev=std)

    upper_s  = ind.bollinger_hband()
    middle_s = ind.bollinger_mavg()
    lower_s  = ind.bollinger_lband()

    upper  = _last(upper_s)
    middle = _last(middle_s)
    lower  = _last(lower_s)
    price  = float(close.iloc[-1])

    bandwidth = round(upper - lower, 2) if (upper and lower) else None

    # 수축: 현재 밴드폭이 최근 window 봉 중 최솟값
    bw_series = upper_s - lower_s
    squeeze = bool(
        bandwidth is not None
        and len(bw_series.dropna()) >= window
        and bandwidth <= bw_series.dropna().iloc[-window:].min()
    )
    breakout_up = upper is not None and price > upper

    return {
        "upper":       upper,
        "middle":      middle,
        "lower":       lower,
        "bandwidth":   bandwidth,
        "squeeze":     squeeze,
        "breakout_up": breakout_up,
    }


# ---------------------------------------------------------------------------
# 5. CCI
# ---------------------------------------------------------------------------

def calc_cci(df: pd.DataFrame, window: int = 20) -> dict:
    """CCI(20일)와 과매도 반등 여부를 반환한다.

    반등 조건: 전일 CCI <= -100  →  당일 CCI > -100 (상향 돌파)

    Args:
        df:     OHLCV DataFrame (최소 window 행)
        window: CCI 계산 기간 (기본값 20)

    Returns:
        {
            "cci":          float | None,   # 현재 CCI
            "oversold_bounce": bool,        # -100 이하에서 반등
        }
    """
    empty = {"cci": None, "oversold_bounce": False}
    if not _validate(df, window):
        return empty

    _, high, low, close, _ = _col(df)
    cci_s = CCIIndicator(high=high, low=low, close=close, window=window).cci()

    cci      = _last(cci_s)
    prev_cci = _prev(cci_s)

    oversold_bounce = (
        prev_cci is not None and cci is not None
        and prev_cci <= -100 and cci > -100
    )

    return {
        "cci":             cci,
        "oversold_bounce": oversold_bounce,
    }


# ---------------------------------------------------------------------------
# 6. Chaikin Oscillator (CO)
# ---------------------------------------------------------------------------

def calc_co(df: pd.DataFrame, fast: int = 3, slow: int = 10) -> dict:
    """Chaikin Oscillator(CO)와 0선 상향 돌파 여부를 반환한다.

    CO = EMA(ADL, fast) - EMA(ADL, slow)
    ADL(Accumulation/Distribution Line)은 ta의 AccDistIndexIndicator를 사용한다.

    0선 상향 돌파 조건: 전일 CO <= 0  →  당일 CO > 0

    Args:
        df:   OHLCV DataFrame (최소 slow + 1 행)
        fast: 단기 EMA 기간 (기본값 3)
        slow: 장기 EMA 기간 (기본값 10)

    Returns:
        {
            "co":               float | None,   # 현재 CO 값
            "zero_cross_up":    bool,           # 0선 상향 돌파
        }
    """
    empty = {"co": None, "zero_cross_up": False}
    if not _validate(df, slow + 1):
        return empty

    _, high, low, close, volume = _col(df)

    # ADL: ta의 AccDistIndexIndicator 사용
    adl = AccDistIndexIndicator(
        high=high, low=low, close=close, volume=volume
    ).acc_dist_index()

    # CO = EMA(ADL, fast) - EMA(ADL, slow)
    ema_fast = adl.ewm(span=fast, adjust=False).mean()
    ema_slow = adl.ewm(span=slow, adjust=False).mean()
    co_s = ema_fast - ema_slow

    co      = _last(co_s)
    prev_co = _prev(co_s)

    zero_cross_up = (
        prev_co is not None and co is not None
        and prev_co <= 0 and co > 0
    )

    return {
        "co":            co,
        "zero_cross_up": zero_cross_up,
    }
