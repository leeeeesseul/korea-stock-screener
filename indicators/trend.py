# 추세 지표 모듈
# 이동평균(MA), 일목균형표, DMI/ADX, 그물차트 등 추세를 파악하는 지표를 계산한다.
# 입력값: pykrx get_ohlcv()가 반환하는 DataFrame (컬럼: 시가, 고가, 저가, 종가, 거래량)

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 내부 유틸
# ---------------------------------------------------------------------------

def _validate(df: pd.DataFrame, min_rows: int) -> bool:
    """데이터가 충분한지 확인한다."""
    return df is not None and len(df) >= min_rows


def _wilder_smooth(series: pd.Series, period: int) -> pd.Series:
    """Wilder 누적 평활 — TR·+DM·-DM 전용.

    초기값 = 첫 period 개의 합산.
    이후: result[i] = result[i-1] - result[i-1]/period + series[i]
    결과값은 period * 평균TR 스케일로 유지된다.
    DI 계산 시 ATR 분모와 상쇄되어 0~100 범위가 보장된다.
    """
    result = np.full(len(series), np.nan)
    first_valid = series.first_valid_index()
    if first_valid is None:
        return pd.Series(result, index=series.index)

    loc = series.index.get_loc(first_valid)
    if loc + period > len(series):
        return pd.Series(result, index=series.index)

    result[loc + period - 1] = series.iloc[loc: loc + period].sum()
    for i in range(loc + period, len(series)):
        result[i] = result[i - 1] - (result[i - 1] / period) + series.iloc[i]

    return pd.Series(result, index=series.index)


def _wilder_ema(series: pd.Series, period: int) -> pd.Series:
    """Wilder EMA — DX→ADX 전용. 결과값이 입력값과 같은 0~100 범위를 유지한다.

    초기값 = 첫 period 개의 평균.
    이후: result[i] = result[i-1] * (period-1)/period + series[i] / period
    """
    result = np.full(len(series), np.nan)
    first_valid = series.first_valid_index()
    if first_valid is None:
        return pd.Series(result, index=series.index)

    loc = series.index.get_loc(first_valid)
    if loc + period > len(series):
        return pd.Series(result, index=series.index)

    result[loc + period - 1] = series.iloc[loc: loc + period].mean()
    for i in range(loc + period, len(series)):
        result[i] = result[i - 1] * (period - 1) / period + series.iloc[i] / period

    return pd.Series(result, index=series.index)


# ---------------------------------------------------------------------------
# 1. 이동평균선
# ---------------------------------------------------------------------------

def calc_moving_average(df: pd.DataFrame) -> dict:
    """5·20·60·120일 단순 이동평균과 정배열 여부를 반환한다.

    정배열 조건: MA5 > MA20 > MA60 > MA120

    Args:
        df: OHLCV DataFrame (최소 120행 권장)

    Returns:
        {
            "ma5":        float | None,
            "ma20":       float | None,
            "ma60":       float | None,
            "ma120":      float | None,
            "is_aligned": bool   # 정배열 여부
        }
    """
    if not _validate(df, 5):
        return {"ma5": None, "ma20": None, "ma60": None, "ma120": None, "is_aligned": False}

    close = df["종가"].astype(float)

    def ma(period: int) -> float | None:
        if len(close) < period:
            return None
        return round(float(close.rolling(period).mean().iloc[-1]), 2)

    ma5, ma20, ma60, ma120 = ma(5), ma(20), ma(60), ma(120)

    is_aligned = (
        ma5 is not None and ma20 is not None and
        ma60 is not None and ma120 is not None and
        ma5 > ma20 > ma60 > ma120
    )

    return {
        "ma5":        ma5,
        "ma20":       ma20,
        "ma60":       ma60,
        "ma120":      ma120,
        "is_aligned": is_aligned,
    }


# ---------------------------------------------------------------------------
# 2. 일목균형표
# ---------------------------------------------------------------------------

def calc_ichimoku(df: pd.DataFrame) -> dict:
    """일목균형표 핵심 지표와 구름대 위치를 반환한다.

    계산 기준:
        전환선   = (9일 최고 + 9일 최저) / 2
        기준선   = (26일 최고 + 26일 최저) / 2
        선행스팬A = (전환선 + 기준선) / 2  (26일 선행)
        선행스팬B = (52일 최고 + 52일 최저) / 2  (26일 선행)
        후행스팬  = 당일 종가  (26일 후행)

    Args:
        df: OHLCV DataFrame (최소 52행 권장)

    Returns:
        {
            "tenkan":           float | None,   # 전환선
            "kijun":            float | None,   # 기준선
            "senkou_a":         float | None,   # 선행스팬A (현재 구름대 상단/하단)
            "senkou_b":         float | None,   # 선행스팬B
            "chikou":           float | None,   # 후행스팬 (현재 종가)
            "above_cloud":      bool,           # 현재가 > 구름대 상단
            "tenkan_gt_kijun":  bool,           # 전환선 > 기준선 (단기 상승 신호)
        }
    """
    empty = {
        "tenkan": None, "kijun": None,
        "senkou_a": None, "senkou_b": None, "chikou": None,
        "above_cloud": False, "tenkan_gt_kijun": False,
    }
    if not _validate(df, 52):
        return empty

    high  = df["고가"].astype(float)
    low   = df["저가"].astype(float)
    close = df["종가"].astype(float)

    def mid(h_series, l_series, period: int) -> pd.Series:
        return (h_series.rolling(period).max() + l_series.rolling(period).min()) / 2

    tenkan_s = mid(high, low, 9)
    kijun_s  = mid(high, low, 26)

    # 선행스팬은 26일 앞에 그려지므로, 현재 구름대는 26일 전 값을 사용
    span_a_s = (tenkan_s + kijun_s) / 2
    span_b_s = mid(high, low, 52)

    # 현재 시점의 값
    tenkan = round(float(tenkan_s.iloc[-1]), 2) if not np.isnan(tenkan_s.iloc[-1]) else None
    kijun  = round(float(kijun_s.iloc[-1]),  2) if not np.isnan(kijun_s.iloc[-1])  else None
    chikou = round(float(close.iloc[-1]),     2)

    # 현재가에 해당하는 구름대: span_a/b의 26봉 전 값 (선행스팬이 26일 뒤에 표시되므로)
    if len(span_a_s) > 26 and len(span_b_s) > 26:
        senkou_a = round(float(span_a_s.iloc[-26]), 2) if not np.isnan(span_a_s.iloc[-26]) else None
        senkou_b = round(float(span_b_s.iloc[-26]), 2) if not np.isnan(span_b_s.iloc[-26]) else None
    else:
        senkou_a = senkou_b = None

    cloud_top = max(senkou_a, senkou_b) if senkou_a and senkou_b else None
    above_cloud    = chikou > cloud_top        if cloud_top else False
    tenkan_gt_kijun = tenkan > kijun           if (tenkan and kijun) else False

    return {
        "tenkan":           tenkan,
        "kijun":            kijun,
        "senkou_a":         senkou_a,
        "senkou_b":         senkou_b,
        "chikou":           chikou,
        "above_cloud":      above_cloud,
        "tenkan_gt_kijun":  tenkan_gt_kijun,
    }


# ---------------------------------------------------------------------------
# 3. DMI / ADX
# ---------------------------------------------------------------------------

def calc_dmi_adx(df: pd.DataFrame, period: int = 14) -> dict:
    """DMI(+DI, -DI)와 ADX를 Wilder 평활 방식으로 계산한다.

    상승 추세 조건: ADX >= 25 and +DI > -DI

    Args:
        df:     OHLCV DataFrame (최소 period * 2 행 권장)
        period: 계산 기간 (기본값 14)

    Returns:
        {
            "plus_di":          float | None,
            "minus_di":         float | None,
            "adx":              float | None,
            "is_trending_up":   bool    # ADX >= 25 and +DI > -DI
        }
    """
    empty = {"plus_di": None, "minus_di": None, "adx": None, "is_trending_up": False}
    if not _validate(df, period * 2 + 1):
        return empty

    high  = df["고가"].astype(float)
    low   = df["저가"].astype(float)
    close = df["종가"].astype(float)

    # True Range
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)

    # Directional Movement
    up_move   = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm  = np.where((up_move > down_move) & (up_move > 0),  up_move,  0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    plus_dm_s  = pd.Series(plus_dm,  index=df.index)
    minus_dm_s = pd.Series(minus_dm, index=df.index)

    # Wilder 평활
    atr      = _wilder_smooth(tr,         period)
    plus_dm_w  = _wilder_smooth(plus_dm_s,  period)
    minus_dm_w = _wilder_smooth(minus_dm_s, period)

    # DI 계산 (atr가 0이면 NaN)
    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di_s  = 100 * plus_dm_w  / atr
        minus_di_s = 100 * minus_dm_w / atr

    # DX → ADX (Wilder 평활)
    di_sum  = plus_di_s + minus_di_s
    di_diff = (plus_di_s - minus_di_s).abs()
    with np.errstate(divide="ignore", invalid="ignore"):
        dx = 100 * di_diff / di_sum
    dx = dx.replace([np.inf, -np.inf], np.nan)

    # ADX: DX의 Wilder EMA — 0~100 범위 유지
    adx_s = _wilder_ema(dx, period)

    # 최신값
    def last(s: pd.Series) -> float | None:
        v = s.iloc[-1]
        return round(float(v), 2) if not np.isnan(v) else None

    plus_di  = last(plus_di_s)
    minus_di = last(minus_di_s)
    adx      = last(adx_s)

    is_trending_up = (
        adx is not None and plus_di is not None and minus_di is not None
        and adx >= 25 and plus_di > minus_di
    )

    return {
        "plus_di":        plus_di,
        "minus_di":       minus_di,
        "adx":            adx,
        "is_trending_up": is_trending_up,
    }


# ---------------------------------------------------------------------------
# 4. 그물차트
# ---------------------------------------------------------------------------

def calc_grid_chart(df: pd.DataFrame) -> dict:
    """3·5·10·20·60·120일 이동평균과 현재가 기준 위치를 반환한다.

    Args:
        df: OHLCV DataFrame

    Returns:
        {
            "ma3":              float | None,
            "ma5":              float | None,
            "ma10":             float | None,
            "ma20":             float | None,
            "ma60":             float | None,
            "ma120":            float | None,
            "price":            float,          # 현재가 (최근 종가)
            "above_count":      int,            # 현재가가 위에 있는 이평선 수 (0~6)
            "above_mas":        list[int],      # 현재가 위에 있는 이평선 기간 목록
        }
    """
    if not _validate(df, 3):
        return {
            "ma3": None, "ma5": None, "ma10": None,
            "ma20": None, "ma60": None, "ma120": None,
            "price": None, "above_count": 0, "above_mas": [],
        }

    close = df["종가"].astype(float)
    price = round(float(close.iloc[-1]), 2)

    periods = [3, 5, 10, 20, 60, 120]
    ma_values: dict[int, float | None] = {}
    for p in periods:
        if len(close) >= p:
            ma_values[p] = round(float(close.rolling(p).mean().iloc[-1]), 2)
        else:
            ma_values[p] = None

    above_mas = [p for p in periods if ma_values[p] is not None and price > ma_values[p]]

    return {
        "ma3":          ma_values[3],
        "ma5":          ma_values[5],
        "ma10":         ma_values[10],
        "ma20":         ma_values[20],
        "ma60":         ma_values[60],
        "ma120":        ma_values[120],
        "price":        price,
        "above_count":  len(above_mas),
        "above_mas":    above_mas,
    }
