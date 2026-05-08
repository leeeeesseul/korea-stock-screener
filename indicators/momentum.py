# 모멘텀 지표 모듈
# 거래량 급증, 투자심리선, 이격률 등 가격 변화의 속도와 강도를 측정하는 지표를 계산한다.
# 입력값: pykrx get_ohlcv()가 반환하는 DataFrame (컬럼: 시가, 고가, 저가, 종가, 거래량)

import pandas as pd


# ---------------------------------------------------------------------------
# 내부 유틸
# ---------------------------------------------------------------------------

def _validate(df: pd.DataFrame, min_rows: int) -> bool:
    """데이터가 충분한지 확인한다."""
    return df is not None and len(df) >= min_rows


# ---------------------------------------------------------------------------
# 1. 거래량 급증
# ---------------------------------------------------------------------------

def calc_volume_surge(df: pd.DataFrame, period: int = 20, threshold: float = 2.0) -> dict:
    """20일 평균 거래량 대비 현재 거래량 비율과 급증 여부를 반환한다.

    급증 조건: 현재 거래량 >= 20일 평균 거래량 * threshold

    Args:
        df:        OHLCV DataFrame (최소 period + 1 행)
        period:    평균 거래량 계산 기간 (기본값 20)
        threshold: 급증 판단 배수 (기본값 2.0)

    Returns:
        {
            "volume":       int   | None,   # 현재 거래량
            "avg_volume":   float | None,   # 20일 평균 거래량
            "ratio":        float | None,   # 현재 거래량 / 평균 거래량
            "is_surge":     bool,           # ratio >= threshold
        }
    """
    empty = {"volume": None, "avg_volume": None, "ratio": None, "is_surge": False}
    if not _validate(df, period + 1):
        return empty

    volume = df["거래량"].astype(float)

    # 당일 거래량을 제외한 직전 period 일 평균
    avg_vol = volume.iloc[-(period + 1):-1].mean()
    cur_vol = volume.iloc[-1]

    if avg_vol == 0:
        return empty

    ratio = round(float(cur_vol / avg_vol), 2)

    return {
        "volume":     int(cur_vol),
        "avg_volume": round(float(avg_vol), 0),
        "ratio":      ratio,
        "is_surge":   ratio >= threshold,
    }


# ---------------------------------------------------------------------------
# 2. 투자심리선
# ---------------------------------------------------------------------------

def calc_psychology_line(df: pd.DataFrame, period: int = 12) -> dict:
    """최근 12일 중 전일 대비 상승한 날의 비율(투자심리선)을 반환한다.

    계산 방식: 최근 period 일 중 전일 종가보다 상승한 날 수 / period * 100
    적정 구간: 25% ~ 75% (과열·침체 구간 제외)

    Args:
        df:     OHLCV DataFrame (최소 period + 1 행)
        period: 계산 기간 (기본값 12)

    Returns:
        {
            "value":    float | None,   # 투자심리선 값 (0~100%)
            "in_zone":  bool,           # 25 <= value <= 75
        }
    """
    empty = {"value": None, "in_zone": False}
    if not _validate(df, period + 1):
        return empty

    close = df["종가"].astype(float)
    # 최근 period 일의 등락 (당일 포함)
    recent = close.iloc[-(period + 1):]
    up_days = (recent.diff().dropna() > 0).sum()

    value = round(float(up_days / period * 100), 2)

    return {
        "value":   value,
        "in_zone": 25 <= value <= 75,
    }


# ---------------------------------------------------------------------------
# 3. 이격률
# ---------------------------------------------------------------------------

def calc_disparity(df: pd.DataFrame) -> dict:
    """20일·60일 이동평균 대비 현재가 이격률을 반환한다.

    이격률 = 현재가 / N일 이동평균 * 100
    적정 구간 조건: 20일 이격률이 98% ~ 108% 사이

    Args:
        df: OHLCV DataFrame (최소 60 행)

    Returns:
        {
            "price":        float | None,   # 현재가
            "ma20":         float | None,   # 20일 이동평균
            "ma60":         float | None,   # 60일 이동평균
            "disparity20":  float | None,   # 20일 이격률 (%)
            "disparity60":  float | None,   # 60일 이격률 (%)
            "in_zone":      bool,           # 20일 이격률 98 ~ 108
        }
    """
    empty = {
        "price": None, "ma20": None, "ma60": None,
        "disparity20": None, "disparity60": None, "in_zone": False,
    }
    if not _validate(df, 60):
        return empty

    close = df["종가"].astype(float)
    price = float(close.iloc[-1])
    ma20  = float(close.rolling(20).mean().iloc[-1])
    ma60  = float(close.rolling(60).mean().iloc[-1])

    disparity20 = round(price / ma20 * 100, 2)
    disparity60 = round(price / ma60 * 100, 2)

    return {
        "price":       round(price, 0),
        "ma20":        round(ma20,  2),
        "ma60":        round(ma60,  2),
        "disparity20": disparity20,
        "disparity60": disparity60,
        "in_zone":     98 <= disparity20 <= 108,
    }
