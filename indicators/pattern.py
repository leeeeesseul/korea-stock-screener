# 패턴 인식 모듈
# 삼선전환도, P&F 차트, 역시계곡선 등 차트 패턴을 감지한다.
# pandas, numpy만 사용한다 (ta 라이브러리 미사용).
# 입력값: pykrx get_ohlcv()가 반환하는 DataFrame (컬럼: 시가, 고가, 저가, 종가, 거래량)

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 내부 유틸
# ---------------------------------------------------------------------------

def _validate(df: pd.DataFrame, min_rows: int) -> bool:
    """데이터가 충분한지 확인한다."""
    return df is not None and len(df) >= min_rows


# ---------------------------------------------------------------------------
# 1. 삼선전환도 (Three Line Break)
# ---------------------------------------------------------------------------

def calc_three_line_break(df: pd.DataFrame) -> dict:
    """삼선전환도를 생성하고 하락선에서 상승선으로 전환 여부를 반환한다.

    삼선전환도 규칙:
        - 같은 방향 지속: 종가가 직전 선의 고점(상승 시) 또는 저점(하락 시)을 돌파하면 선 추가
        - 방향 전환: 종가가 최근 3선의 저점(상승→하락) 또는 고점(하락→상승)을 돌파해야 전환

    흑선→적선 전환 조건:
        마지막으로 추가된 선이 상승선(up)이고,
        바로 이전 선이 하락선(down)인 경우 (방금 전환이 발생한 것)

    Args:
        df: OHLCV DataFrame (최소 10행)

    Returns:
        {
            "lines_count":      int,            # 생성된 선 총 개수
            "current_type":     str | None,     # 현재 선 방향 ("up" / "down")
            "current_top":      float | None,   # 현재 선 상단가
            "current_bottom":   float | None,   # 현재 선 하단가
            "is_reversal_to_up": bool,          # 흑선→적선 전환 여부 (방금 전환)
        }
    """
    empty = {
        "lines_count": 0, "current_type": None,
        "current_top": None, "current_bottom": None,
        "is_reversal_to_up": False,
    }
    if not _validate(df, 10):
        return empty

    close = df["종가"].astype(float).tolist()

    # 선 목록: {"type": "up"/"down", "open": float, "close": float}
    lines: list[dict] = []
    base = close[0]

    for price in close[1:]:
        if not lines:
            # 첫 선 초기화
            if price > base:
                lines.append({"type": "up",   "open": base,  "close": price})
            elif price < base:
                lines.append({"type": "down", "open": base,  "close": price})
            continue

        last     = lines[-1]
        last_top = max(last["open"], last["close"])
        last_bot = min(last["open"], last["close"])

        # 최근 3선(또는 그 이하)의 극값 — 전환 기준
        recent = lines[-3:]
        rev_top = max(max(l["open"], l["close"]) for l in recent)
        rev_bot = min(min(l["open"], l["close"]) for l in recent)

        if last["type"] == "up":
            if price > last_top:
                # 상승 지속
                lines.append({"type": "up",   "open": last["close"], "close": price})
            elif price < rev_bot:
                # 하락 전환
                lines.append({"type": "down", "open": last["close"], "close": price})

        else:  # "down"
            if price < last_bot:
                # 하락 지속
                lines.append({"type": "down", "open": last["close"], "close": price})
            elif price > rev_top:
                # 상승 전환
                lines.append({"type": "up",   "open": last["close"], "close": price})

    if not lines:
        return empty

    last = lines[-1]
    is_reversal_to_up = (
        len(lines) >= 2
        and lines[-1]["type"] == "up"
        and lines[-2]["type"] == "down"
    )

    return {
        "lines_count":      len(lines),
        "current_type":     last["type"],
        "current_top":      round(max(last["open"], last["close"]), 0),
        "current_bottom":   round(min(last["open"], last["close"]), 0),
        "is_reversal_to_up": is_reversal_to_up,
    }


# ---------------------------------------------------------------------------
# 2. P&F 차트 (Point & Figure)
# ---------------------------------------------------------------------------

def calc_pnf(df: pd.DataFrame, reversal_boxes: int = 3) -> dict:
    """P&F 차트를 생성하고 현재 열 방향과 더블탑 돌파 신호를 반환한다.

    박스 크기: 현재가(최신 종가)의 1%
    전환 기준: 3박스 반전(3-box reversal, 기본값)

    더블탑 돌파 조건:
        현재 X열의 고점이 직전 X열(앞에 O열이 끼어 있는 가장 최근 X열)의 고점을 초과

    Args:
        df:             OHLCV DataFrame (최소 10행)
        reversal_boxes: 전환에 필요한 박스 수 (기본값 3)

    Returns:
        {
            "box_size":             float,          # 박스 크기(원)
            "columns_count":        int,            # 생성된 열 총 개수
            "current_column":       str | None,     # 현재 열 방향 ("X" / "O")
            "current_high":         float | None,   # 현재 열 고점
            "current_low":          float | None,   # 현재 열 저점
            "is_x_column":          bool,           # 현재 X열 여부
            "double_top_breakout":  bool,           # 더블탑 돌파 매수 신호
        }
    """
    empty = {
        "box_size": 0, "columns_count": 0, "current_column": None,
        "current_high": None, "current_low": None,
        "is_x_column": False, "double_top_breakout": False,
    }
    if not _validate(df, 10):
        return empty

    close = df["종가"].astype(float)
    box_size = round(float(close.iloc[-1]) * 0.01, 0)
    if box_size == 0:
        return empty

    def snap_up(p: float) -> float:
        """가격을 박스 그리드 상단으로 올림."""
        return np.ceil(p / box_size) * box_size

    def snap_down(p: float) -> float:
        """가격을 박스 그리드 하단으로 내림."""
        return np.floor(p / box_size) * box_size

    # 열 목록: {"type": "X"/"O", "high": float, "low": float}
    columns: list[dict] = []
    col: dict | None = None  # 현재 열

    for price in close:
        price = float(price)

        if col is None:
            # 초기 열 생성 대기 — 첫 번째 박스 이동 방향을 기다림
            col = {"type": None, "high": price, "low": price}
            continue

        if col["type"] is None:
            # 아직 방향이 결정되지 않은 상태
            if price >= col["high"] + box_size:
                col["type"] = "X"
                col["high"] = snap_up(price)
            elif price <= col["low"] - box_size:
                col["type"] = "O"
                col["low"] = snap_down(price)
            continue

        if col["type"] == "X":
            if price >= col["high"] + box_size:
                # X 지속 — 고점 갱신
                col["high"] = snap_up(price)
            elif price <= col["high"] - reversal_boxes * box_size:
                # O 열로 전환
                columns.append(col.copy())
                col = {
                    "type": "O",
                    "high": col["high"] - box_size,
                    "low":  snap_down(price),
                }

        else:  # "O"
            if price <= col["low"] - box_size:
                # O 지속 — 저점 갱신
                col["low"] = snap_down(price)
            elif price >= col["low"] + reversal_boxes * box_size:
                # X 열로 전환
                columns.append(col.copy())
                col = {
                    "type": "X",
                    "high": snap_up(price),
                    "low":  col["low"] + box_size,
                }

    if col and col["type"] is not None:
        columns.append(col.copy())

    if not columns:
        return empty

    current = columns[-1]
    is_x_column = current["type"] == "X"

    # 더블탑 돌파: 현재 X열이 직전 X열의 고점을 초과
    # columns 순서: [..., X(prev), O, X(current)] → indices [-3], [-2], [-1]
    double_top_breakout = (
        len(columns) >= 3
        and columns[-1]["type"] == "X"
        and columns[-2]["type"] == "O"
        and columns[-3]["type"] == "X"
        and columns[-1]["high"] > columns[-3]["high"]
    )

    return {
        "box_size":            box_size,
        "columns_count":       len(columns),
        "current_column":      current["type"],
        "current_high":        round(current["high"], 0),
        "current_low":         round(current["low"],  0),
        "is_x_column":         is_x_column,
        "double_top_breakout": double_top_breakout,
    }


# ---------------------------------------------------------------------------
# 3. 역시계곡선 (Reverse Clock Curve)
# ---------------------------------------------------------------------------

def calc_reverse_clock(df: pd.DataFrame,
                       price_period: int = 20,
                       vol_period:   int = 20,
                       short_period: int = 5) -> dict:
    """주가·거래량 추세를 조합해 역시계곡선 사분면을 분류한다.

    분류 기준:
        price_trend = (MA5_close / MA20_close - 1) * 100
        volume_ratio = avg_vol_5 / avg_vol_20

        price_up       : price_trend >  2%
        price_sideways : -2% <= price_trend <= 2%
        price_down     : price_trend < -2%

        vol_up   : volume_ratio >= 1.0
        vol_down : volume_ratio <  1.0

    사분면 (6단계 시계 방향):
        매집  — 주가 횡보 + 거래량 증가   (바닥 다지기, 매수 주체 개입)
        상승  — 주가 상승 + 거래량 증가   (추세 상승 초중기)
        과열  — 주가 상승 + 거래량 감소   (상승 후반, 매도 준비)
        분산  — 주가 횡보 + 거래량 감소   (천장 다지기, 매도 주체 이탈)
        하락  — 주가 하락 + 거래량 증가   (추세 하락, 공매도·투매)
        침체  — 주가 하락 + 거래량 감소   (하락 후반, 거래 소멸)

    매수 적합 사분면: 매집 or 상승

    Args:
        df:            OHLCV DataFrame (최소 price_period 행)
        price_period:  장기 이동평균 기간 (기본값 20)
        vol_period:    장기 거래량 평균 기간 (기본값 20)
        short_period:  단기 평균 기간 (기본값 5)

    Returns:
        {
            "price_trend":   float | None,  # 단기/장기 MA 비율 (%)
            "volume_ratio":  float | None,  # 단기/장기 거래량 비율
            "phase":         str | None,    # 사분면 ("매집"/"상승"/"과열"/"분산"/"하락"/"침체")
            "is_buy_phase":  bool,          # 매수 적합 여부 (매집 or 상승)
        }
    """
    empty = {"price_trend": None, "volume_ratio": None, "phase": None, "is_buy_phase": False}
    if not _validate(df, price_period):
        return empty

    close  = df["종가"].astype(float)
    volume = df["거래량"].astype(float)

    ma_short = close.rolling(short_period).mean().iloc[-1]
    ma_long  = close.rolling(price_period).mean().iloc[-1]

    if np.isnan(ma_short) or np.isnan(ma_long) or ma_long == 0:
        return empty

    vol_short = volume.rolling(short_period).mean().iloc[-1]
    vol_long  = volume.rolling(vol_period).mean().iloc[-1]

    if np.isnan(vol_short) or np.isnan(vol_long) or vol_long == 0:
        return empty

    price_trend  = round(float((ma_short / ma_long - 1) * 100), 2)
    volume_ratio = round(float(vol_short / vol_long), 2)

    price_up   = price_trend >  2
    price_down = price_trend < -2
    vol_up     = volume_ratio >= 1.0

    if price_up and vol_up:
        phase = "상승"
    elif price_up and not vol_up:
        phase = "과열"
    elif price_down and vol_up:
        phase = "하락"
    elif price_down and not vol_up:
        phase = "침체"
    elif not price_up and not price_down and vol_up:
        phase = "매집"
    else:
        phase = "분산"

    return {
        "price_trend":  price_trend,
        "volume_ratio": volume_ratio,
        "phase":        phase,
        "is_buy_phase": phase in ("매집", "상승"),
    }
