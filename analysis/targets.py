# 지지선·저항선·매수·매도 타점 모듈
# OHLCV 데이터와 indicators/ 지표 결과를 받아
# 지지·저항 레벨, 매수·매도 타점, 손절선, 목표가를 계산한다.

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 내부 유틸
# ---------------------------------------------------------------------------

def _col(df: pd.DataFrame, kor: str, eng: str) -> pd.Series:
    """한글/영문 컬럼을 유연하게 반환한다."""
    return df[kor] if kor in df.columns else df[eng]


def _get(d: dict, *keys, default=None):
    """중첩 dict에서 키를 순서대로 탐색한다. 없으면 default 반환."""
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k, default)
        if d is None:
            return default
    return d


def _near(a: float, b: float, thr: float = 0.01) -> bool:
    """두 가격이 ±thr(기본 1%) 이내인지 확인한다."""
    if not b:
        return False
    return abs(a - b) / b <= thr


def _pivot_lows(low: pd.Series, window: int = 3) -> list[float]:
    """로컬 저점(pivot low)을 반환한다."""
    arr = low.values.astype(float)
    result = []
    for i in range(window, len(arr) - window):
        if arr[i] <= np.min(arr[i - window: i + window + 1]):
            result.append(arr[i])
    return result


def _pivot_highs(high: pd.Series, window: int = 3) -> list[float]:
    """로컬 고점(pivot high)을 반환한다."""
    arr = high.values.astype(float)
    result = []
    for i in range(window, len(arr) - window):
        if arr[i] >= np.max(arr[i - window: i + window + 1]):
            result.append(arr[i])
    return result


def _cluster(prices: list[float], thr: float = 0.01) -> list[dict]:
    """비슷한 가격대(±thr)를 군집으로 묶어 {price, count} 목록을 반환한다.

    Args:
        prices: 가격 리스트
        thr:    군집 허용 오차 (기본 1%)

    Returns:
        [{"price": int, "count": int}, ...] — 군집 중심가(정수) + 구성 개수
    """
    if not prices:
        return []
    groups: list[list[float]] = [[sorted(prices)[0]]]
    for p in sorted(prices)[1:]:
        center = sum(groups[-1]) / len(groups[-1])
        if abs(p - center) / center <= thr:
            groups[-1].append(p)
        else:
            groups.append([p])
    return [{"price": int(np.mean(g)), "count": len(g)} for g in groups]


def _merge_levels(
    candidates: list[tuple[float, str]],
    thr: float = 0.015,
) -> list[dict]:
    """여러 출처의 (가격, 출처명) 쌍을 ±thr로 병합해 source_count를 집계한다.

    Returns:
        [{"price": int, "source_count": int, "source_names": str}, ...]
        price 내림차순 정렬
    """
    if not candidates:
        return []

    sorted_c = sorted(candidates, key=lambda x: x[0])
    groups: list[list[tuple[float, str]]] = [[sorted_c[0]]]

    for price, src in sorted_c[1:]:
        center = np.mean([p for p, _ in groups[-1]])
        if abs(price - center) / center <= thr:
            groups[-1].append((price, src))
        else:
            groups.append([(price, src)])

    result = []
    for g in groups:
        avg_price  = int(np.mean([p for p, _ in g]))
        sources    = list(dict.fromkeys(s for _, s in g))   # 중복 제거, 순서 유지
        result.append({
            "price"       : avg_price,
            "source_count": len(sources),
            "source_names": " + ".join(sources),
        })

    return sorted(result, key=lambda x: x["price"], reverse=True)


def _calc_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float | None:
    """ATR(Average True Range)를 계산한다."""
    try:
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low  - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr = tr.rolling(period).mean().iloc[-1]
        return float(atr) if not np.isnan(atr) else None
    except Exception:
        return None


def _pnf_target(indicators_result: dict, df: pd.DataFrame) -> int | None:
    """P&F 수직 카운트 목표가를 계산한다.

    indicators_result에 'pnf' 키가 있으면 해당 데이터를 활용하고,
    없으면 최근 60일 고저 범위로 추정한다.

    수직 카운트 공식:
        목표가 = 컬럼 저점 + (X박스 수 × box_size × 3)
    """
    try:
        pnf       = _get(indicators_result, "pnf") or {}
        box_size  = _get(pnf, "box_size")
        col_high  = _get(pnf, "current_high")
        col_low   = _get(pnf, "current_low")
        is_x      = _get(pnf, "is_x_column")

        if box_size and col_high and col_low and is_x:
            n_boxes = int((float(col_high) - float(col_low)) / float(box_size))
            target  = float(col_high) + n_boxes * float(box_size) * 3
            return int(target)

        # fallback: 60일 범위 기반 추정
        close = _col(df, "종가", "Close")
        high  = _col(df, "고가", "High")
        low   = _col(df, "저가", "Low")
        n     = min(60, len(df))
        h     = float(high.tail(n).max())
        l     = float(low.tail(n).min())
        cur   = float(close.iloc[-1])
        if l <= 0:
            return None
        bs       = cur * 0.01
        n_boxes  = max(1, int((h - l) / bs))
        return int(h + n_boxes * bs * 3)

    except Exception:
        return None


# ---------------------------------------------------------------------------
# 1. 지지선
# ---------------------------------------------------------------------------

def find_support(df: pd.DataFrame, indicators_result: dict) -> dict:
    """지지선을 계산한다.

    4가지 소스에서 후보를 수집하고 ±1.5% 이내 겹침 기준으로 병합한다.
    2개 이상 소스가 겹치면 '강한 지지선'으로 분류한다.

    소스:
        1) 최근 60일 로컬 저점 군집
        2) MA20 / MA60
        3) 볼린저밴드 하단
        4) 일목균형표 구름대 하단 (senkou_a·b 중 작은 값)

    Returns::
        {
          "strong"       : list[dict],   # source_count ≥ 2
          "weak"         : list[dict],   # source_count = 1
          "all"          : list[dict],   # strong + weak, price 내림차순
          "current_price": int,
        }
        각 dict: {"price": int, "source_count": int, "source_names": str}
    """
    close = _col(df, "종가", "Close")
    low   = _col(df, "저가", "Low")
    current_price = int(close.iloc[-1])

    candidates: list[tuple[float, str]] = []

    # ── 소스 1: 최근 60일 로컬 저점 군집 ────────────────────────────────
    pivots = _pivot_lows(low.tail(60), window=3)
    for c in _cluster(pivots, thr=0.01):
        # 현재가 아래(또는 근접)인 레벨만 지지선으로 의미 있음
        if c["price"] <= current_price * 1.03:
            candidates.append((float(c["price"]), "저점군집"))

    # ── 소스 2: MA20 / MA60 ──────────────────────────────────────────────
    ma = _get(indicators_result, "ma") or {}
    for key, label in [("ma20", "MA20"), ("ma60", "MA60")]:
        val = _get(ma, key)
        if val and val <= current_price * 1.03:
            candidates.append((float(val), label))

    # ── 소스 3: 볼린저밴드 하단 ──────────────────────────────────────────
    bb_lower = _get(indicators_result, "bollinger", "lower")
    if bb_lower and bb_lower <= current_price * 1.03:
        candidates.append((float(bb_lower), "볼린저하단"))

    # ── 소스 4: 일목균형표 구름대 하단 ──────────────────────────────────
    ichi = _get(indicators_result, "ichimoku") or {}
    sa   = _get(ichi, "senkou_a")
    sb   = _get(ichi, "senkou_b")
    if sa and sb:
        cloud_bot = min(float(sa), float(sb))
        if cloud_bot <= current_price * 1.03:
            candidates.append((cloud_bot, "구름대하단"))

    # ── 병합 및 분류 ─────────────────────────────────────────────────────
    merged = _merge_levels(candidates, thr=0.015)
    strong = [m for m in merged if m["source_count"] >= 2]
    weak   = [m for m in merged if m["source_count"] <  2]

    return {
        "strong"       : strong,
        "weak"         : weak,
        "all"          : strong + weak,
        "current_price": current_price,
    }


# ---------------------------------------------------------------------------
# 2. 저항선
# ---------------------------------------------------------------------------

def find_resistance(df: pd.DataFrame, indicators_result: dict) -> dict:
    """저항선을 계산한다.

    소스:
        1) 최근 60일 로컬 고점 군집
        2) 52주(또는 데이터 기간) 신고가
        3) 볼린저밴드 상단
        4) 일목균형표 구름대 상단 (senkou_a·b 중 큰 값)

    Returns: find_support() 와 동일 구조
    """
    close = _col(df, "종가", "Close")
    high  = _col(df, "고가", "High")
    current_price = int(close.iloc[-1])

    candidates: list[tuple[float, str]] = []

    # ── 소스 1: 최근 60일 로컬 고점 군집 ────────────────────────────────
    pivots = _pivot_highs(high.tail(60), window=3)
    for c in _cluster(pivots, thr=0.01):
        if c["price"] >= current_price * 0.97:
            candidates.append((float(c["price"]), "고점군집"))

    # ── 소스 2: 52주(데이터 기간) 신고가 ────────────────────────────────
    high52 = float(high.max())
    if high52 >= current_price * 0.97:
        candidates.append((high52, "52주고가"))

    # ── 소스 3: 볼린저밴드 상단 ──────────────────────────────────────────
    bb_upper = _get(indicators_result, "bollinger", "upper")
    if bb_upper and bb_upper >= current_price * 0.97:
        candidates.append((float(bb_upper), "볼린저상단"))

    # ── 소스 4: 일목균형표 구름대 상단 ──────────────────────────────────
    ichi = _get(indicators_result, "ichimoku") or {}
    sa   = _get(ichi, "senkou_a")
    sb   = _get(ichi, "senkou_b")
    if sa and sb:
        cloud_top = max(float(sa), float(sb))
        if cloud_top >= current_price * 0.97:
            candidates.append((cloud_top, "구름대상단"))

    merged = _merge_levels(candidates, thr=0.015)
    strong = [m for m in merged if m["source_count"] >= 2]
    weak   = [m for m in merged if m["source_count"] <  2]

    # 저항선은 현재가 위→아래 순(가장 가까운 저항 먼저) 정렬
    strong = sorted(strong, key=lambda x: x["price"])
    weak   = sorted(weak,   key=lambda x: x["price"])

    return {
        "strong"       : strong,
        "weak"         : weak,
        "all"          : strong + weak,
        "current_price": current_price,
    }


# ---------------------------------------------------------------------------
# 3. 매수 타점
# ---------------------------------------------------------------------------

def find_buy_points(
    df: pd.DataFrame,
    indicators_result: dict,
    support_lines: dict,
) -> dict:
    """지지선 기반 매수 타점을 계산한다.

    각 지지선마다 현재 지표 조건을 점수화해 강도 순으로 최대 3개를 반환한다.

    트리거 조건 (각 +1점):
        · RSI ≤ 45
        · 스토캐스틱 골든크로스
        · MACD 히스토그램 반등(양전환 또는 증가)
        · 거래량 급증

    강도 점수 = 지지 소스 수 + 트리거 조건 수

    Returns::
        {
          "buy_points": [
            {
              "price"           : int,    # 매수 타점 가격
              "entry_zone_low"  : int,    # 타점 -1%
              "entry_zone_high" : int,    # 타점 +1%
              "support_strength": str,    # "강한 지지" / "약한 지지"
              "support_sources" : str,    # 지지선 소스 이름
              "conditions_met"  : list[str],
              "condition_count" : int,
              "total_score"     : int,
              "distance_pct"    : float,  # 현재가와의 거리 (양수=아래)
              "reason"          : str,
            },
            ...
          ],
          "count"        : int,
          "current_price": int,
        }
    """
    close         = _col(df, "종가", "Close")
    current_price = int(close.iloc[-1])
    supports      = support_lines.get("all", [])

    # ── 현재 지표 조건 확인 ───────────────────────────────────────────────
    rsi_val     = float(_get(indicators_result, "rsi",          "rsi")          or 50)
    stoch_gc    = bool (_get(indicators_result, "stochastic",   "golden_cross") or False)
    macd_up     = bool (_get(indicators_result, "macd",         "hist_increasing") or False)
    macd_hist   = float(_get(indicators_result, "macd",         "histogram")    or 0)
    vol_surge   = bool (_get(indicators_result, "volume_surge", "is_surge")     or False)
    vol_ratio   = float(_get(indicators_result, "volume_surge", "ratio")        or 1)

    immediate: list[dict] = []   # 현재가 5% 이내 → 즉시 매수 가능
    watching:  list[dict] = []   # 5~25% 하락 시 → 분할매수 목표

    for sup in supports[:10]:
        price   = sup["price"]
        src_cnt = sup["source_count"]

        if price > current_price:
            continue

        distance_pct = round((current_price - price) / current_price * 100, 1)

        max_gap = 25.0 if src_cnt >= 2 else 20.0
        if distance_pct > max_gap:
            continue

        strength_label = "강한 지지" if src_cnt >= 2 else "약한 지지"

        # ── 즉시매수: 현재가 5% 이내 ─────────────────────────────────────
        if distance_pct <= 5.0:
            conditions: list[str] = []
            if rsi_val <= 45:
                conditions.append(f"RSI {rsi_val:.0f} (과매도 접근)")
            if stoch_gc:
                conditions.append("스토캐스틱 골든크로스")
            if macd_up:
                conditions.append(f"MACD 반등 ({macd_hist:+.0f})")
            if vol_surge:
                conditions.append(f"거래량 급증 ({vol_ratio:.1f}배)")

            if src_cnt < 2 and not conditions:
                continue

            immediate.append({
                "tier"            : "즉시매수",
                "price"           : price,
                "entry_zone_low"  : int(price * 0.99),
                "entry_zone_high" : int(price * 1.01),
                "support_strength": strength_label,
                "support_sources" : sup["source_names"],
                "conditions_met"  : conditions,
                "condition_count" : len(conditions),
                "total_score"     : src_cnt + len(conditions),
                "distance_pct"    : distance_pct,
                "reason"          : f"{sup['source_names']} ({strength_label}) / 현재가 근접 즉시 진입 가능",
            })

        # ── 분할매수 목표: 5~max_gap% 하락 시 ───────────────────────────
        else:
            if src_cnt < 2:   # 약한 지지선은 분할매수 목표 제외
                continue

            watching.append({
                "tier"            : "분할매수",
                "price"           : price,
                "entry_zone_low"  : int(price * 0.99),
                "entry_zone_high" : int(price * 1.01),
                "support_strength": strength_label,
                "support_sources" : sup["source_names"],
                "conditions_met"  : [],
                "condition_count" : 0,
                "total_score"     : src_cnt,
                "distance_pct"    : distance_pct,
                "reason"          : f"{sup['source_names']} ({strength_label}) / 현재가 대비 -{distance_pct:.1f}% 하락 시 분할매수",
            })

    immediate.sort(key=lambda x: x["total_score"], reverse=True)
    watching.sort(key=lambda x: x["distance_pct"])   # 가까운 순

    buy_points = immediate[:3] + watching[:3]

    return {
        "buy_points"   : buy_points,
        "immediate"    : immediate[:3],
        "watching"     : watching[:3],
        "count"        : len(buy_points),
        "current_price": current_price,
    }


# ---------------------------------------------------------------------------
# 4. 매도 타점
# ---------------------------------------------------------------------------

def find_sell_points(
    df: pd.DataFrame,
    indicators_result: dict,
    resistance_lines: dict,
) -> dict:
    """매도 타점을 계산한다.

    두 가지 신호를 병행 산출한다:

    1) 즉시매도 신호 (immediate_signals) — 저항선 위치와 무관한 현재 상태 기반
        · MACD 데드크로스 (macd < signal + histogram < 0)
        · RSI ≥ 70 과매수
        · 스토캐스틱 %K > 80 + 데드크로스 (%K < %D)
        · 이격도 MA20 대비 115% 초과
        · MA5 < MA20 정배열 붕괴
        · 일목균형표 구름 하향 이탈
        · 볼린저밴드 상단 돌파 (과열)

    2) 저항선 기반 매도 타점 (sell_points) — 트리거 조건 전체 구간 적용
        트리거 조건 (각 +1점, 저항선 거리 무관하게 적용):
        · RSI ≥ 60
        · 볼린저밴드 상단 터치 (breakout_up)
        · 스토캐스틱 %K ≥ 80
        · 거래량 급감 (평균 대비 0.5배 미만)
        · MACD 데드크로스
        · 이격도 110% 초과

    Returns::
        {
          "sell_points"      : list[dict],   # 저항선 기반 매도 타점 (최대 3개)
          "immediate_signals": list[str],    # 즉시 매도 검토 신호
          "count"            : int,
          "current_price"    : int,
        }
    """
    close         = _col(df, "종가", "Close")
    current_price = int(close.iloc[-1])
    resistances   = resistance_lines.get("all", [])

    # ── 지표 추출 ─────────────────────────────────────────────────────────
    rsi_val     = float(_get(indicators_result, "rsi",          "rsi")            or 50)
    bb_breakout = bool (_get(indicators_result, "bollinger",    "breakout_up")    or False)
    stoch_k     = float(_get(indicators_result, "stochastic",   "k")              or 50)
    stoch_d     = float(_get(indicators_result, "stochastic",   "d")              or 50)
    vol_ratio   = float(_get(indicators_result, "volume_surge", "ratio")          or 1)
    macd_val    = float(_get(indicators_result, "macd",         "macd")           or 0)
    macd_sig    = float(_get(indicators_result, "macd",         "signal")         or 0)
    macd_hist   = float(_get(indicators_result, "macd",         "histogram")      or 0)
    ma5         = float(_get(indicators_result, "ma",           "ma5")            or 0)
    ma20        = float(_get(indicators_result, "ma",           "ma20")           or 0)
    ma_aligned  = bool (_get(indicators_result, "ma",           "is_aligned")     or False)
    above_cloud = bool (_get(indicators_result, "ichimoku",     "above_cloud")    or False)
    disparity20 = float(_get(indicators_result, "disparity",    "disparity20")    or 100)

    macd_dead   = (macd_val < macd_sig) and (macd_hist < 0)

    # ── 1. 즉시매도 신호 (저항선 무관) ───────────────────────────────────
    immediate_signals: list[str] = []

    if macd_dead:
        immediate_signals.append(f"MACD 데드크로스 (히스토그램 {macd_hist:+.0f})")

    if rsi_val >= 70:
        immediate_signals.append(f"RSI {rsi_val:.0f} 과매수 (70 이상)")

    if stoch_k > 80 and stoch_k < stoch_d:
        immediate_signals.append(f"스토캐스틱 %K {stoch_k:.0f} 과매수 + 데드크로스")
    elif stoch_k > 80:
        immediate_signals.append(f"스토캐스틱 %K {stoch_k:.0f} 과매수 구간")

    if disparity20 > 115:
        immediate_signals.append(f"이격도 {disparity20:.1f}% — MA20 대비 과도 이격")

    if not ma_aligned and ma5 > 0 and ma20 > 0 and ma5 < ma20:
        immediate_signals.append(f"MA5({int(ma5):,}) < MA20({int(ma20):,}) 정배열 붕괴")

    if not above_cloud:
        immediate_signals.append("일목균형표 구름 하향 이탈")

    if bb_breakout:
        bb_up = _get(indicators_result, "bollinger", "upper")
        immediate_signals.append(f"볼린저밴드 상단 돌파 ({int(bb_up or 0):,}원) — 과열 주의")

    # ── 2. 저항선 기반 매도 타점 ─────────────────────────────────────────
    sell_points: list[dict] = []

    for res in resistances[:8]:
        price   = res["price"]
        src_cnt = res["source_count"]

        distance_pct = round((price - current_price) / current_price * 100, 1)

        max_gap = 30.0 if src_cnt >= 2 else 20.0
        if distance_pct < 0 or distance_pct > max_gap:
            continue

        # 트리거 조건: 저항선 거리 무관하게 전 구간 적용
        conditions: list[str] = []
        if rsi_val >= 60:
            conditions.append(f"RSI {rsi_val:.0f} (과매수 접근)")
        if bb_breakout:
            bb_up = _get(indicators_result, "bollinger", "upper")
            conditions.append(f"볼린저밴드 상단 터치 ({int(bb_up or 0):,}원)")
        if stoch_k >= 80:
            conditions.append(f"스토캐스틱 %K {stoch_k:.0f} (과매수)")
        if vol_ratio < 0.5:
            conditions.append(f"거래량 급감 ({vol_ratio:.1f}배)")
        if macd_dead:
            conditions.append(f"MACD 데드크로스 ({macd_hist:+.0f})")
        if disparity20 > 110:
            conditions.append(f"이격도 {disparity20:.1f}% 과열")

        if src_cnt < 2 and not conditions:
            continue

        strength_label = "강한 저항" if src_cnt >= 2 else "약한 저항"
        reason_parts   = [f"{res['source_names']} ({strength_label})"]
        if distance_pct > 1:
            reason_parts.append(f"현재가 대비 +{distance_pct:.1f}% 상승 시 익절 구간")
        elif distance_pct >= -1:
            reason_parts.append("현재가 저항선 근처 — 익절 고려")
        reason_parts.extend(conditions)

        sell_points.append({
            "price"              : price,
            "exit_zone_low"      : int(price * 0.99),
            "exit_zone_high"     : int(price * 1.01),
            "resistance_strength": strength_label,
            "resistance_sources" : res["source_names"],
            "conditions_met"     : conditions,
            "condition_count"    : len(conditions),
            "total_score"        : src_cnt + len(conditions),
            "distance_pct"       : distance_pct,
            "reason"             : " / ".join(reason_parts),
        })

    sell_points.sort(key=lambda x: x["total_score"], reverse=True)
    top3 = sell_points[:3]

    return {
        "sell_points"      : top3,
        "immediate_signals": immediate_signals,
        "count"            : len(top3),
        "current_price"    : current_price,
    }


# ---------------------------------------------------------------------------
# 5. 손절선
# ---------------------------------------------------------------------------

def find_stop_loss(buy_points: dict, df: pd.DataFrame) -> dict:
    """매수 1순위 타점 기준 손절선을 계산한다.

    세 후보 중 가장 낮은 가격을 손절선으로 설정한다:
        A. 1순위 매수 타점 × 0.97  (-3%)
        B. 최근 20일 최저가
        C. 매수가 − ATR(14) × 1.5  (변동성 기반)

    Returns::
        {
          "stop_loss"      : int,    # 최종 손절선
          "method"         : str,    # "직전저점" / "3% 하락" / "ATR×1.5"
          "stop_by_3pct"   : int,    # 후보 A
          "recent_low_20d" : int,    # 후보 B
          "stop_by_atr"    : int | None,  # 후보 C
          "buy_price"      : int,    # 기준 매수가
          "loss_pct"       : float,  # 손절 시 손실률 (%)
        }
    """
    low_col  = _col(df, "저가",  "Low")
    high_col = _col(df, "고가",  "High")
    close    = _col(df, "종가",  "Close")

    recent_low = int(low_col.tail(20).min())

    points = buy_points.get("buy_points", [])
    if points:
        buy_price = points[0]["price"]
    else:
        buy_price = int(close.iloc[-1])

    stop_3pct = int(buy_price * 0.97)

    atr = _calc_atr(high_col, low_col, close, period=14)
    stop_atr = int(buy_price - atr * 1.5) if atr else None

    candidates: dict[str, int] = {"3% 하락": stop_3pct, "직전저점": recent_low}
    if stop_atr:
        candidates["ATR×1.5"] = stop_atr

    method    = min(candidates, key=lambda k: candidates[k])
    stop_loss = candidates[method]
    loss_pct  = round((stop_loss - buy_price) / buy_price * 100, 1)

    return {
        "stop_loss"     : stop_loss,
        "method"        : method,
        "stop_by_3pct"  : stop_3pct,
        "recent_low_20d": recent_low,
        "stop_by_atr"   : stop_atr,
        "buy_price"     : buy_price,
        "loss_pct"      : loss_pct,
    }


# ---------------------------------------------------------------------------
# 6. 목표가
# ---------------------------------------------------------------------------

def find_target_price(
    buy_points: dict,
    resistance_lines: dict,
    df: pd.DataFrame,
    indicators_result: dict | None = None,
) -> dict:
    """목표가를 계산한다.

    세 후보 중 가장 보수적인(낮은) 값을 1차 목표가로 설정한다:
        A. P&F 수직 카운트 목표가
        B. 1순위 저항선 가격
        C. 1순위 매수 타점 +10%

    Returns::
        {
          "target_primary"   : int,          # 1차 목표가
          "target_method"    : str,          # 산출 근거
          "target_pnf"       : int | None,
          "target_resistance": int | None,
          "target_10pct"     : int,
          "buy_price"        : int,
          "potential_return" : float,        # 예상 수익률 (%)
          "risk_reward"      : float | None, # 손익비 (목표가/손절폭)
        }
    """
    close   = _col(df, "종가", "Close")
    points  = buy_points.get("buy_points", [])
    buy_price = points[0]["price"] if points else int(close.iloc[-1])

    # ── 후보 A: P&F 목표가 ────────────────────────────────────────────────
    pnf_target = _pnf_target(indicators_result or {}, df)

    # ── 후보 B: 1순위 저항선 ─────────────────────────────────────────────
    resistance_target: int | None = None
    all_res = resistance_lines.get("all", [])
    # 매수가보다 높은 저항선 중 가장 가까운 것
    above = [r for r in all_res if r["price"] > buy_price]
    if above:
        resistance_target = min(above, key=lambda x: x["price"])["price"]

    # ── 후보 C: 매수 타점 +10% ───────────────────────────────────────────
    target_10pct = int(buy_price * 1.10)

    # ── 가장 보수적인 값 선택 ────────────────────────────────────────────
    valid = {
        "P&F 목표가"  : pnf_target,
        "1차 저항선"  : resistance_target,
        "+10% 목표"  : target_10pct,
    }
    valid_filtered = {k: v for k, v in valid.items() if v and v > buy_price}

    if valid_filtered:
        target_method   = min(valid_filtered, key=lambda k: valid_filtered[k])
        target_primary  = valid_filtered[target_method]
    else:
        target_primary  = target_10pct
        target_method   = "+10% 목표"

    potential_return = round((target_primary - buy_price) / buy_price * 100, 1)

    # ── 손익비 계산 (손절선이 있으면) ────────────────────────────────────
    # stop_loss 는 caller가 find_stop_loss()로 별도 계산하므로 여기서는 -3% 기준
    stop_estimate = int(buy_price * 0.97)
    loss_amt      = buy_price - stop_estimate
    gain_amt      = target_primary - buy_price
    risk_reward   = round(gain_amt / loss_amt, 2) if loss_amt > 0 else None

    return {
        "target_primary"   : target_primary,
        "target_method"    : target_method,
        "target_pnf"       : pnf_target,
        "target_resistance": resistance_target,
        "target_10pct"     : target_10pct,
        "buy_price"        : buy_price,
        "potential_return" : potential_return,
        "risk_reward"      : risk_reward,
    }
