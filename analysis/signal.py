# 매매 신호 종합 모듈
# indicators/ 폴더의 모든 지표 결과를 받아서
# +1 / 0 / -1 점수 → 가중 환산 → 0~100점 종합 점수와 매매 의견을 반환한다.
#
# 점수 체계
#   각 지표: 긍정 +1 / 중립 0 / 부정 -1
#   그룹 점수 = Σ지표점수 / 지표수  →  [-1, +1]
#   종합 점수 = (추세×0.3 + 타이밍×0.4 + 모멘텀×0.3 + 1) × 50  →  [0, 100]
#
# 의견 기준
#   70 이상 : 강력매수
#   50~70   : 매수
#   30~50   : 중립
#   30 미만  : 관망

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# 내부 데이터 구조
# ---------------------------------------------------------------------------

@dataclass
class _SignalItem:
    """개별 지표 신호 정보."""
    key       : str        # 지표 식별자
    group     : str        # 'trend' | 'timing' | 'momentum'
    score     : int        # +1 / 0 / -1
    label     : str        # 표시 이름 (예: "이동평균")
    reason    : str        # 신호 근거 문장 (예: "5·20·60·120일 정배열")
    priority  : float      # 그룹 내 중요도 (높을수록 우선 노출)
    raw       : dict       # 원시 지표 값


# ---------------------------------------------------------------------------
# 점수 판정 함수
# ---------------------------------------------------------------------------

def _score_ma(r: dict) -> tuple[int, str]:
    """이동평균 점수 판정."""
    if r.get("is_aligned"):
        return +1, f"5·20·60·120일 정배열 (MA5={r.get('ma5'):,.0f})"
    price = r.get("ma5", 0)
    ma20  = r.get("ma20", 1)
    if price and ma20 and price < ma20:
        return -1, f"가격이 MA20 하회 (현재가<MA20={ma20:,.0f})"
    return 0, "이동평균 혼재 상태"


def _score_ichimoku(r: dict) -> tuple[int, str]:
    """일목균형표 점수 판정."""
    above  = r.get("above_cloud", False)
    tk_gt  = r.get("tenkan_gt_kijun", False)
    if above and tk_gt:
        return +1, "구름 위 + 전환선>기준선 (상승 기조)"
    if not above and not tk_gt:
        return -1, "구름 아래 + 전환선<기준선 (하락 기조)"
    return 0, "구름 내부 또는 혼재 신호"


def _score_dmi(r: dict) -> tuple[int, str]:
    """DMI/ADX 점수 판정."""
    if r.get("is_trending_up"):
        return +1, f"+DI>{r.get('minus_di'):.1f}, ADX={r.get('adx'):.1f} 상승 추세"
    adx       = r.get("adx", 0) or 0
    plus_di   = r.get("plus_di", 0) or 0
    minus_di  = r.get("minus_di", 0) or 0
    if adx >= 25 and minus_di > plus_di:
        return -1, f"-DI>{plus_di:.1f}, ADX={adx:.1f} 하락 추세 우위"
    return 0, f"ADX={adx:.1f} 추세 미형성"


def _score_grid(r: dict) -> tuple[int, str]:
    """그물(그리드) 차트 점수 판정."""
    cnt = r.get("above_count", 0) or 0
    if cnt >= 5:
        return +1, f"가격이 6개 이동평균 중 {cnt}개 상회"
    if cnt <= 1:
        return -1, f"가격이 6개 이동평균 중 {cnt}개만 상회"
    return 0, f"가격이 6개 이동평균 중 {cnt}개 상회 (중립)"


def _score_rsi(r: dict) -> tuple[int, str]:
    """RSI 점수 판정."""
    rsi = r.get("rsi", 50) or 50
    if r.get("in_zone"):          # 40~65
        return +1, f"RSI {rsi:.1f} — 상승 구간 (40~65)"
    if rsi > 70:
        return -1, f"RSI {rsi:.1f} — 과매수 (70 초과)"
    if rsi < 30:
        return -1, f"RSI {rsi:.1f} — 과매도 (30 미만)"
    return 0, f"RSI {rsi:.1f} — 중립 구간"


def _score_macd(r: dict) -> tuple[int, str]:
    """MACD 점수 판정."""
    if r.get("golden_cross"):
        return +1, f"MACD 골든크로스 (히스토그램={r.get('histogram'):+.0f})"
    if r.get("hist_increasing"):
        return +1, f"MACD 히스토그램 상승 중 (={r.get('histogram'):+.0f})"
    hist = r.get("histogram", 0) or 0
    macd = r.get("macd", 0) or 0
    if hist < 0 and macd < 0:
        return -1, f"MACD 음수 + 히스토그램 감소 (={hist:+.0f})"
    return 0, f"MACD 신호 중립 (히스토={r.get('histogram'):+.0f})"


def _score_stoch(r: dict) -> tuple[int, str]:
    """스토캐스틱 점수 판정."""
    if r.get("golden_cross"):
        return +1, f"%K{r.get('k'):.0f} 골든크로스"
    if r.get("oversold_bounce"):
        return +1, f"%K{r.get('k'):.0f} 과매도 반등"
    k = r.get("k", 50) or 50
    d = r.get("d", 50) or 50
    if k > 80 and d > 80:
        return -1, f"%K={k:.0f} / %D={d:.0f} — 과매수 구간"
    return 0, f"%K={k:.0f} / %D={d:.0f} — 중립"


def _score_bb(r: dict) -> tuple[int, str]:
    """볼린저밴드 점수 판정."""
    if r.get("breakout_up"):
        return +1, f"상단 밴드 돌파 (상단={r.get('upper'):,.0f})"
    upper  = r.get("upper", 0) or 0
    lower  = r.get("lower", 0) or 0
    middle = r.get("middle", 0) or 0
    # 하단 밴드 이탈
    if lower > 0 and upper > 0:
        # price를 middle 기준으로 추정할 수 없어 squeeze 활용
        if r.get("squeeze") and middle > 0:
            return 0, f"볼린저밴드 수축 (BW={r.get('bandwidth'):,.0f})"
    # 단순히 breakout_up=False면 0
    return 0, f"밴드 내 위치 (상단={upper:,.0f} / 하단={lower:,.0f})"


def _score_cci(r: dict) -> tuple[int, str]:
    """CCI 점수 판정."""
    cci = r.get("cci", 0) or 0
    if r.get("oversold_bounce"):
        return +1, f"CCI {cci:.0f} — 과매도 반등"
    if cci > 100:
        return -1, f"CCI {cci:.0f} — 과매수 영역 (100 초과)"
    if cci < -100:
        return -1, f"CCI {cci:.0f} — 과매도 영역 (-100 미만)"
    return 0, f"CCI {cci:.0f} — 중립 구간"


def _score_co(r: dict) -> tuple[int, str]:
    """Chaikin Oscillator 점수 판정."""
    if r.get("zero_cross_up"):
        return +1, "CO 제로선 상향 돌파 (매집 전환)"
    co = r.get("co", 0) or 0
    if co < 0:
        return -1, f"CO 음수 ({co:+.0f}) — 분산 우위"
    return 0, f"CO 양수 ({co:+.0f}) — 매집 진행 중"


def _score_surge(r: dict) -> tuple[int, str]:
    """거래량 급증 점수 판정."""
    ratio = r.get("ratio", 1.0) or 1.0
    if r.get("is_surge"):
        return +1, f"거래량 급증 (평균 대비 {ratio:.1f}배)"
    if ratio < 0.5:
        return -1, f"거래량 부진 (평균 대비 {ratio:.1f}배)"
    return 0, f"거래량 보통 (평균 대비 {ratio:.1f}배)"


def _score_psych(r: dict) -> tuple[int, str]:
    """투자심리선 점수 판정."""
    val = r.get("value", 50) or 50
    if r.get("in_zone"):          # 25~75
        return +1, f"심리선 {val:.0f}% — 안정 구간 (25~75)"
    if val > 75:
        return -1, f"심리선 {val:.0f}% — 과열 (75 초과)"
    return -1, f"심리선 {val:.0f}% — 침체 (25 미만)"


def _score_disparity(r: dict) -> tuple[int, str]:
    """이격도 점수 판정."""
    d20 = r.get("disparity20", 100) or 100
    if r.get("in_zone"):          # 98~108
        return +1, f"이격도 MA20 기준 {d20:.1f}% — 적정 구간"
    if d20 > 115:
        return -1, f"이격도 MA20 기준 {d20:.1f}% — 과도 이격 (과매수)"
    if d20 < 90:
        return -1, f"이격도 MA20 기준 {d20:.1f}% — 과도 이격 (과매도)"
    return 0, f"이격도 MA20 기준 {d20:.1f}% — 중립 범위"


def _score_tlb(r: dict) -> tuple[int, str]:
    """삼선전환도 점수 판정."""
    if r.get("is_reversal_to_up"):
        return +1, "삼선전환도 상승 전환 (양전환)"
    ctype = r.get("current_type", "")
    if ctype == "down":
        return -1, "삼선전환도 하락 추세 진행 중"
    if ctype == "up":
        return 0, "삼선전환도 상승 추세 (전환 신호 없음)"
    return 0, "삼선전환도 신호 없음"


# ---------------------------------------------------------------------------
# 핵심 근거 문장 생성
# ---------------------------------------------------------------------------

_POSITIVE_PREFIX = [
    "강력 지지: ",
    "주목 신호: ",
]
_NEGATIVE_PREFIX = "주의 신호: "


def _build_reasons(items: list[_SignalItem]) -> list[str]:
    """신호 아이템에서 핵심 근거 3가지를 생성한다.

    양수 신호 중 priority 상위 2개 + 음수 신호 중 priority 최상위 1개.
    음수 신호가 없으면 중립(0) 신호 중 priority 최상위 1개로 대체한다.
    """
    positives = sorted(
        [i for i in items if i.score == +1],
        key=lambda x: x.priority, reverse=True,
    )
    negatives = sorted(
        [i for i in items if i.score == -1],
        key=lambda x: x.priority, reverse=True,
    )
    neutrals = sorted(
        [i for i in items if i.score == 0],
        key=lambda x: x.priority, reverse=True,
    )

    reasons: list[str] = []

    for idx, item in enumerate(positives[:2]):
        prefix = _POSITIVE_PREFIX[idx] if idx < len(_POSITIVE_PREFIX) else "참고: "
        reasons.append(f"{prefix}{item.label} — {item.reason}")

    warning = negatives[0] if negatives else (neutrals[0] if neutrals else None)
    if warning:
        reasons.append(f"{_NEGATIVE_PREFIX}{warning.label} — {warning.reason}")

    return reasons


# ---------------------------------------------------------------------------
# 공개 함수
# ---------------------------------------------------------------------------

def generate_signal(indicators_result: dict[str, Any]) -> dict:
    """모든 지표 결과를 받아 종합 매매 신호를 생성한다.

    Args:
        indicators_result: 각 지표 함수의 반환값을 담은 딕셔너리.
            필수 키: 'ma', 'ichimoku', 'dmi', 'grid',
                     'rsi', 'macd', 'stochastic', 'bollinger', 'cci', 'co',
                     'volume_surge', 'psychology', 'disparity', 'three_line_break'
            없는 키는 빈 dict({})로 처리된다.

    Returns::
        {
          "opinion"         : str,          # "강력매수" / "매수" / "중립" / "관망"
          "score"           : float,        # 0 ~ 100
          "trend_score"     : float,        # 추세 그룹 환산 점수 0~100
          "timing_score"    : float,        # 타이밍 그룹 환산 점수 0~100
          "momentum_score"  : float,        # 모멘텀 그룹 환산 점수 0~100
          "trend_raw"       : float,        # 추세 그룹 원시 점수 -1~+1
          "timing_raw"      : float,        # 타이밍 그룹 원시 점수 -1~+1
          "momentum_raw"    : float,        # 모멘텀 그룹 원시 점수 -1~+1
          "reasons"         : list[str],    # 핵심 근거 3가지
          "signals"         : list[dict],   # 지표별 상세 신호 목록
            # 각 원소: {key, group, score, label, reason, priority}
        }
    """

    def _get(key: str) -> dict:
        return indicators_result.get(key) or {}

    # ── 지표별 점수 판정 ─────────────────────────────────────────────────
    # (key, group, score_fn, raw_data_key, label, priority)
    _SPECS: list[tuple[str, str, Any, str, str, float]] = [
        # 추세 (가중치 30%) — priority: 1.0~0.7
        ("ma",             "trend",    _score_ma,        "ma",             "이동평균",         1.00),
        ("ichimoku",       "trend",    _score_ichimoku,  "ichimoku",       "일목균형표",       0.90),
        ("dmi",            "trend",    _score_dmi,       "dmi",            "DMI/ADX",          0.80),
        ("grid",           "trend",    _score_grid,      "grid",           "그물차트",         0.70),
        # 타이밍 (가중치 40%) — priority: 1.0~0.5
        ("rsi",            "timing",   _score_rsi,       "rsi",            "RSI",              1.00),
        ("macd",           "timing",   _score_macd,      "macd",           "MACD",             0.90),
        ("stochastic",     "timing",   _score_stoch,     "stochastic",     "스토캐스틱",       0.80),
        ("bollinger",      "timing",   _score_bb,        "bollinger",      "볼린저밴드",       0.70),
        ("cci",            "timing",   _score_cci,       "cci",            "CCI",              0.60),
        ("co",             "timing",   _score_co,        "co",             "Chaikin Osc.",     0.50),
        # 모멘텀 (가중치 30%) — priority: 1.0~0.7
        ("volume_surge",   "momentum", _score_surge,     "volume_surge",   "거래량",           1.00),
        ("psychology",     "momentum", _score_psych,     "psychology",     "투자심리선",       0.90),
        ("disparity",      "momentum", _score_disparity, "disparity",      "이격도",           0.80),
        ("three_line_break","momentum",_score_tlb,       "three_line_break","삼선전환도",      0.70),
    ]

    items: list[_SignalItem] = []
    for key, group, score_fn, data_key, label, priority in _SPECS:
        raw               = _get(data_key)
        score, reason     = score_fn(raw)
        items.append(_SignalItem(
            key=key, group=group, score=score,
            label=label, reason=reason,
            priority=priority, raw=raw,
        ))

    # ── 그룹별 원시 점수 [-1, +1] ─────────────────────────────────────────
    def _group_raw(group: str) -> float:
        group_items = [i for i in items if i.group == group]
        if not group_items:
            return 0.0
        return sum(i.score for i in group_items) / len(group_items)

    trend_raw    = _group_raw("trend")
    timing_raw   = _group_raw("timing")
    momentum_raw = _group_raw("momentum")

    # ── 종합 가중 점수 [0, 100] ──────────────────────────────────────────
    weighted = trend_raw * 0.30 + timing_raw * 0.40 + momentum_raw * 0.30
    score    = round((weighted + 1) * 50, 1)

    # ── 그룹별 0~100 환산 점수 ────────────────────────────────────────────
    def _to_100(raw: float) -> float:
        return round((raw + 1) * 50, 1)

    # ── 의견 ─────────────────────────────────────────────────────────────
    if score >= 70:
        opinion = "강력매수"
    elif score >= 50:
        opinion = "매수"
    elif score >= 30:
        opinion = "중립"
    else:
        opinion = "관망"

    # ── 핵심 근거 ─────────────────────────────────────────────────────────
    reasons = _build_reasons(items)

    # ── 지표별 상세 목록 (직렬화 가능한 dict 형태) ────────────────────────
    signals = [
        {
            "key"     : i.key,
            "group"   : i.group,
            "score"   : i.score,
            "label"   : i.label,
            "reason"  : i.reason,
            "priority": i.priority,
        }
        for i in items
    ]

    return {
        "opinion"        : opinion,
        "score"          : score,
        "trend_score"    : _to_100(trend_raw),
        "timing_score"   : _to_100(timing_raw),
        "momentum_score" : _to_100(momentum_raw),
        "trend_raw"      : round(trend_raw,    3),
        "timing_raw"     : round(timing_raw,   3),
        "momentum_raw"   : round(momentum_raw, 3),
        "reasons"        : reasons,
        "signals"        : signals,
    }
