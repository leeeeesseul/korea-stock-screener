# 종합 분석 리포트 모듈
# chart.py, fundamental.py, signal.py의 결과를 받아
# 정해진 형식으로 콘솔에 출력하고 txt 파일로 저장한다.

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import FinanceDataReader as fdr


# ---------------------------------------------------------------------------
# 내부 유틸
# ---------------------------------------------------------------------------

_SEP_WIDE  = "=" * 44
_SEP_THIN  = "-" * 44
_NAME_CACHE: dict[str, str] = {}


def _get_name(ticker: str) -> str:
    """종목 코드로 한글 종목명을 반환한다. 조회 실패 시 코드 그대로 반환."""
    if ticker in _NAME_CACHE:
        return _NAME_CACHE[ticker]
    try:
        df = fdr.StockListing("KRX")
        row = df[df["Code"] == ticker]
        name = str(row["Name"].iloc[0]) if not row.empty else ticker
    except Exception:
        name = ticker
    _NAME_CACHE[ticker] = name
    return name


def _get_current_price(ticker: str) -> int | None:
    """당일(또는 최근 거래일) 종가를 반환한다."""
    try:
        df = fdr.StockListing("KRX")
        row = df[df["Code"] == ticker]
        if not row.empty:
            return int(row["Close"].iloc[0])
    except Exception:
        pass
    return None


def _fmt_num(val: float | int | None, suffix: str = "", decimals: int = 1,
             sign: bool = False) -> str:
    """숫자를 포맷한다. None이면 'N/A'."""
    if val is None:
        return "N/A"
    try:
        fmt = f"{'+' if sign else ''}{val:,.{decimals}f}{suffix}"
        return fmt
    except (TypeError, ValueError):
        return "N/A"


def _fmt_price(val: float | int | None) -> str:
    if val is None:
        return "N/A"
    return f"{int(val):,}원"


def _sig_by_key(signals: list[dict], key: str) -> dict:
    """key로 지표 신호 항목을 찾는다. 없으면 빈 dict."""
    for s in signals:
        if s.get("key") == key:
            return s
    return {}


def _score_mark(score: int) -> str:
    return {1: "✓", 0: "─", -1: "✗"}.get(score, "─")


def _reason_text(reasons: list[str], idx: int) -> str:
    """reasons[idx]에서 'PREFIX: ' 부분을 제거하고 반환한다."""
    if idx >= len(reasons):
        return ""
    r = reasons[idx]
    for prefix in ("강력 지지: ", "주목 신호: ", "주의 신호: "):
        if r.startswith(prefix):
            return r[len(prefix):]
    return r


# ---------------------------------------------------------------------------
# 타점 섹션 헬퍼
# ---------------------------------------------------------------------------

def _stars(count: int) -> str:
    if count >= 3:
        return "★★★"
    if count == 2:
        return "★★"
    if count == 1:
        return "★"
    return "   "


def _section_targets(targets: dict) -> list[str]:
    """매수·매도 타점, 손절선, 목표가, 지지선, 저항선 섹션."""
    lines = ["[매매 타점 분석]"]

    # ── 매수 타점 ─────────────────────────────────────────────────────────
    immediate = targets.get("immediate", [])
    watching  = targets.get("watching",  [])
    # 구형 호환: immediate/watching 키가 없으면 buy_points에서 tier로 분류
    if not immediate and not watching:
        for pt in targets.get("buy_points", []):
            if pt.get("tier") == "즉시매수":
                immediate.append(pt)
            else:
                watching.append(pt)

    if immediate or watching:
        lines.append("  [매수 타점]")
        if immediate:
            lines.append("    ▶ 즉시 매수 가능 (현재가 근접)")
            for pt in immediate:
                stars = _stars(pt.get("condition_count", 0))
                low   = pt.get("entry_zone_low")
                high  = pt.get("entry_zone_high")
                conds = ", ".join(pt.get("conditions_met", [])) or "─"
                zone  = f"{_fmt_price(low)} ~ {_fmt_price(high)}" if low and high else _fmt_price(pt.get("price"))
                dist  = pt.get("distance_pct", 0)
                lines.append(f"      {stars}  진입구간: {zone}  (현재가 -{dist:.1f}%)")
                lines.append(f"           조건: {conds}")
                lines.append(f"           지지: {pt.get('support_sources','')}")
        if watching:
            lines.append("    ▶ 분할매수 목표가 (하락 대기)")
            for pt in watching:
                dist = pt.get("distance_pct", 0)
                p    = pt.get("price")
                src  = pt.get("support_sources", "")
                lines.append(f"      ─  {_fmt_price(p)}  (현재가 -{dist:.1f}% 하락 시 / {src})")
    else:
        lines.append("  [매수 타점]  해당 없음")
        lines.append("    → 현재 진입 타이밍 아님. 지지선 근접 시 재확인 권장")

    lines.append("")

    # ── 즉시매도 신호 ─────────────────────────────────────────────────────
    imm_sigs = targets.get("immediate_signals", [])
    if imm_sigs:
        lines.append("  [즉시매도 검토 신호]")
        for sig in imm_sigs:
            lines.append(f"    ⚠  {sig}")
        lines.append("")

    # ── 매도 타점 ─────────────────────────────────────────────────────────
    sell_pts = targets.get("sell_points", [])
    if sell_pts:
        lines.append("  [매도 타점]  (저항선 기반 익절 구간)")
        for pt in sell_pts[:3]:
            stars = _stars(pt.get("condition_count", 0))
            low   = pt.get("exit_zone_low")   or pt.get("entry_zone_low")
            high  = pt.get("exit_zone_high")  or pt.get("entry_zone_high")
            price = pt.get("price")
            conds = ", ".join(pt.get("conditions_met", [])) or "─"
            zone  = f"{_fmt_price(low)} ~ {_fmt_price(high)}" if low and high else _fmt_price(price)
            lines.append(f"    {stars}  매도구간: {zone}  (+{pt.get('distance_pct', 0):.1f}%)")
            lines.append(f"         조건: {conds}")
            lines.append(f"         저항: {pt.get('resistance_sources', pt.get('support_sources',''))}")
    else:
        lines.append("  [매도 타점]  해당 없음")

    lines.append("")

    # ── 손절선 ────────────────────────────────────────────────────────────
    sl = targets.get("stop_loss", {})
    sl_price = sl.get("stop_loss") if isinstance(sl, dict) else sl
    method   = sl.get("method", "") if isinstance(sl, dict) else ""
    loss_pct = sl.get("loss_pct") if isinstance(sl, dict) else None
    sl_detail = f"  ({method}, {_fmt_num(loss_pct, '%', 1)})" if method else ""
    lines.append(f"  [손절선]  {_fmt_price(sl_price)}{sl_detail}")

    lines.append("")

    # ── 목표가 ────────────────────────────────────────────────────────────
    tp = targets.get("target_price", {})
    if isinstance(tp, dict):
        t1     = tp.get("target_primary")
        t1_how = tp.get("target_method", "")
        # 2차 목표: P&F / 저항선 / +10% 중 1차보다 큰 두 번째 후보
        candidates_2nd = [
            tp.get("target_pnf"),
            tp.get("target_resistance"),
            tp.get("target_10pct"),
        ]
        t2 = next((v for v in sorted(filter(None, candidates_2nd)) if t1 and v > t1), None)
        rr  = tp.get("risk_reward")
        ret = tp.get("potential_return")
        rr_str  = f"  (손익비 {rr:.1f}:1)" if rr is not None else ""
        ret_str = f"  (예상수익 {_fmt_num(ret, '%', 1)})" if ret is not None else ""
        t1_str  = f"{_fmt_price(t1)}({t1_how})" if t1_how else _fmt_price(t1)
        lines.append(f"  [목표가]  1차: {t1_str}{ret_str}{rr_str}")
        if t2:
            lines.append(f"           2차: {_fmt_price(t2)}")
    else:
        lines.append(f"  [목표가]  {_fmt_price(tp)}")

    lines.append("")

    # ── 지지선 ────────────────────────────────────────────────────────────
    support = targets.get("support", {})
    strong_sup = support.get("strong", [])
    weak_sup   = support.get("weak",   [])

    lines.append("  [지지선]")
    if strong_sup:
        for lv in strong_sup[:3]:
            price = lv.get("price") if isinstance(lv, dict) else lv
            srcs  = lv.get("source_names", "") if isinstance(lv, dict) else ""
            lines.append(f"    강한  {_fmt_price(price)}  ({srcs})")
    if weak_sup:
        for lv in weak_sup[:3]:
            price = lv.get("price") if isinstance(lv, dict) else lv
            srcs  = lv.get("source_names", "") if isinstance(lv, dict) else ""
            lines.append(f"    보통  {_fmt_price(price)}  ({srcs})")
    if not strong_sup and not weak_sup:
        lines.append("    해당 없음")

    lines.append("")

    # ── 저항선 ────────────────────────────────────────────────────────────
    resistance = targets.get("resistance", {})
    strong_res = resistance.get("strong", [])
    weak_res   = resistance.get("weak",   [])

    lines.append("  [저항선]")
    if strong_res:
        for lv in strong_res[:3]:
            price = lv.get("price") if isinstance(lv, dict) else lv
            srcs  = lv.get("source_names", "") if isinstance(lv, dict) else ""
            lines.append(f"    강한  {_fmt_price(price)}  ({srcs})")
    if weak_res:
        for lv in weak_res[:3]:
            price = lv.get("price") if isinstance(lv, dict) else lv
            srcs  = lv.get("source_names", "") if isinstance(lv, dict) else ""
            lines.append(f"    보통  {_fmt_price(price)}  ({srcs})")
    if not strong_res and not weak_res:
        lines.append("    해당 없음")

    return lines


# ---------------------------------------------------------------------------
# 섹션 빌더
# ---------------------------------------------------------------------------

def _section_opinion(signal: dict) -> list[str]:
    opinion = signal.get("opinion", "N/A")
    score   = signal.get("score", 0)
    reasons = signal.get("reasons", [])

    lines = [
        f"[종합 의견] {opinion} ({score:.0f}점)",
        f"  추세 {signal.get('trend_score',0):.0f}점 "
        f"/ 타이밍 {signal.get('timing_score',0):.0f}점 "
        f"/ 모멘텀 {signal.get('momentum_score',0):.0f}점",
    ]

    labels = ["근거1", "근거2", "주의 "]
    for i, label in enumerate(labels):
        text = _reason_text(reasons, i)
        if text:
            lines.append(f"  ▶ {label}: {text}")

    return lines


def _section_price(ticker: str, fund: dict) -> list[str]:
    price = _get_current_price(ticker)
    h52   = fund.get("week52_high")
    l52   = fund.get("week52_low")
    pos   = fund.get("week52_position")

    h52_str = f"{_fmt_price(h52)} (현재 {_fmt_num(pos, '%', 1)} 위치)" if h52 else "N/A"

    return [
        "[현재가 정보]",
        f"  현재가:    {_fmt_price(price)}",
        f"  52주 고가: {h52_str}",
        f"  52주 저가: {_fmt_price(l52)}",
    ]


def _section_fundamental(fund: dict) -> list[str]:
    per  = _fmt_num(fund.get("per"),  "배", 2)
    pbr  = _fmt_num(fund.get("pbr"),  "배", 2)
    roe  = _fmt_num(fund.get("roe"),  "%",  1)
    eps  = _fmt_num(fund.get("eps"),  "원", 0)
    debt = _fmt_num(fund.get("debt_ratio"),    "%", 1)
    curr = _fmt_num(fund.get("current_ratio"), "%", 1)

    # 최근 4분기 손익 (억원)
    rev = fund.get("revenue_recent", [])
    opi = fund.get("op_income_recent", [])
    rev_str = " → ".join(f"{int(v/100):,}" for v in rev[-4:]) if rev else "N/A"
    opi_str = " → ".join(f"{int(v/100):,}" for v in opi[-4:]) if opi else "N/A"

    lines = [
        "[재무 지표]",
        f"  PER: {per}   PBR: {pbr}   ROE: {roe}",
        f"  EPS: {eps}   부채비율: {debt}   유동비율: {curr}",
        f"  매출액 (십억, 최근4Q):  {rev_str}",
        f"  영업이익(십억, 최근4Q): {opi_str}",
    ]
    return lines


def _section_technical(signal: dict) -> list[str]:
    sigs = signal.get("signals", [])

    # 표시할 지표 목록: (key, 표시명, score별 설명)
    ITEMS: list[tuple[str, str, dict[int, str]]] = [
        ("ma",             "이동평균",   {1: "정배열",      0: "혼재",       -1: "역배열"}),
        ("ichimoku",       "일목균형표", {1: "구름 위",     0: "구름 내부",  -1: "구름 아래"}),
        ("dmi",            "DMI/ADX",    {1: "추세 상승",   0: "추세 미형성",-1: "추세 하락"}),
        ("rsi",            "RSI",        {}),   # reason 직접 사용
        ("macd",           "MACD",       {1: "골든크로스",  0: "중립",       -1: "데드크로스"}),
        ("stochastic",     "스토캐스틱", {1: "반등 신호",   0: "중립",       -1: "과매수"}),
        ("bollinger",      "볼린저밴드", {1: "상단 돌파",   0: "정상",       -1: "하단 이탈"}),
        ("volume_surge",   "거래량",     {1: "급증",        0: "보통",       -1: "부진"}),
    ]

    lines = ["[기술적 지표 요약]"]
    for key, label, desc_map in ITEMS:
        s     = _sig_by_key(sigs, key)
        score = s.get("score", 0)
        mark  = _score_mark(score)

        if not desc_map:
            # reason 텍스트를 그대로 사용 (RSI 등)
            text = s.get("reason", "N/A")
        else:
            text = desc_map.get(score, "─")

        lines.append(f"  {label:<10}: {text} {mark}")

    return lines


def _section_investor(fund: dict) -> list[str]:
    foreign = fund.get("foreign_net_buy")
    instit  = fund.get("institution_net_buy")

    def _fmt_inv(val: int | None) -> str:
        if val is None:
            return "N/A"
        return f"{val:+,}주"

    return [
        "[외국인·기관 (최근 20일 순매수)]",
        f"  외국인: {_fmt_inv(foreign)}",
        f"  기관:   {_fmt_inv(instit)}",
    ]


def _section_scores(signal: dict) -> list[str]:
    """지표별 +1/0/-1 점수 전체를 그룹별로 출력한다."""
    sigs = signal.get("signals", [])
    GROUP_LABEL = {"trend": "추세", "timing": "타이밍", "momentum": "모멘텀"}
    MARK = {1: "▲", 0: "━", -1: "▼"}

    lines = ["[지표별 신호]"]
    prev_group = None
    for s in sigs:
        group = s.get("group", "")
        if group != prev_group:
            lines.append(f"  ── {GROUP_LABEL.get(group, group)} ──")
            prev_group = group
        mark   = MARK.get(s.get("score", 0), "━")
        label  = s.get("label", "")
        reason = s.get("reason", "")
        lines.append(f"  {mark} {label:<12}: {reason}")

    return lines


# ---------------------------------------------------------------------------
# 공개 함수
# ---------------------------------------------------------------------------

def print_report(
    ticker:      str,
    signal:      dict[str, Any],
    fundamental: dict[str, Any],
    chart_path:  str | None,
    targets:     dict[str, Any] | None = None,
    output_dir:  str = "output/reports",
    save_txt:    bool = True,
) -> str:
    """종합 분석 리포트를 콘솔에 출력하고 txt 파일로 저장한다.

    Args:
        ticker:      종목 코드 (예: "005930")
        signal:      generate_signal() 반환값
        fundamental: get_fundamental() 반환값
        chart_path:  draw_chart() 반환값 (PNG 파일 경로, None 허용)
        output_dir:  txt 파일 저장 폴더 (기본값: output/reports)
        save_txt:    True이면 txt 파일 저장

    Returns:
        리포트 전문 문자열.
    """
    name     = _get_name(ticker)
    now      = datetime.now().strftime("%Y-%m-%d %H:%M")
    date_str = datetime.now().strftime("%Y%m%d_%H%M")

    # ── 섹션 조립 ─────────────────────────────────────────────────────────
    header_block = [
        _SEP_WIDE,
        f"  {name} ({ticker}) 종목 분석 리포트",
        f"  분석일시: {now}",
        _SEP_WIDE,
    ]

    blocks: list[list[str]] = []

    if targets is not None:
        blocks.append(header_block)
        blocks.append(_section_targets(targets))
        blocks.append([_SEP_WIDE])
    else:
        blocks.append(header_block)

    blocks += [
        _section_opinion(signal),
        _section_price(ticker, fundamental),
        _section_fundamental(fundamental),
        _section_technical(signal),
        _section_investor(fundamental),
        _section_scores(signal),
        [_SEP_WIDE,
         f"  차트: {chart_path if chart_path else '생성 안 됨'}",
         _SEP_WIDE],
    ]

    # 빈 줄로 섹션 구분
    report_lines: list[str] = []
    for i, block in enumerate(blocks):
        report_lines.extend(block)
        if i < len(blocks) - 1:
            report_lines.append("")

    report = "\n".join(report_lines)

    # ── 콘솔 출력 ─────────────────────────────────────────────────────────
    print(report)

    # ── txt 저장 ─────────────────────────────────────────────────────────
    if save_txt:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        filepath = str(Path(output_dir) / f"{ticker}_{date_str}.txt")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n리포트 저장: {filepath}")

    return report
