# Notion 업로드 모듈
# 분석 결과(리포트 + 차트)를 Notion 데이터베이스 페이지로 자동 업로드한다.
#
# 사전 준비:
#   1. .env 파일에 NOTION_TOKEN, NOTION_SCREENER_DATABASE_ID, NOTION_ANALYSIS_DATABASE_ID 입력
#   2. Notion 데이터베이스에 integration 연결 (공유 → Connections)
#   3. pip install notion-client python-dotenv

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from notion_client import Client


# ---------------------------------------------------------------------------
# 설정 로드
# ---------------------------------------------------------------------------

def _load_env() -> tuple[str, str, str]:
    """환경변수에서 Notion 인증 정보를 로드한다.

    Returns:
        (token, screener_db_id, analysis_db_id)
        - screener_db_id: NOTION_SCREENER_DATABASE_ID 없으면 NOTION_DATABASE_ID로 fallback
        - analysis_db_id: NOTION_ANALYSIS_DATABASE_ID 없으면 NOTION_DATABASE_ID로 fallback
    """
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    token    = os.getenv("NOTION_TOKEN", "")
    fallback = os.getenv("NOTION_DATABASE_ID", "")

    screener_db_id = os.getenv("NOTION_SCREENER_DATABASE_ID", "") or fallback
    analysis_db_id = os.getenv("NOTION_ANALYSIS_DATABASE_ID", "") or fallback

    return token, screener_db_id, analysis_db_id


# ---------------------------------------------------------------------------
# 날짜별 페이지 누적
# ---------------------------------------------------------------------------

def _find_or_create_today_page(
    client: Client,
    db_id: str,
    page_title_prefix: str,
) -> tuple[str, str]:
    """오늘 날짜 페이지를 DB에서 찾거나, 없으면 새로 생성한다.

    Args:
        client:             Notion Client 인스턴스
        db_id:              대상 데이터베이스 ID
        page_title_prefix:  페이지 제목 앞부분 (예: "스크리닝", "분석")

    Returns:
        (page_id, mode)
        - mode: "created"  — 오늘 날짜 페이지를 새로 만든 경우
                "appended" — 기존 페이지를 찾은 경우 (하단에 내용 추가 예정)
    """
    today      = datetime.now().strftime("%Y-%m-%d")
    page_title = f"{page_title_prefix} {today}"

    # ── 오늘 날짜 페이지 검색 (requests 직접 호출 — notion-client 3.x 호환) ──
    try:
        token = client.options.auth
        resp = requests.post(
            f"https://api.notion.com/v1/databases/{db_id}/query",
            headers={
                "Authorization": f"Bearer {token}",
                "Notion-Version": "2022-06-28",
                "Content-Type": "application/json",
            },
            json={"filter": {"property": "title", "title": {"contains": today}}},
            timeout=15,
        )
        resp.raise_for_status()
        pages = resp.json().get("results", [])
        if pages:
            return pages[0]["id"], "appended"
    except Exception as e:
        print(f"  [Notion] 페이지 검색 실패, 신규 생성으로 전환: {e}")

    # ── 오늘 날짜 페이지 신규 생성 ───────────────────────────────────────────
    try:
        page = client.pages.create(
            parent={"database_id": db_id},
            properties={
                "title": {
                    "title": [{"text": {"content": page_title}}]
                }
            },
        )
        return page["id"], "created"
    except Exception as e:
        raise RuntimeError(f"Notion 페이지 생성 실패: {e}") from e


def _append_section_divider(client: Client, page_id: str, label: str) -> None:
    """페이지 하단에 실행 구분선을 추가한다.

    출력 형태:
        ───────────────────────────────
        🕐 label  HH:MM
    """
    now_str = datetime.now().strftime("%H:%M")
    client.blocks.children.append(
        block_id=page_id,
        children=[
            {"type": "divider", "divider": {}},
            {
                "type": "heading_3",
                "heading_3": {
                    "rich_text": [
                        {
                            "type": "text",
                            "text": {"content": f"🕐 {label}  {now_str}"},
                        }
                    ]
                },
            },
        ],
    )


# ---------------------------------------------------------------------------
# Notion REST API 직접 호출 헬퍼 (API 버전 2022-06-28 고정)
# notion-client 3.x 는 2025-09-03 버전을 사용해 DB 속성 구조가 달라지므로
# 속성 생성·페이지 생성은 requests 로 직접 호출한다.
# ---------------------------------------------------------------------------

_NOTION_API = "https://api.notion.com/v1"
_NOTION_VER  = "2022-06-28"


def _nreq(token: str, method: str, path: str, body: dict | None = None) -> dict:
    """Notion REST API를 호출하고 JSON 응답을 반환한다."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Notion-Version": _NOTION_VER,
        "Content-Type": "application/json",
    }
    resp = requests.request(
        method, f"{_NOTION_API}/{path}",
        headers=headers, json=body, timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# 차트 이미지 업로드
# ---------------------------------------------------------------------------

def _upload_chart(token: str, chart_path: str | None) -> dict | None:
    """차트 PNG를 Notion에 업로드하고 image 블록 dict를 반환한다.
    실패 시 None 반환 (차트 없이 리포트만 올라감).
    """
    if not chart_path or not Path(chart_path).exists():
        return None

    headers = {
        "Authorization": f"Bearer {token}",
        "Notion-Version": "2022-06-28",
    }

    try:
        # 1단계: 업로드 세션 생성
        r1 = requests.post(
            "https://api.notion.com/v1/file_uploads",
            headers=headers,
            json={"name": Path(chart_path).name, "content_type": "image/png"},
            timeout=15,
        )
        r1.raise_for_status()
        file_upload_id = r1.json()["id"]

        # 2단계: 파일 전송
        with open(chart_path, "rb") as f:
            r2 = requests.post(
                f"https://api.notion.com/v1/file_uploads/{file_upload_id}/send",
                headers=headers,
                files={"file": (Path(chart_path).name, f, "image/png")},
                timeout=60,
            )
            r2.raise_for_status()

        return {
            "type": "image",
            "image": {
                "type": "file_upload",
                "file_upload": {"id": file_upload_id},
            },
        }

    except Exception as e:
        print(f"  [Notion] 차트 업로드 실패 (텍스트만 업로드): {e}")
        return None


# ---------------------------------------------------------------------------
# 블록 빌더
# ---------------------------------------------------------------------------

def _h2(text: str) -> dict:
    return {"type": "heading_2",
            "heading_2": {"rich_text": [{"type": "text", "text": {"content": text}}]}}


def _para(text: str, bold: bool = False) -> dict | None:
    text = (text or "").strip()
    if not text:
        return None
    return {"type": "paragraph",
            "paragraph": {"rich_text": [{"type": "text", "text": {"content": text[:2000]},
                                         "annotations": {"bold": bold}}]}}


def _callout(text: str, emoji: str = "📌") -> dict:
    return {"type": "callout",
            "callout": {
                "rich_text": [{"type": "text", "text": {"content": text[:2000]}}],
                "icon": {"type": "emoji", "emoji": emoji},
            }}


def _divider() -> dict:
    return {"type": "divider", "divider": {}}


def _build_blocks(signal: dict, fundamental: dict, targets: dict | None, market: str = "KOSPI", ticker: str = "") -> list[dict]:
    """리포트 섹션을 Notion 블록 리스트로 변환한다."""
    blocks: list[dict] = []

    def add(b):
        if b:
            blocks.append(b)

    MARK = {1: "▲", 0: "━", -1: "▼"}
    GROUP_KO = {"trend": "추세", "timing": "타이밍", "momentum": "모멘텀"}

    # ── 핵심 요약 (페이지 최상단) ─────────────────────────────────────────
    opinion = signal.get("opinion", "N/A")
    score   = int(signal.get("score", 0))

    immediate = targets.get("immediate", []) if targets else []
    watching  = targets.get("watching",  []) if targets else []
    if targets and not immediate and not watching:
        for pt in targets.get("buy_points", []):
            (immediate if pt.get("tier") == "즉시매수" else watching).append(pt)
    entry_label = "즉시매수" if immediate else ("분할매수" if watching else "없음")

    sl       = targets.get("stop_loss", {})   if targets else {}
    tp       = targets.get("target_price", {}) if targets else {}
    sl_price = sl.get("stop_loss")             if isinstance(sl, dict) else None
    t1       = tp.get("target_primary")        if isinstance(tp, dict) else None

    # 업종/테마 (ticker 제공 시)
    sector_str = ""
    themes_str = ""
    if ticker:
        try:
            from data.sector_fetcher import get_sector, get_themes_str
            sector_str = get_sector(ticker)
            themes_str = get_themes_str(ticker, max_themes=5)
        except Exception:
            pass

    summary_lines = [
        f"종합의견: {opinion}  {score}점  |  시장: {market}",
        f"매수타점: {entry_label}  |  손절선: {f'{int(sl_price):,}원' if sl_price else 'N/A'}  |  목표가: {f'{int(t1):,}원' if t1 else 'N/A'}",
    ]
    if sector_str:
        summary_lines.append(f"업종: {sector_str}" + (f"  |  테마: {themes_str}" if themes_str else ""))
    summary_lines.append(f"분석일: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    blocks.append(_callout("\n".join(summary_lines), "📋"))
    blocks.append(_divider())

    # ── 종합 의견 ─────────────────────────────────────────────────────────
    opinion  = signal.get("opinion", "N/A")
    score    = signal.get("score", 0)
    t_score  = signal.get("trend_score", 0)
    ti_score = signal.get("timing_score", 0)
    m_score  = signal.get("momentum_score", 0)
    reasons  = signal.get("reasons", [])

    blocks.append(_h2("📊 종합 의견"))
    blocks.append(_callout(
        f"{opinion}  {score:.0f}점\n"
        f"추세 {t_score:.0f}점 / 타이밍 {ti_score:.0f}점 / 모멘텀 {m_score:.0f}점",
        "📊"
    ))
    for r in reasons[:3]:
        add(_para(f"  ▶ {r}"))
    blocks.append(_divider())

    # ── 매매 타점 ─────────────────────────────────────────────────────────
    blocks.append(_h2("🎯 매매 타점"))
    if targets:
        immediate = targets.get("immediate", [])
        watching  = targets.get("watching",  [])
        if not immediate and not watching:
            for pt in targets.get("buy_points", []):
                (immediate if pt.get("tier") == "즉시매수" else watching).append(pt)

        if immediate:
            add(_para("▶ 즉시 매수 가능", bold=True))
            for pt in immediate[:3]:
                stars = "★" * max(1, min(3, pt.get("condition_count", 1)))
                add(_para(f"  {stars}  {pt.get('price', 0):,}원  |  {pt.get('support_sources', '')}"))
                conds = ", ".join(pt.get("conditions_met", []))
                if conds:
                    add(_para(f"      조건: {conds}"))

        if watching:
            add(_para("▶ 분할매수 목표가 (하락 대기)", bold=True))
            for pt in watching[:3]:
                add(_para(
                    f"  ─  {pt.get('price', 0):,}원  "
                    f"(현재가 -{pt.get('distance_pct', 0):.1f}% /  {pt.get('support_sources', '')})"
                ))

        if not immediate and not watching:
            add(_para("  현재 진입 타이밍 아님. 지지선 근접 시 재확인 권장."))

        # 즉시매도 신호
        imm_sigs = targets.get("immediate_signals", [])
        if imm_sigs:
            add(_para("▶ 즉시매도 검토 신호", bold=True))
            for sig in imm_sigs:
                add(_para(f"  ⚠  {sig}"))

        # 매도 타점
        sell_pts = targets.get("sell_points", [])
        if sell_pts:
            add(_para("▶ 매도 타점 (저항선 기반 익절 구간)", bold=True))
            for pt in sell_pts[:3]:
                stars = "★" * max(1, min(3, pt.get("condition_count", 0))) if pt.get("condition_count") else "─"
                add(_para(
                    f"  {stars}  {pt.get('price', 0):,}원  (+{pt.get('distance_pct', 0):.1f}%)  |  {pt.get('resistance_sources', '')}"
                ))
                conds = ", ".join(pt.get("conditions_met", []))
                if conds:
                    add(_para(f"      조건: {conds}"))

        # 손절 / 목표가
        sl = targets.get("stop_loss", {})
        tp = targets.get("target_price", {})
        sl_price = sl.get("stop_loss")    if isinstance(sl, dict) else sl
        t1       = tp.get("target_primary") if isinstance(tp, dict) else None
        t2_val   = (tp.get("target_resistance") or tp.get("target_pnf")) if isinstance(tp, dict) else None
        rr       = tp.get("risk_reward")  if isinstance(tp, dict) else None
        ret      = tp.get("potential_return") if isinstance(tp, dict) else None

        add(_para(
            f"손절선: {sl_price:,}원" if sl_price else "손절선: N/A"
        ))
        t1_str = f"1차 {t1:,}원" if t1 else "N/A"
        t2_str = f"  /  2차 {t2_val:,}원" if t2_val else ""
        rr_str = f"  (손익비 {rr:.1f}:1)" if rr else ""
        ret_str = f"  (예상수익 +{ret:.1f}%)" if ret else ""
        add(_para(f"목표가: {t1_str}{t2_str}{ret_str}{rr_str}"))

    blocks.append(_divider())

    # ── 현재가 / 재무 ─────────────────────────────────────────────────────
    blocks.append(_h2("💰 재무 지표"))

    def _fmt(val, suffix="", dec=1):
        return f"{val:,.{dec}f}{suffix}" if val is not None else "N/A"

    add(_para(
        f"PER {_fmt(fundamental.get('per'), '배', 2)}  |  "
        f"PBR {_fmt(fundamental.get('pbr'), '배', 2)}  |  "
        f"ROE {_fmt(fundamental.get('roe'), '%', 1)}  |  "
        f"EPS {_fmt(fundamental.get('eps'), '원', 0)}"
    ))
    add(_para(
        f"부채비율 {_fmt(fundamental.get('debt_ratio'), '%', 1)}  |  "
        f"유동비율 {_fmt(fundamental.get('current_ratio'), '%', 1)}"
    ))
    h52 = fundamental.get("week52_high")
    l52 = fundamental.get("week52_low")
    pos = fundamental.get("week52_position")
    if h52:
        add(_para(
            f"52주 고가 {h52:,}원 / 저가 {l52:,}원  "
            f"(현재 {pos:.1f}% 위치)" if pos else
            f"52주 고가 {h52:,}원 / 저가 {l52:,}원"
        ))

    rev = fundamental.get("revenue_recent", [])
    opi = fundamental.get("op_income_recent", [])
    if rev:
        add(_para("매출액(십억, 최근4Q): " + " → ".join(f"{int(v/100):,}" for v in rev[-4:])))
    if opi:
        add(_para("영업이익(십억, 최근4Q): " + " → ".join(f"{int(v/100):,}" for v in opi[-4:])))

    blocks.append(_divider())

    # ── 기술적 지표 ───────────────────────────────────────────────────────
    blocks.append(_h2("📈 기술적 지표"))
    prev_group = None
    for s in signal.get("signals", []):
        group = s.get("group", "")
        if group != prev_group:
            add(_para(f"── {GROUP_KO.get(group, group)} ──", bold=True))
            prev_group = group
        mark = MARK.get(s.get("score", 0), "━")
        add(_para(f"  {mark} {s.get('label', ''):<12}: {s.get('reason', '')}"))

    blocks.append(_divider())

    # ── 외국인·기관 ───────────────────────────────────────────────────────
    blocks.append(_h2("🌐 외국인·기관 (최근 20일)"))
    foreign = fundamental.get("foreign_net_buy")
    instit  = fundamental.get("institution_net_buy")
    add(_para(f"외국인: {foreign:+,}주" if foreign is not None else "외국인: N/A"))
    add(_para(f"기관:   {instit:+,}주"  if instit  is not None else "기관:   N/A"))

    return blocks


# ---------------------------------------------------------------------------
# 공개 함수
# ---------------------------------------------------------------------------

def upload_to_notion(
    ticker:      str,
    name:        str,
    signal:      dict,
    fundamental: dict,
    targets:     dict | None,
    chart_path:  str | None,
    market:      str = "KOSPI",
) -> str | None:
    """단일 종목 분석 결과를 Notion 상세분석 DB에 페이지로 업로드한다.

    DB 속성: 종목명(title) | 코드 | 날짜 | 종합의견 | 총점 |
             매수타점 | 손절선 | 목표가 | 시장
    페이지 본문: 핵심요약 → 매매타점 → 기술지표 → 재무 → 외국인·기관 → 차트

    Returns:
        생성된 Notion 페이지 URL. 실패 시 None.
    """
    token, _screener_db_id, analysis_db_id = _load_env()
    db_id = analysis_db_id

    if not token or token.startswith("secret_여기에"):
        print("  [Notion] .env에 NOTION_TOKEN이 설정되지 않았습니다.")
        return None
    if not db_id:
        print("  [Notion] .env에 NOTION_ANALYSIS_DATABASE_ID(또는 NOTION_DATABASE_ID)가 설정되지 않았습니다.")
        return None

    try:
        today = datetime.now().strftime("%Y-%m-%d")

        # ── DB 속성 자동 생성 ────────────────────────────────────────────────
        _nreq(token, "PATCH", f"databases/{db_id}", body={
            "properties": {
                "코드"    : {"rich_text": {}},
                "날짜"    : {"date": {}},
                "종합의견": {"select": {"options": [
                                {"name": "강력매수", "color": "red"},
                                {"name": "매수",     "color": "green"},
                                {"name": "중립",     "color": "yellow"},
                                {"name": "관망",     "color": "gray"},
                            ]}},
                "총점"    : {"number": {"format": "number"}},
                "매수타점": {"select": {"options": [
                                {"name": "즉시가능", "color": "red"},
                                {"name": "분할매수", "color": "blue"},
                                {"name": "없음",     "color": "gray"},
                            ]}},
                "손절선"  : {"number": {"format": "number"}},
                "목표가"  : {"number": {"format": "number"}},
                "시장"    : {"select": {"options": [
                                {"name": "KOSPI",  "color": "blue"},
                                {"name": "KOSDAQ", "color": "purple"},
                                {"name": "ALL",    "color": "default"},
                            ]}},
            }
        })

        # title 속성명 확인
        db_info    = _nreq(token, "GET", f"databases/{db_id}")
        props      = db_info.get("properties", {})
        title_prop = next(
            (k for k, v in props.items() if v.get("type") == "title"),
            "이름"
        )

        # ── signal / targets 에서 핵심 값 추출 ──────────────────────────────
        opinion = signal.get("opinion", "N/A")
        score   = int(signal.get("score", 0))

        sl      = targets.get("stop_loss", {})    if targets else {}
        tp      = targets.get("target_price", {}) if targets else {}
        sl_price = sl.get("stop_loss")             if isinstance(sl, dict) else None
        t1       = tp.get("target_primary")        if isinstance(tp, dict) else None

        immediate = targets.get("immediate", []) if targets else []
        watching  = targets.get("watching",  []) if targets else []
        if targets and not immediate and not watching:
            for pt in targets.get("buy_points", []):
                (immediate if pt.get("tier") == "즉시매수" else watching).append(pt)
        entry_label = "즉시가능" if immediate else ("분할매수" if watching else "없음")

        # ── DB 속성으로 페이지 생성 ──────────────────────────────────────────
        page = _nreq(token, "POST", "pages", body={
            "parent": {"database_id": db_id},
            "properties": {
                title_prop: {"title": [{"text": {"content": f"{name} ({ticker})"}}]},
                "코드"    : {"rich_text": [{"text": {"content": ticker}}]},
                "날짜"    : {"date": {"start": today}},
                "종합의견": {"select": {"name": opinion}} if opinion != "N/A" else {},
                "총점"    : {"number": score},
                "매수타점": {"select": {"name": entry_label}},
                "손절선"  : {"number": int(sl_price)} if sl_price else {},
                "목표가"  : {"number": int(t1)}        if t1       else {},
                "시장"    : {"select": {"name": market}},
            },
        })
        page_id  = page["id"]
        page_url = page.get("url", "")

        # ── 페이지 본문 블록 구성 ────────────────────────────────────────────
        blocks = _build_blocks(signal, fundamental, targets, market, ticker=ticker)

        chart_block = _upload_chart(token, chart_path)
        if chart_block:
            blocks.append(chart_block)

        # 100블록 단위로 분할 전송
        client = Client(auth=token)
        for i in range(0, len(blocks), 100):
            client.blocks.children.append(
                block_id=page_id, children=blocks[i:i + 100]
            )

        return page_url

    except Exception as e:
        print(f"  [Notion] 업로드 실패: {e}")
        return None


def upload_screener_to_notion(
    df,
    market:     str,
    elapsed:    float | None,
    name_map:   dict[str, str],
    market_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """스크리닝 결과를 Notion 스크리닝 DB에 종목별 행(row)으로 업로드한다.

    DB 속성: 종목명(title) | 코드 | 날짜 | 총점 | 통과 | 진입타이밍 | 시장
    - 시장: 종목별 실제 소속 시장(KOSPI/KOSDAQ). market_map 미제공 시 scan 범위로 fallback.
    - 날짜는 실행 당일 자동 기입
    - DB 뷰에서 각 컬럼 클릭으로 오름/내림차순 정렬 가능

    Args:
        df:         run_screener() 반환 DataFrame
        market:     조회 시장 문자열 — market_map 미제공 시 fallback (예: "ALL", "KOSPI")
        elapsed:    스크리닝 소요 시간(초). None 이면 생략.
        name_map:   {ticker: 종목명} 매핑 dict
        market_map: {ticker: "KOSPI"/"KOSDAQ"} 종목별 소속 시장 매핑 dict

    Returns:
        {ticker: page_id} 매핑. 실패 시 빈 dict.
    """
    token, screener_db_id, _analysis_db_id = _load_env()

    if not token or token.startswith("secret_여기에"):
        print("  [Notion] .env에 NOTION_TOKEN이 설정되지 않았습니다.")
        return {}
    if not screener_db_id:
        print("  [Notion] .env에 NOTION_SCREENER_DATABASE_ID(또는 NOTION_DATABASE_ID)가 설정되지 않았습니다.")
        return {}

    try:
        today = datetime.now().strftime("%Y-%m-%d")

        # ── 업종/테마 캐시 사전 빌드 ────────────────────────────────────────
        from data.sector_fetcher import build_sector_cache, build_theme_cache, get_sector, get_themes_str
        build_sector_cache(verbose=True)
        build_theme_cache(verbose=True)

        # ── DB 속성 자동 생성 (없는 속성만 추가, API 2022-06-28) ────────────
        _nreq(token, "PATCH", f"databases/{screener_db_id}", body={
            "properties": {
                "코드"      : {"rich_text": {}},
                "날짜"      : {"date": {}},
                "총점"      : {"number": {"format": "number"}},
                "통과"      : {"select": {"options": [
                                  {"name": "전통과", "color": "green"},
                                  {"name": "부분",   "color": "yellow"},
                              ]}},
                "진입타이밍": {"select": {"options": [
                                  {"name": "즉시가능", "color": "red"},
                                  {"name": "대기중",   "color": "default"},
                              ]}},
                "시장"      : {"select": {"options": [
                                  {"name": "KOSPI",  "color": "blue"},
                                  {"name": "KOSDAQ", "color": "purple"},
                              ]}},
                "업종"      : {"select": {}},
                "테마"      : {"rich_text": {}},
            }
        })

        # title 속성명 확인
        db_info    = _nreq(token, "GET", f"databases/{screener_db_id}")
        props      = db_info.get("properties", {})
        title_prop = next(
            (k for k, v in props.items() if v.get("type") == "title"),
            "이름"
        )
        db_url = db_info.get("url", "")

        # ── 전통과 → 앞, 부분통과 → 뒤 순서로 정렬 ────────────────────────
        all_pass_mask = df["stage2"] & df["stage3"] & df["stage4"]
        df_ordered = pd.concat([
            df[all_pass_mask].sort_values("total_score", ascending=False),
            df[~all_pass_mask].sort_values("total_score", ascending=False),
        ], ignore_index=True)

        total    = len(df_ordered)
        page_map: dict[str, str] = {}   # ticker → page_id

        # ── 종목별 DB 행 생성 ────────────────────────────────────────────────
        for no, (_, row) in enumerate(df_ordered.iterrows(), 1):
            ticker       = row["ticker"]
            name         = name_map.get(ticker, ticker)
            all_pass     = bool(row.get("stage2") and row.get("stage3") and row.get("stage4"))
            timing       = bool(row.get("entry_near_support"))
            stock_market = (market_map or {}).get(ticker, market)
            sector       = get_sector(ticker)
            themes_str   = get_themes_str(ticker, max_themes=5)

            props: dict = {
                title_prop  : {"title": [{"text": {"content": f"{name} ({ticker})"}}]},
                "코드"      : {"rich_text": [{"text": {"content": ticker}}]},
                "날짜"      : {"date": {"start": today}},
                "총점"      : {"number": int(row["total_score"])},
                "통과"      : {"select": {"name": "전통과" if all_pass else "부분"}},
                "진입타이밍": {"select": {"name": "즉시가능" if timing else "대기중"}},
            }
            if stock_market in ("KOSPI", "KOSDAQ"):
                props["시장"] = {"select": {"name": stock_market}}
            if sector:
                props["업종"] = {"select": {"name": sector.replace(",", "·")}}
            if themes_str:
                props["테마"] = {"rich_text": [{"text": {"content": themes_str}}]}

            created = _nreq(token, "POST", "pages", body={
                "parent": {"database_id": screener_db_id},
                "properties": props,
            })
            page_map[ticker] = created["id"]
            print(f"\r  [Notion] 업로드 중... {no}/{total}", end="", flush=True)

        print(f"\r  [Notion] {total}개 종목 업로드 완료        ")
        return page_map

    except Exception as e:
        print(f"\n  [Notion] 스크리닝 업로드 실패: {e}")
        return {}


def append_analysis_to_page(
    page_id:     str,
    signal:      dict,
    fundamental: dict,
    targets:     dict | None,
    chart_path:  str | None,
    market:      str = "KOSPI",
    ticker:      str = "",
) -> None:
    """기존 Notion 페이지(스크리닝 행)에 상세 분석 블록을 추가한다.

    분석 DB에 별도 페이지를 만들지 않고, 스크리닝 행 페이지 내부에
    분석 내용(요약 callout → 매매타점 → 재무 → 기술지표 → 차트)을 직접 기입한다.
    """
    token, _, _ = _load_env()
    if not token or token.startswith("secret_여기에"):
        print("  [Notion] .env에 NOTION_TOKEN이 설정되지 않았습니다.")
        return

    try:
        client = Client(auth=token)

        # ── 구분 헤더 ────────────────────────────────────────────────────────
        now_str = datetime.now().strftime("%H:%M")
        client.blocks.children.append(
            block_id=page_id,
            children=[
                {"type": "divider", "divider": {}},
                {
                    "type": "heading_2",
                    "heading_2": {
                        "rich_text": [{"type": "text",
                                       "text": {"content": f"📊 상세 분석  {now_str}"}}]
                    },
                },
            ],
        )

        # ── 분석 블록 구성 및 전송 ────────────────────────────────────────────
        blocks = _build_blocks(signal, fundamental, targets, market, ticker=ticker)

        chart_block = _upload_chart(token, chart_path)
        if chart_block:
            blocks.append(chart_block)

        for i in range(0, len(blocks), 100):
            client.blocks.children.append(
                block_id=page_id, children=blocks[i:i + 100]
            )

        # ── 종목명 앞에 📌 추가 ───────────────────────────────────────────────
        page_info  = _nreq(token, "GET", f"pages/{page_id}")
        page_props = page_info.get("properties", {})
        title_prop = next(
            (k for k, v in page_props.items() if v.get("type") == "title"),
            None,
        )
        if title_prop:
            cur_title = "".join(
                t.get("plain_text", "")
                for t in page_props[title_prop].get("title", [])
            )
            if not cur_title.startswith("📌"):
                _nreq(token, "PATCH", f"pages/{page_id}", body={
                    "properties": {
                        title_prop: {"title": [{"text": {"content": f"📌 {cur_title}"}}]}
                    }
                })

    except Exception as e:
        print(f"  [Notion] 분석 블록 추가 실패: {e}")
