"""backtest/notion_criteria_uploader.py

백테스트 기반 매매기준 변경 내역을 Notion 페이지 상단에 텍스트로 추가한다.

환경변수:
  NOTION_TOKEN
  NOTION_CRITERIA_PAGE_ID   — 기준 변경 이력을 기록할 Notion 페이지 ID
"""
from __future__ import annotations

import os
from datetime import datetime

import requests


_NOTION_API = "https://api.notion.com/v1"
_NOTION_VER = "2022-06-28"

_TYPE_LABEL = {
    "threshold": "임계값",
    "weight":    "가중치",
}
_TRADE_LABEL = {
    "swing":    "스윙",
    "intraday": "단타",
}


def _load_env() -> tuple[str, str]:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    token   = os.getenv("NOTION_TOKEN", "")
    page_id = os.getenv("NOTION_CRITERIA_PAGE_ID", "")
    return token, page_id


def _nreq(token: str, method: str, path: str, body: dict | None = None) -> dict:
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


def upload_criteria_changes(
    change_log: list[dict],
    trade_type: str = "swing",
) -> None:
    """변경된 기준을 Notion 페이지 상단에 텍스트 블록으로 추가한다."""
    token, page_id = _load_env()

    if not token:
        print("  [Notion 기준이력] NOTION_TOKEN 미설정 — 스킵")
        return
    if not page_id:
        print("  [Notion 기준이력] NOTION_CRITERIA_PAGE_ID 미설정 — 스킵")
        return
    if not change_log:
        print("  [Notion 기준이력] 변경 항목 없음 — 스킵")
        return

    now      = datetime.now().strftime("%Y-%m-%d %H:%M")
    type_kr  = _TRADE_LABEL.get(trade_type, trade_type)
    lines    = [f"[{now}] {type_kr} 매매기준 변경 ({len(change_log)}건)"]

    for entry in change_log:
        field    = entry.get("field", "")
        chg_type = _TYPE_LABEL.get(entry.get("type", ""), entry.get("type", ""))
        from_val = entry.get("from", "")
        to_val   = entry.get("to", "")
        samples  = entry.get("samples", 0)
        lines.append(f"  • {field} {chg_type}: {from_val} → {to_val}  (샘플 {samples}건)")

    text = "\n".join(lines)

    # 페이지 상단에 callout 블록으로 추가
    block = {
        "type": "callout",
        "callout": {
            "icon":       {"type": "emoji", "emoji": "📊"},
            "rich_text":  [{"type": "text", "text": {"content": text}}],
            "color":      "blue_background",
        },
    }

    try:
        _nreq(token, "PATCH", f"blocks/{page_id}/children", {"children": [block]})
        print(f"  [Notion 기준이력] {page_id} 페이지에 {len(change_log)}건 기록 완료")
    except Exception as e:
        print(f"  [Notion 기준이력] 업로드 실패: {e}")
