"""backtest/validator.py

스크리닝 예측 검증 모듈.
  1. Notion 스크리닝 DB에서 N일 전 기록을 읽는다 (읽기 전용, 수정 없음)
     → 없으면 data/screening_log.csv 로 fallback
  2. pykrx 로 스크리닝일 기준가 · 검증일 현재가를 조회한다
  3. 수익률을 계산하고 성공/실패 판정한다
  4. Notion 백테스트 DB에 새 행으로 저장한다 (기존 DB 건드리지 않음)
  5. backtest/results/ 에 CSV로도 저장한다

사용법:
    python backtest/validator.py --days 5
    python backtest/validator.py --days 5 --threshold 3.0
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from pykrx import stock


# ---------------------------------------------------------------------------
# 환경 변수 로드
# ---------------------------------------------------------------------------

def _load_env() -> tuple[str, str, str]:
    """NOTION_TOKEN, SCREENER_DB_ID, BACKTEST_DB_ID 반환."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    token          = os.getenv("NOTION_TOKEN", "")
    screener_db_id = os.getenv("NOTION_SCREENER_DATABASE_ID", "")
    backtest_db_id = os.getenv("NOTION_BACKTEST_DATABASE_ID", "")
    return token, screener_db_id, backtest_db_id


# ---------------------------------------------------------------------------
# Notion REST API 헬퍼
# ---------------------------------------------------------------------------

_NOTION_API = "https://api.notion.com/v1"
_NOTION_VER = "2022-06-28"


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


# ---------------------------------------------------------------------------
# 날짜 유틸
# ---------------------------------------------------------------------------

def _nearest_trading_date(dt: datetime) -> str:
    """주말이면 직전 금요일로 되돌린 뒤 YYYY-MM-DD 반환."""
    while dt.weekday() >= 5:
        dt -= timedelta(days=1)
    return dt.strftime("%Y-%m-%d")


def _target_screening_date(n_days: int) -> str:
    """오늘로부터 n_days 전의 가장 가까운 거래일(YYYY-MM-DD) 반환."""
    return _nearest_trading_date(datetime.today() - timedelta(days=n_days))


def _today_trading_date() -> str:
    return _nearest_trading_date(datetime.today())


# ---------------------------------------------------------------------------
# Notion 스크리닝 DB 읽기 (읽기 전용 — 절대 수정하지 않음)
# ---------------------------------------------------------------------------

def _fetch_screener_records_from_notion(
    token: str,
    db_id: str,
    date_str: str,
) -> list[dict]:
    """스크리닝 DB에서 특정 날짜 기록을 읽어 반환한다.

    Args:
        date_str: "YYYY-MM-DD" 형식
    Returns:
        [{"ticker", "name", "total_score", "timing", "pass_stage", "sector"}, ...]
    """
    try:
        resp = requests.post(
            f"{_NOTION_API}/databases/{db_id}/query",
            headers={
                "Authorization": f"Bearer {token}",
                "Notion-Version": _NOTION_VER,
                "Content-Type": "application/json",
            },
            json={"filter": {"property": "날짜", "date": {"equals": date_str}}},
            timeout=30,
        )
        resp.raise_for_status()
        pages = resp.json().get("results", [])
    except Exception as e:
        print(f"  [Notion] 스크리닝 DB 조회 실패: {e}")
        return []

    records = []
    for page in pages:
        props = page.get("properties", {})

        def _text(key: str) -> str:
            items = props.get(key, {}).get("rich_text", [])
            return items[0]["plain_text"] if items else ""

        def _num(key: str):
            return props.get(key, {}).get("number")

        def _select(key: str) -> str:
            sel = props.get(key, {}).get("select")
            return sel["name"] if sel else ""

        # title 속성명 동적 탐색
        title_val = ""
        for v in props.values():
            if v.get("type") == "title":
                items = v.get("title", [])
                title_val = items[0]["plain_text"] if items else ""
                break

        ticker = _text("코드")
        if not ticker:
            continue

        records.append({
            "ticker"     : ticker,
            "name"       : title_val,
            "total_score": _num("총점"),
            "timing"     : _select("진입타이밍"),
            "pass_stage" : _select("통과"),
            "sector"     : _select("업종"),
        })

    return records


# 개별 조건 플래그 컬럼 목록 (screening_log.csv → backtest CSV로 전달)
CONDITION_COLS = [
    "ma_aligned", "ichimoku_ok", "adx_ok", "grid_ok",          # 추세
    "rsi_ok", "macd_ok", "stoch_ok", "bb_ok", "cci_ok", "co_ok",  # 타이밍
    "surge_ok", "psych_ok", "disparity_ok", "tlb_ok", "pnf_ok", "rc_ok",  # 모멘텀
    "entry_near_support",                                        # 진입타이밍
    "s2_score", "s3_score", "s4_score",                          # 단계별 점수
]


def _fetch_screener_records_from_csv(date_str: str) -> list[dict]:
    """data/screening_log.csv 에서 특정 날짜 기록을 읽어 반환한다.

    조건 플래그 컬럼(CONDITION_COLS)이 있으면 함께 읽어 반환한다.
    """
    log_path = Path("data/screening_log.csv")
    if not log_path.exists():
        return []

    try:
        df = pd.read_csv(log_path, dtype={"ticker": str})
        day_df = df[df["screening_date"] == date_str]
        if day_df.empty:
            return []

        records = []
        for _, row in day_df.iterrows():
            all_pass = bool(row.get("stage2")) and bool(row.get("stage3")) and bool(row.get("stage4"))

            rec = {
                "ticker"     : str(row["ticker"]),
                "name"       : str(row.get("name", row["ticker"])),
                "total_score": int(row["total_score"]) if pd.notna(row.get("total_score")) else None,
                "timing"     : "즉시가능" if row.get("entry_near_support") else "대기중",
                "pass_stage" : "전통과" if all_pass else "부분",
                "sector"     : "",
            }

            # 조건 플래그 컬럼이 있으면 추가
            for col in CONDITION_COLS:
                if col in row.index and pd.notna(row[col]):
                    val = row[col]
                    # bool 컬럼은 True/False, 점수 컬럼은 int
                    rec[col] = int(val) if col.endswith("_score") else bool(val)
                else:
                    rec[col] = None

            records.append(rec)
        return records
    except Exception as e:
        print(f"  [CSV] 스크리닝 로그 읽기 실패: {e}")
        return []


# ---------------------------------------------------------------------------
# 주가 조회 (pykrx)
# ---------------------------------------------------------------------------

def _get_close_on_date(ticker: str, date_str: str) -> float | None:
    """특정 날짜의 종가를 반환한다. 해당일 데이터 없으면 None."""
    try:
        date_fmt = date_str.replace("-", "")
        df = stock.get_market_ohlcv(date_fmt, date_fmt, ticker)
        if df is None or df.empty:
            return None
        price = float(df["종가"].iloc[-1])
        return price if price > 0 else None
    except Exception:
        return None


def _get_close_nearest(ticker: str, date_str: str, lookback: int = 7) -> tuple[float | None, str | None]:
    """date_str 당일 또는 이전 lookback일 내 가장 가까운 거래일의 종가를 반환한다.

    Returns:
        (종가, 실제거래일 "YYYY-MM-DD") — 없으면 (None, None)
    """
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    for i in range(lookback):
        candidate = (dt - timedelta(days=i)).strftime("%Y-%m-%d")
        price = _get_close_on_date(ticker, candidate)
        if price:
            return price, candidate
    return None, None


# ---------------------------------------------------------------------------
# Notion 백테스트 DB 속성 초기화
# ---------------------------------------------------------------------------

def _ensure_backtest_db(token: str, db_id: str) -> str:
    """백테스트 DB에 필요한 컬럼을 생성(없으면)하고 title 속성명을 반환한다."""
    _nreq(token, "PATCH", f"databases/{db_id}", body={
        "properties": {
            "코드"      : {"rich_text": {}},
            "스크리닝일": {"date": {}},
            "검증일"    : {"date": {}},
            "기준가"    : {"number": {"format": "number"}},
            "N일후종가" : {"number": {"format": "number"}},
            "수익률_pct": {"number": {"format": "number"}},
            "결과"      : {"select": {"options": [
                              {"name": "✅ 성공",      "color": "green"},
                              {"name": "❌ 실패",      "color": "red"},
                              {"name": "⏳ 데이터없음", "color": "gray"},
                          ]}},
            "총점"      : {"number": {"format": "number"}},
            "진입타이밍": {"select": {"options": [
                              {"name": "즉시가능", "color": "red"},
                              {"name": "대기중",   "color": "default"},
                          ]}},
            "통과여부"  : {"select": {"options": [
                              {"name": "전통과", "color": "green"},
                              {"name": "부분",   "color": "yellow"},
                          ]}},
            "업종"      : {"select": {}},
            "검증기간"  : {"number": {"format": "number"}},
        }
    })

    db_info    = _nreq(token, "GET", f"databases/{db_id}")
    props      = db_info.get("properties", {})
    title_prop = next((k for k, v in props.items() if v.get("type") == "title"), "이름")
    return title_prop


# ---------------------------------------------------------------------------
# Notion 백테스트 DB 업로드
# ---------------------------------------------------------------------------

def _upload_to_backtest_db(
    token: str,
    db_id: str,
    title_prop: str,
    row: dict,
) -> None:
    """백테스트 결과 1건을 Notion 백테스트 DB에 새 행으로 업로드한다."""
    props: dict = {
        title_prop   : {"title": [{"text": {"content": row["name"]}}]},
        "코드"       : {"rich_text": [{"text": {"content": row["ticker"]}}]},
        "스크리닝일" : {"date": {"start": row["screening_date"]}},
        "검증일"     : {"date": {"start": row["verify_date"]}},
        "결과"       : {"select": {"name": row["result"]}},
        "검증기간"   : {"number": row["n_days"]},
    }
    if row["base_price"] is not None:
        props["기준가"] = {"number": int(row["base_price"])}
    if row["current_price"] is not None:
        props["N일후종가"] = {"number": int(row["current_price"])}
    if row["return_pct"] is not None:
        props["수익률_pct"] = {"number": round(row["return_pct"], 2)}
    if row["total_score"] is not None:
        props["총점"] = {"number": int(row["total_score"])}
    if row["timing"]:
        props["진입타이밍"] = {"select": {"name": row["timing"]}}
    if row["pass_stage"]:
        props["통과여부"] = {"select": {"name": row["pass_stage"]}}
    if row["sector"]:
        props["업종"] = {"select": {"name": row["sector"]}}

    _nreq(token, "POST", "pages", body={
        "parent": {"database_id": db_id},
        "properties": props,
    })


# ---------------------------------------------------------------------------
# 결과 CSV 저장
# ---------------------------------------------------------------------------

def _save_csv(rows: list[dict], screening_date: str) -> str:
    """backtest/results/ 에 CSV로 저장하고 파일 경로를 반환한다."""
    out_dir = Path("backtest/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    filename = f"backtest_{screening_date.replace('-', '')}_{datetime.now().strftime('%H%M')}.csv"
    filepath = out_dir / filename

    df = pd.DataFrame(rows)
    df.to_csv(filepath, index=False, encoding="utf-8-sig")
    return str(filepath)


# ---------------------------------------------------------------------------
# 메인 실행
# ---------------------------------------------------------------------------

def run(n_days: int, threshold: float, screening_date: str | None = None) -> None:
    token, screener_db_id, backtest_db_id = _load_env()

    # ── 환경 변수 확인 ─────────────────────────────────────────────────────
    if not token or token.startswith("secret_여기에"):
        print("오류: .env 에 NOTION_TOKEN 이 설정되지 않았습니다.")
        sys.exit(1)
    if not backtest_db_id:
        print("오류: .env 에 NOTION_BACKTEST_DATABASE_ID 가 설정되지 않았습니다.")
        sys.exit(1)

    # --date 지정 시 해당 날짜 사용, 없으면 오늘 - n_days 계산
    if screening_date:
        try:
            dt = datetime.strptime(screening_date, "%Y-%m-%d")
            screening_date = _nearest_trading_date(dt)
        except ValueError:
            print(f"오류: 날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식으로 입력해주세요. (입력값: {screening_date})")
            sys.exit(1)
    else:
        screening_date = _target_screening_date(n_days)

    verify_date = _today_trading_date()

    # 경과 일수 표시용 계산
    try:
        elapsed_days = (
            datetime.strptime(verify_date, "%Y-%m-%d")
            - datetime.strptime(screening_date, "%Y-%m-%d")
        ).days
    except Exception:
        elapsed_days = n_days

    print(f"\n백테스트 검증 시작")
    print(f"  스크리닝일: {screening_date}  →  검증일: {verify_date}  ({elapsed_days}일 경과)")
    print(f"  성공 기준:  수익률 >= +{threshold}%")
    print("─" * 50)

    # ── 스크리닝 기록 읽기 ─────────────────────────────────────────────────
    records: list[dict] = []

    if screener_db_id:
        print(f"[1/4] Notion 스크리닝 DB 조회 중... ({screening_date})")
        records = _fetch_screener_records_from_notion(token, screener_db_id, screening_date)
        if records:
            print(f"  → {len(records)}개 종목 발견 (Notion)")

    if not records:
        print(f"[1/4] Notion 기록 없음 → data/screening_log.csv 로 fallback")
        records = _fetch_screener_records_from_csv(screening_date)
        if records:
            print(f"  → {len(records)}개 종목 발견 (CSV)")

    if not records:
        print(f"\n[종료] {screening_date} 날짜의 스크리닝 기록이 없습니다.")
        print("  스크리닝을 먼저 실행하거나 --days 값을 조정해주세요.")
        sys.exit(0)

    # ── 주가 조회 및 수익률 계산 ────────────────────────────────────────────
    print(f"[2/4] 주가 조회 중... ({len(records)}개 종목)")
    result_rows: list[dict] = []
    success = fail = no_data = 0

    for i, rec in enumerate(records, 1):
        ticker = rec["ticker"]
        print(f"\r  [{i:>3}/{len(records)}] {ticker}  ", end="", flush=True)

        base_price, actual_base_date = _get_close_nearest(ticker, screening_date)
        curr_price, actual_curr_date = _get_close_nearest(ticker, verify_date)

        if base_price and curr_price:
            return_pct = (curr_price - base_price) / base_price * 100
            result     = "✅ 성공" if return_pct >= threshold else "❌ 실패"
            if return_pct >= threshold:
                success += 1
            else:
                fail += 1
        else:
            return_pct = None
            result     = "⏳ 데이터없음"
            no_data   += 1

        row = {
            "ticker"          : ticker,
            "name"            : rec["name"],
            "screening_date"  : screening_date,
            "actual_base_date": actual_base_date,
            "verify_date"     : verify_date,
            "n_days"          : n_days,
            "base_price"      : base_price,
            "current_price"   : curr_price,
            "return_pct"      : return_pct,
            "result"          : result,
            "total_score"     : rec["total_score"],
            "timing"          : rec["timing"],
            "pass_stage"      : rec["pass_stage"],
            "sector"          : rec["sector"],
            "threshold"       : threshold,
        }
        # 조건 플래그 추가 (있는 경우)
        for col in CONDITION_COLS:
            row[col] = rec.get(col)
        result_rows.append(row)

    print()  # 줄바꿈

    # ── 요약 출력 ──────────────────────────────────────────────────────────
    total_valid = success + fail
    acc = success / total_valid * 100 if total_valid else 0
    avg_ret = sum(
        r["return_pct"] for r in result_rows if r["return_pct"] is not None
    ) / total_valid if total_valid else 0

    print(f"\n[3/4] 검증 결과 요약")
    print(f"  전체: {len(result_rows)}개  |  성공: {success}개  |  실패: {fail}개  |  데이터없음: {no_data}개")
    print(f"  적중률: {acc:.1f}%  |  평균 수익률: {avg_ret:+.2f}%")

    # 진입타이밍 즉시가능 종목 별도 집계
    timing_rows = [r for r in result_rows if r["timing"] == "즉시가능" and r["return_pct"] is not None]
    if timing_rows:
        t_success = sum(1 for r in timing_rows if r["result"] == "✅ 성공")
        t_acc     = t_success / len(timing_rows) * 100
        t_avg     = sum(r["return_pct"] for r in timing_rows) / len(timing_rows)
        print(f"  진입타이밍(즉시가능): {len(timing_rows)}개  적중률 {t_acc:.1f}%  평균 {t_avg:+.2f}%")

    # ── CSV 저장 ───────────────────────────────────────────────────────────
    csv_path = _save_csv(result_rows, screening_date)
    print(f"\n  CSV 저장 완료: {csv_path}")

    # ── Notion 백테스트 DB 업로드 ──────────────────────────────────────────
    print(f"\n[4/4] Notion 백테스트 DB 업로드 중...")
    try:
        title_prop = _ensure_backtest_db(token, backtest_db_id)
        for i, row in enumerate(result_rows, 1):
            print(f"\r  [{i:>3}/{len(result_rows)}] {row['ticker']}  ", end="", flush=True)
            _upload_to_backtest_db(token, backtest_db_id, title_prop, row)
        print(f"\r  {len(result_rows)}개 업로드 완료                      ")
    except Exception as e:
        print(f"\n  [Notion] 업로드 실패: {e}")
        print("  CSV 파일은 정상 저장되었습니다.")

    print("\n백테스트 검증 완료")


# ---------------------------------------------------------------------------
# CLI 진입점
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="스크리닝 예측 결과 검증기",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python backtest/validator.py --date 2026-04-23
  python backtest/validator.py --date 2026-04-23 --threshold 3.0
  python backtest/validator.py --days 5
  python backtest/validator.py --days 5 --threshold 3.0
        """,
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="검증할 스크리닝 날짜 (YYYY-MM-DD 형식). 지정 시 --days 무시.",
    )
    parser.add_argument(
        "--days", "-d",
        type=int,
        default=5,
        help="--date 미지정 시 사용. 오늘로부터 N일 전 스크리닝 기록을 검증 (기본값: 5)",
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=3.0,
        help="성공 판정 수익률 임계값 %% (기본값: 3.0)",
    )
    args = parser.parse_args()
    run(n_days=args.days, threshold=args.threshold, screening_date=args.date)


if __name__ == "__main__":
    main()
