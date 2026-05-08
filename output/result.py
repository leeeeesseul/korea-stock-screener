# 결과 출력 모듈
# 스크리닝 결과를 콘솔 출력, CSV 저장 등 원하는 형태로 가공하여 내보낸다.

import os
import time
from datetime import datetime
from pathlib import Path

import FinanceDataReader as fdr
import pandas as pd


# ---------------------------------------------------------------------------
# 내부 유틸
# ---------------------------------------------------------------------------

_ticker_name_cache:   dict[str, str] = {}
_ticker_market_cache: dict[str, str] = {}


def _build_name_map() -> dict[str, str]:
    """KOSPI·KOSDAQ 전 종목의 코드→종목명 매핑을 반환한다 (1회 캐싱).

    1차: FinanceDataReader StockListing
    2차: pykrx get_market_ticker_list + get_market_ticker_name (fallback)
    """
    global _ticker_name_cache
    if _ticker_name_cache:
        return _ticker_name_cache

    # 1차: fdr
    try:
        kospi  = fdr.StockListing("KOSPI")[["Code", "Name"]]
        kosdaq = fdr.StockListing("KOSDAQ")[["Code", "Name"]]
        combined = pd.concat([kospi, kosdaq], ignore_index=True)
        _ticker_name_cache = dict(zip(combined["Code"], combined["Name"]))
    except Exception:
        _ticker_name_cache = {}

    # 2차: pykrx fallback (fdr 실패 또는 결과 없을 때)
    if not _ticker_name_cache:
        try:
            from pykrx import stock as _stock
            from datetime import date, timedelta
            ref = date.today()
            while ref.weekday() >= 5:
                ref -= timedelta(days=1)
            ref_str = ref.strftime("%Y%m%d")
            for mkt in ("KOSPI", "KOSDAQ"):
                for ticker in _stock.get_market_ticker_list(ref_str, market=mkt):
                    try:
                        name = _stock.get_market_ticker_name(ticker)
                        if name:
                            _ticker_name_cache[ticker] = name
                    except Exception:
                        pass
        except Exception:
            pass

    return _ticker_name_cache


def _build_market_map() -> dict[str, str]:
    """KOSPI·KOSDAQ 전 종목의 코드→소속시장 매핑을 반환한다 (1회 캐싱)."""
    global _ticker_market_cache
    if _ticker_market_cache:
        return _ticker_market_cache
    try:
        kospi  = fdr.StockListing("KOSPI")[["Code"]]
        kosdaq = fdr.StockListing("KOSDAQ")[["Code"]]
        _ticker_market_cache = {code: "KOSPI"  for code in kospi["Code"]}
        _ticker_market_cache.update({code: "KOSDAQ" for code in kosdaq["Code"]})
    except Exception:
        _ticker_market_cache = {}
    return _ticker_market_cache


def _stage_badge(passed: bool) -> str:
    """통과 여부를 간단한 기호로 반환한다."""
    return "✓" if passed else "✗"


def _format_cap(cap) -> str:
    """시가총액을 억 단위로 포맷한다."""
    if cap is None or cap == 0:
        return "-"
    return f"{int(cap) // 100_000_000:,}억"


def _format_volume(vol) -> str:
    """거래량을 만 단위로 포맷한다."""
    if vol is None:
        return "-"
    return f"{int(vol) // 10_000:,}만"


# ---------------------------------------------------------------------------
# ML 피처 로깅
# ---------------------------------------------------------------------------

def _calc_streak(
    new_tickers: list[str],
    existing: pd.DataFrame,
    today: str,
) -> dict[str, tuple[int, str]]:
    """오늘 종목별 연속 등장 일수와 최초 등장일을 계산한다.

    Args:
        new_tickers: 오늘 스크리닝된 종목 코드 목록
        existing:    기존 screening_log DataFrame (오늘 이전 데이터)
        today:       오늘 날짜 "YYYY-MM-DD"

    Returns:
        {ticker: (consecutive_days, first_seen_date)}
        - consecutive_days: 오늘 포함 연속 등장 횟수 (처음이면 1)
        - first_seen_date:  현재 연속 스트릭의 최초 등장일
    """
    today_dt = datetime.strptime(today, "%Y-%m-%d")
    result: dict[str, tuple[int, str]] = {}

    # 오늘 이전 데이터만 참조
    prev = existing[existing["screening_date"] < today] if not existing.empty else pd.DataFrame()

    for ticker in new_tickers:
        if prev.empty or "screening_date" not in prev.columns:
            result[ticker] = (1, today)
            continue

        history = prev[prev["ticker"] == ticker]
        if history.empty:
            result[ticker] = (1, today)
            continue

        history = history.sort_values("screening_date", ascending=False)
        last    = history.iloc[0]
        last_dt = datetime.strptime(last["screening_date"], "%Y-%m-%d")
        gap     = (today_dt - last_dt).days

        # 연속 판정: 스크리닝은 매 거래일 실행 기준
        # 달력 기준 14일 이내면 연속으로 간주 (주말 + 공휴일 최대 연휴 감안)
        if gap <= 14:
            prev_consec = int(last["consecutive_days"]) if pd.notna(last.get("consecutive_days")) else 1
            prev_first  = str(last["first_seen_date"])  if pd.notna(last.get("first_seen_date"))  else last["screening_date"]
            result[ticker] = (prev_consec + 1, prev_first)
        else:
            result[ticker] = (1, today)

    return result


def _save_screening_log(df: pd.DataFrame) -> dict[str, int]:
    """스크리닝 결과를 날짜별로 누적 저장하고 연속 등장 횟수를 반환한다.

    저장 위치: data/screening_log.csv
    - 기존 파일이 있으면 append, 없으면 신규 생성
    - 같은 날짜+종목 조합은 최신 데이터로 덮어쓰기
    - consecutive_days: 오늘 포함 연속 스크리닝 등장 일수
    - first_seen_date:  현재 스트릭의 최초 등장일

    Returns:
        {ticker: consecutive_days}  — 화면 표시에 활용
    """
    log_path = Path("data/screening_log.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    today  = datetime.now().strftime("%Y-%m-%d")
    new_df = df.copy()
    new_df.insert(0, "screening_date", today)

    if log_path.exists():
        existing = pd.read_csv(log_path, dtype={"ticker": str})
    else:
        existing = pd.DataFrame()

    # ── 연속 등장 일수 계산 ─────────────────────────────────────────────────
    streak_map = _calc_streak(new_df["ticker"].tolist(), existing, today)
    new_df["consecutive_days"] = new_df["ticker"].map(lambda t: streak_map[t][0])
    new_df["first_seen_date"]  = new_df["ticker"].map(lambda t: streak_map[t][1])

    # ── 오늘 데이터 덮어쓰기 후 저장 ─────────────────────────────────────────
    if not existing.empty:
        mask     = ~((existing["screening_date"] == today) & (existing["ticker"].isin(new_df["ticker"])))
        combined = pd.concat([existing[mask], new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(log_path, index=False, encoding="utf-8-sig")

    repeated = sum(1 for v in streak_map.values() if v[0] > 1)
    print(
        f"[스크리닝 로그] {len(new_df)}개 저장 완료: {log_path}  "
        f"(누적 {len(combined)}행 | 재등장 {repeated}개)"
    )

    return {t: v[0] for t, v in streak_map.items()}


# ---------------------------------------------------------------------------
# 1·2. 콘솔 출력 + CSV 저장
# ---------------------------------------------------------------------------

def save_results(
    df:            pd.DataFrame,
    output_dir:    str  = "output/results",
    upload_notion: bool = True,
    market:        str  = "ALL",
    elapsed:       float | None = None,
) -> tuple[dict[str, str], dict[str, int]]:
    """스크리닝 결과를 콘솔에 출력하고 CSV로 저장한다.

    Args:
        df:            run_screener()가 반환한 DataFrame
        output_dir:    CSV 저장 폴더 경로 (기본값: output/results)
        upload_notion: True이면 Notion 스크리닝 DB에 자동 업로드 (기본값: True)
        market:        조회 시장 문자열 — Notion 업로드 요약에 표시 (기본값: "ALL")
        elapsed:       스크리닝 소요 시간(초) — Notion 업로드 요약에 표시

    Returns:
        (notion_page_map, streak_map)
        - notion_page_map: {ticker: page_id}. Notion 미사용 시 빈 dict.
        - streak_map:      {ticker: consecutive_days}. 연속 등장 일수.
    """
    if df is None or df.empty:
        print("스크리닝 결과가 없습니다.")
        return {}, {}

    name_map = _build_name_map()

    # ── 콘솔 출력 ──────────────────────────────────────────────────────────
    all_pass = df["stage2"] & df["stage3"] & df["stage4"]
    passed   = df[all_pass].copy()
    rest     = df[~all_pass].copy()

    header = (
        f"{'코드':<8} {'종목명':<14} "
        f"{'S1':^4} {'S2':^4} {'S3':^4} {'S4':^4} "
        f"{'총점':>4} {'S2':>3} {'S3':>3} {'S4':>3}  "
        f"{'거래량':>8}  {'시가총액':>10}"
    )
    sep = "─" * len(header)

    def _print_row(row: pd.Series):
        name = name_map.get(row["ticker"], row["ticker"])
        print(
            f"{row['ticker']:<8} {name:<14} "
            f"{_stage_badge(row['stage1']):^4} "
            f"{_stage_badge(row['stage2']):^4} "
            f"{_stage_badge(row['stage3']):^4} "
            f"{_stage_badge(row['stage4']):^4} "
            f"{int(row['total_score']):>4} "
            f"{int(row['s2_score']):>3} "
            f"{int(row['s3_score']):>3} "
            f"{int(row['s4_score']):>3}  "
            f"{_format_volume(row['volume']):>8}  "
            f"{_format_cap(row['market_cap']):>10}"
        )

    print()
    print("=" * len(sep))
    print(" 스크리닝 결과 — 전 단계 통과 종목")
    print("=" * len(sep))
    print(header)
    print(sep)

    if passed.empty:
        print("  (없음)")
    else:
        for _, row in passed.iterrows():
            _print_row(row)

    if not rest.empty:
        print()
        print(f"── 부분 통과 ({len(rest)}개) ─" + "─" * (len(sep) - 18))
        print(header)
        print(sep)
        for _, row in rest.iterrows():
            _print_row(row)

    print("=" * len(sep))

    # ── CSV 저장 ────────────────────────────────────────────────────────────
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    filename  = datetime.now().strftime("%Y%m%d_%H%M") + ".csv"
    filepath  = os.path.join(output_dir, filename)

    # 종목명 컬럼 추가 후 저장
    save_df = df.copy()
    save_df.insert(1, "name", save_df["ticker"].map(name_map).fillna(""))
    save_df.to_csv(filepath, index=False, encoding="utf-8-sig")
    print(f"\nCSV 저장 완료: {filepath}")

    # ── 스크리닝 로그 저장 + 연속 등장 일수 계산 ────────────────────────────
    streak_map = _save_screening_log(df)

    # ── Notion 업로드 ────────────────────────────────────────────────────────
    if upload_notion:
        from output.notion_uploader import upload_screener_to_notion
        print("[Notion] 스크리닝 결과 업로드 중...")
        market_map = _build_market_map()
        page_map = upload_screener_to_notion(df, market, elapsed, name_map, market_map)
        if page_map:
            print(f"[Notion] 스크리닝 결과 업로드 완료: {len(page_map)}개 종목")
        else:
            print("[Notion] 업로드 실패 또는 .env 미설정 — 로컬 CSV만 저장됨")
        return page_map, streak_map

    return {}, streak_map


# ---------------------------------------------------------------------------
# 3. 요약 출력
# ---------------------------------------------------------------------------

def print_summary(df: pd.DataFrame, elapsed: float | None = None) -> None:
    """스크리닝 결과 요약을 출력한다.

    Args:
        df:      run_screener()가 반환한 DataFrame
        elapsed: 실행 소요 시간(초). None이면 출력 생략.
    """
    if df is None or df.empty:
        print("요약할 결과가 없습니다.")
        return

    total_analyzed = len(df)
    stage2_pass    = int(df["stage2"].sum())
    stage3_pass    = int(df["stage3"].sum())
    stage4_pass    = int(df["stage4"].sum())
    all_pass       = int((df["stage2"] & df["stage3"] & df["stage4"]).sum())

    print()
    print("┌─────────────────────────────────┐")
    print("│         스크리닝 결과 요약        │")
    print("├─────────────────────────────────┤")
    print(f"│  1단계 통과 (기본)   : {total_analyzed:>5}개      │")
    print(f"│  2단계 통과 (추세)   : {stage2_pass:>5}개      │")
    print(f"│  3단계 통과 (타이밍) : {stage3_pass:>5}개      │")
    print(f"│  4단계 통과 (모멘텀) : {stage4_pass:>5}개      │")
    print("├─────────────────────────────────┤")
    print(f"│  최종 통과           : {all_pass:>5}개      │")
    if elapsed is not None:
        mins, secs = divmod(int(elapsed), 60)
        elapsed_str = f"{mins}분 {secs}초" if mins else f"{secs}초"
        print(f"│  소요 시간           : {elapsed_str:>8}   │")
    print("└─────────────────────────────────┘")
