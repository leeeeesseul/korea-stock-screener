# 프로그램 진입점
# 데이터 수집 → 지표 계산 → 스크리닝 → 결과 출력 → 종목 상세 분석의 전체 흐름을 조율한다.

import argparse
import os
import sys
import time

import pandas as pd

from data.fetcher    import get_ticker_list
from screener.filter import run_screener
from output.result   import save_results, print_summary
from analyze         import analyze

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# 진행 표시줄
# ---------------------------------------------------------------------------

BAR_WIDTH = 30


def _make_progress_fn(label: str = "스크리닝"):
    """진행 상황을 퍼센트 바로 출력하는 콜백을 반환한다.

    출력 예: [============>         ] 58% (1450/2500) 005930
    """
    def progress_fn(current: int, total: int, ticker: str = ""):
        pct     = current / total if total else 0
        filled  = int(BAR_WIDTH * pct)
        # 마지막 칸은 ">" (진행 중 표시), 완료 시 전부 "="
        if filled < BAR_WIDTH:
            bar = "=" * filled + ">" + " " * (BAR_WIDTH - filled - 1)
        else:
            bar = "=" * BAR_WIDTH

        print(
            f"\r[{bar}] {pct*100:3.0f}% ({current}/{total})  {ticker:<8}",
            end="",
            flush=True,
        )

        if current == total:
            print()  # 완료 후 줄바꿈

    return progress_fn


# ---------------------------------------------------------------------------
# 종목 선택 & 상세 분석 루프
# ---------------------------------------------------------------------------

_name_cache: dict[str, str] = {}


def _get_name_map() -> dict[str, str]:
    """KOSPI·KOSDAQ 전 종목 코드→종목명 매핑을 반환한다 (1회 캐싱).

    1차: pykrx get_market_ticker_and_name (KRX 인증 필요)
    2차: pykrx stock.get_market_ticker_name 개별 조회 (느리지만 fallback)
    """
    global _name_cache
    if _name_cache:
        return _name_cache

    from data.fetcher import _last_weekday, get_ticker_list

    # 1차: KRX 배치 조회
    try:
        from pykrx.website.krx.market.wrap import get_market_ticker_and_name
        s = get_market_ticker_and_name(_last_weekday(), "ALL")
        result = s.to_dict()
        if result:
            _name_cache = result
            return _name_cache
    except Exception:
        pass

    # 2차: pykrx stock.get_market_ticker_name 개별 조회
    try:
        from pykrx import stock as _stock
        tickers = get_ticker_list()
        result = {}
        for t in tickers:
            try:
                name = _stock.get_market_ticker_name(t)
                if name:
                    result[t] = name
            except Exception:
                pass
        if result:
            _name_cache = result
            return _name_cache
    except Exception:
        pass

    _name_cache = {}
    return _name_cache


def _build_ticker_list(df: pd.DataFrame, streak_map: dict[str, int] | None = None) -> list[dict]:
    """스크리닝 결과 DataFrame을 번호가 붙은 종목 목록으로 변환한다.

    전 단계 통과(all_pass) 종목을 앞에 배치하고, 각각 total_score 내림차순.
    streak_map: {ticker: consecutive_days} — 연속 등장 일수
    """
    name_map   = _get_name_map()
    streak_map = streak_map or {}

    df = df.copy()
    df["_all_pass"] = df["stage2"] & df["stage3"] & df["stage4"]
    df_pass  = df[df["_all_pass"]].sort_values("total_score", ascending=False)
    df_rest  = df[~df["_all_pass"]].sort_values("total_score", ascending=False)
    ordered  = pd.concat([df_pass, df_rest], ignore_index=True)

    result = []
    for i, (_, row) in enumerate(ordered.iterrows(), 1):
        ticker = row["ticker"]
        consec = streak_map.get(ticker, 1)
        result.append({
            "num"          : i,
            "ticker"       : ticker,
            "name"         : name_map.get(ticker, ticker),
            "score"        : int(row["total_score"]),
            "all_pass"     : bool(row["_all_pass"]),
            "entry_timing" : bool(row.get("entry_near_support", False)),
            "entry_score"  : int(row.get("entry_score", 0)),
            "consecutive"  : consec,
        })
    return result


def _print_ticker_list(ticker_list: list[dict]) -> None:
    """번호·종목코드·종목명·총점·통과여부·진입타이밍·연속등장을 표 형식으로 출력한다."""
    print()
    print("┌─────────────────────────────────────────────────────────────────┐")
    print("│                    스크리닝 통과 종목 목록                        │")
    print("├────┬────────┬──────────────┬───────┬─────────┬──────────┬───────┤")
    print("│ No │  코드  │   종목명     │ 총점  │  통과   │ 진입타이밍│ 연속  │")
    print("├────┼────────┼──────────────┼───────┼─────────┼──────────┼───────┤")

    for item in ticker_list:
        badge  = "✓ 전통과" if item["all_pass"] else "─ 부분  "
        timing = "★ 즉시가능" if item.get("entry_timing") else "  대기중 "
        consec = item.get("consecutive", 1)
        streak = f"🔁{consec}일째" if consec >= 2 else "  신규  "
        print(
            f"│{item['num']:>3} │ {item['ticker']:<6} │ "
            f"{item['name']:<12} │ {item['score']:>4}점 │ {badge} │ {timing} │ {streak} │"
        )

    print("└────┴────────┴──────────────┴───────┴─────────┴──────────┴───────┘")
    print("  ★ 진입타이밍: 현재가가 MA20·MA60·볼린저하단 5% 이내")
    print("  🔁 연속: 직전 스크리닝에서도 동일 종목이 추천된 경우")


def _auto_analyze(
    df:               pd.DataFrame,
    screener_page_map: dict,
    upload_notion:    bool = True,
) -> None:
    """진입타이밍=즉시가능 AND 총점≥7 종목을 자동으로 상세 분석한다.

    Notion 사용 시 별도 분석 DB 페이지를 만들지 않고,
    스크리닝 행 페이지 내부에 분석 내용을 직접 추가한다.
    """
    mask    = df["entry_near_support"].astype(bool) & (df["total_score"] >= 7)
    targets = df[mask].sort_values("total_score", ascending=False)

    if targets.empty:
        return

    name_map = _get_name_map()
    total    = len(targets)
    print(f"\n자동 상세 분석 대상: {total}개 (즉시가능 + 7점 이상)")
    print("─" * 40)

    for i, (_, row) in enumerate(targets.iterrows(), 1):
        ticker  = row["ticker"]
        name    = name_map.get(ticker, ticker)
        page_id = screener_page_map.get(ticker)
        print(f"  [{i}/{total}] {name} ({ticker}) 분석 중...")
        try:
            # upload_notion=True 이고 스크리닝 page_id 가 있으면
            # 분석 DB 신규 페이지 대신 스크리닝 페이지에 블록 추가
            analyze(
                ticker,
                notion=upload_notion and not page_id,   # page_id 있으면 별도 분석 DB 업로드 안 함
                append_to_page_id=page_id if upload_notion else None,
            )
        except SystemExit:
            print(f"  [{i}/{total}] {ticker} 분석 중 오류 발생, 건너뜁니다.")
        except Exception as e:
            print(f"  [{i}/{total}] {ticker} 분석 중 오류 발생: {e}")

    print(f"자동 상세 분석 완료 ({total}개)\n")


def _push_to_auto_trader(
    df:         pd.DataFrame,
    streak_map: dict[str, int],
    name_map:   dict[str, str] | None = None,
) -> None:
    """스크리닝 기준 충족 종목을 자동매매 API watch list에 일괄 등록한다.

    기준:
      - entry_near_support = True  (즉시 진입 가능)
      - total_score >= AUTO_PUSH_MIN_SCORE (기본 7점)

    환경변수:
      AUTO_TRADER_API_URL   API 서버 주소 (예: http://localhost:8000)
                            미설정이면 이 함수는 아무것도 하지 않는다.
      AUTO_PUSH_MIN_SCORE   최소 점수 기준 (기본값: 7)
    """
    api_url = os.getenv("AUTO_TRADER_API_URL", "").rstrip("/")
    if not api_url:
        return

    try:
        import requests as _req
    except ImportError:
        print("\n[자동매매 연동] requests 패키지 없음 — pip install requests")
        return

    min_score = int(os.getenv("AUTO_PUSH_MIN_SCORE", "7"))
    mask      = df["entry_near_support"].astype(bool) & (df["total_score"] >= min_score)
    targets   = df[mask]

    if targets.empty:
        print(f"\n[자동매매 연동] 기준 충족 종목 없음 (즉시가능 + {min_score}점↑)")
        return

    tickers = targets["ticker"].tolist()
    scores  = {row["ticker"]: int(row["total_score"]) for _, row in targets.iterrows()}
    consec  = {t: streak_map.get(t, 1) for t in tickers}

    if name_map:
        names = {t: name_map.get(t, t) for t in tickers}
    else:
        names = {t: t for t in tickers}

    print(f"\n[스윙 자동매매 연동] {len(tickers)}개 종목 push 중 → {api_url}")
    for t in tickers:
        streak_badge = f" 🔁{consec[t]}일째" if consec[t] >= 2 else ""
        print(f"  {t} {names[t]} ({scores[t]}점){streak_badge}")

    try:
        resp = _req.post(
            f"{api_url}/api/swing-trader/watch/batch",
            json={
                "tickers"         : tickers,
                "source"          : "screener",
                "names"           : names,
                "scores"          : scores,
                "consecutive_days": consec,
            },
            timeout=5,
        )
        resp.raise_for_status()
        result = resp.json()
        added   = result.get("added", [])
        already = result.get("already_watching", [])
        total   = result.get("total_watch", "?")
        print(
            f"  → 신규 추가: {len(added)}개  |  기존 유지: {len(already)}개  "
            f"|  watch list 총 {total}개"
        )
        if added:
            added_names = [f"{t}({names.get(t, t)})" for t in added]
            print(f"  신규: {', '.join(added_names)}")
    except Exception as exc:
        print(f"  [경고] 자동매매 API 연동 실패 (스크리닝 결과는 정상 저장됨): {exc}")


def _interactive_loop(ticker_list: list[dict], upload_notion: bool = True) -> None:
    """종목 번호를 입력받아 상세 분석을 반복 실행한다.

    - 번호 입력: 해당 종목 analyze() 실행
    - 빈 입력 / 'q': 루프 종료
    """
    if not ticker_list:
        print("\n상세 분석할 종목이 없습니다.")
        return

    while True:
        _print_ticker_list(ticker_list)

        try:
            raw = input(
                "\n상세 분석할 종목 번호를 입력하세요 "
                f"(1~{len(ticker_list)}, 종료: 엔터 또는 q): "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n종료합니다.")
            break

        if not raw or raw.lower() == "q":
            print("상세 분석을 종료합니다.")
            break

        if not raw.isdigit():
            print(f"  올바른 번호를 입력해주세요 (1~{len(ticker_list)})")
            continue

        num = int(raw)
        if not (1 <= num <= len(ticker_list)):
            print(f"  범위를 벗어났습니다 (1~{len(ticker_list)})")
            continue

        item = ticker_list[num - 1]
        print(f"\n  → {item['name']} ({item['ticker']}) 상세 분석을 시작합니다...\n")

        try:
            analyze(item["ticker"], notion=upload_notion)
        except SystemExit:
            # analyze() 내부의 sys.exit(1)을 포착해 루프가 끊기지 않게 함
            print(f"  {item['ticker']} 분석 중 오류가 발생했습니다.")


# ---------------------------------------------------------------------------
# 실행 흐름
# ---------------------------------------------------------------------------

def run(market: str, test_mode: bool, test_limit: int = 50, upload_notion: bool = True):
    """전체 스크리너 실행 흐름을 조율한다."""

    # ── 1단계: 종목 리스트 수집 ────────────────────────────────────────────
    print(f"\n시장: {market}  |  모드: {'테스트 (상위 ' + str(test_limit) + '개)' if test_mode else '전체'}")
    print("종목 리스트 수집 중...", end=" ", flush=True)

    tickers = get_ticker_list(market)
    if not tickers:
        print("\n오류: 종목 리스트를 가져오지 못했습니다.")
        sys.exit(1)

    if test_mode:
        tickers = tickers[:test_limit]

    print(f"{len(tickers)}개 로드 완료")

    # ── 2단계: 스크리닝 실행 ──────────────────────────────────────────────
    print()
    start = time.time()

    df = run_screener(
        tickers,
        days=120,
        progress_fn=_make_progress_fn(),
    )

    elapsed = time.time() - start

    # ── 3단계: 결과 출력 및 저장 ──────────────────────────────────────────
    if df.empty:
        print("\n스크리닝 결과가 없습니다.")
        return

    screener_page_map, streak_map = save_results(df, upload_notion=upload_notion, market=market, elapsed=elapsed)
    print_summary(df, elapsed=elapsed)

    # ── 4단계: 자동 상세 분석 (즉시가능 + 7점 이상) ──────────────────────
    _auto_analyze(df, screener_page_map, upload_notion=upload_notion)

    # ── 5단계: 자동매매 watch list 연동 ──────────────────────────────────
    name_map = _get_name_map()
    _push_to_auto_trader(df, streak_map, name_map=name_map)

    # ── 6단계: 종목 선택 → 상세 분석 루프 ───────────────────────────────
    ticker_list = _build_ticker_list(df, streak_map=streak_map)
    _interactive_loop(ticker_list, upload_notion=upload_notion)


# ---------------------------------------------------------------------------
# CLI 진입점
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="한국 주식 스크리너",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python main.py                        # 전체 종목 (KOSPI + KOSDAQ)
  python main.py --market KOSPI         # 코스피만
  python main.py --market ALL --test    # 전체 중 상위 50개 테스트
  python main.py --no-notion            # Notion 업로드 없이 실행
        """,
    )
    parser.add_argument(
        "--market",
        choices=["KOSPI", "KOSDAQ", "ALL"],
        default="ALL",
        help="조회 시장 (기본값: ALL)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="테스트 모드: 종목 수를 50개로 제한",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="--test 모드에서 사용할 종목 수 (기본값: 50)",
    )
    parser.add_argument(
        "--no-notion",
        action="store_true",
        dest="no_notion",
        help="Notion 자동 업로드를 비활성화",
    )
    args = parser.parse_args()

    run(
        market=args.market,
        test_mode=args.test,
        test_limit=args.limit,
        upload_notion=not args.no_notion,
    )


if __name__ == "__main__":
    main()
