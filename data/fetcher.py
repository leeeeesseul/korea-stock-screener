# 한국 주식 시장 데이터 수집 모듈
# - 종목 리스트·시가총액: pykrx (primary) → Naver Finance (fallback)
# - OHLCV: pykrx (primary) → yfinance (fallback)

import io
import os
import re
from datetime import datetime, timedelta

# pykrx import 전에 dotenv 로드 — KRX_ID/KRX_PW 가 있어야 KRX 인증 동작
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import pandas as pd
import requests
import yfinance as yf

# pykrx import — 로그인 실패 시 크래시 방지
# _PYKRX_AVAILABLE : pykrx import 성공 여부 (OHLCV 조회에 사용)
# _KRX_AUTH_AVAILABLE : KRX 인증 성공 여부 (시가총액·종목목록 조회에 사용)
import sys as _sys
import warnings

_PYKRX_AVAILABLE   = False
_KRX_AUTH_AVAILABLE = False

_devnull    = open(os.devnull, "w")
_old_stdout = _sys.stdout
_sys.stdout = _devnull
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from pykrx import stock
    _PYKRX_AVAILABLE = True
    _KRX_AUTH_AVAILABLE = bool(os.getenv("KRX_ID") and os.getenv("KRX_PW"))
except Exception:
    class _StockDummy:
        def __getattr__(self, name):
            def _noop(*a, **kw):
                import pandas as _pd
                return _pd.DataFrame()
            return _noop
    stock = _StockDummy()
finally:
    _sys.stdout = _old_stdout
    _devnull.close()

if not _PYKRX_AVAILABLE:
    print("[fetcher] pykrx 로드 실패 → Naver Finance / yfinance 로 대체합니다.")


# ---------------------------------------------------------------------------
# 캐시
# ---------------------------------------------------------------------------

_MARCAP_CACHE: dict[str, int] = {}
_MARKET_CACHE: dict[str, str] = {}   # ticker → "KOSPI" | "KOSDAQ"


def _load_marcap_cache() -> None:
    """KOSPI·KOSDAQ 전 종목 시가총액을 한 번만 다운로드해 캐시에 저장한다."""
    global _MARCAP_CACHE
    if _MARCAP_CACHE:
        return
    if not _KRX_AUTH_AVAILABLE:
        return  # Naver Finance 경로에서 캐시가 채워짐
    try:
        date = _last_weekday()
        df = stock.get_market_cap_by_ticker(date, market="ALL")
        _MARCAP_CACHE = {
            ticker: int(row["시가총액"])
            for ticker, row in df.iterrows()
            if row["시가총액"] > 0
        }
    except Exception as e:
        print(f"[_load_marcap_cache] 시가총액 캐시 로드 실패: {e}")


# ---------------------------------------------------------------------------
# 내부 유틸
# ---------------------------------------------------------------------------

def _today() -> str:
    return datetime.today().strftime("%Y%m%d")


def _last_weekday() -> str:
    dt = datetime.today()
    if dt.weekday() == 5:
        dt -= timedelta(days=1)
    elif dt.weekday() == 6:
        dt -= timedelta(days=2)
    return dt.strftime("%Y%m%d")


def _days_ago(n: int) -> str:
    return (datetime.today() - timedelta(days=n)).strftime("%Y%m%d")


# ---------------------------------------------------------------------------
# Naver Finance 폴백 — 종목 리스트
# ---------------------------------------------------------------------------

def _fetch_naver_listing(market: str = "ALL") -> list[tuple[str, int, str]]:
    """Naver Finance 시가총액 순위 페이지에서 (ticker, 시가총액, 시장) 목록을 가져온다.

    Returns:
        list of (ticker, marcap_원, "KOSPI"|"KOSDAQ")
    """
    sosok_map = {"ALL": [0, 1], "KOSPI": [0], "KOSDAQ": [1]}
    sosok_list = sosok_map.get(market, [0, 1])
    results: list[tuple[str, int, str]] = []

    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Referer": "https://finance.naver.com/",
        "Accept-Language": "ko-KR,ko;q=0.9",
    })

    for sosok in sosok_list:
        market_name = "KOSPI" if sosok == 0 else "KOSDAQ"

        # 1페이지 로드 후 총 페이지 수 확인
        base_url = (
            f"https://finance.naver.com/sise/sise_market_sum.naver?sosok={sosok}"
        )
        try:
            resp = session.get(f"{base_url}&page=1", timeout=15)
            resp.encoding = "euc-kr"
        except Exception:
            continue

        # 마지막 페이지 번호 추출
        m = re.search(
            r'sise_market_sum\.naver\?sosok=\d+&amp;page=(\d+)"[^>]*>맨뒤', resp.text
        )
        total_pages = int(m.group(1)) if m else 100  # 못 찾으면 충분히 크게

        for page in range(1, total_pages + 1):
            if page > 1:
                try:
                    resp = session.get(f"{base_url}&page={page}", timeout=15)
                    resp.encoding = "euc-kr"
                except Exception:
                    break

            html = resp.text

            # 종목 코드 추출
            codes = re.findall(r'href="/item/main\.naver\?code=(\d{6})"', html)
            if not codes:
                break

            # 시가총액 파싱 (Naver 표시: 억원)
            caps: list[int] = []
            try:
                tables = pd.read_html(
                    io.StringIO(html), thousands=",", na_values=["-", ""]
                )
                cap_table = next(
                    (t for t in tables if "시가총액" in t.columns), None
                )
                if cap_table is not None:
                    for v in cap_table["시가총액"].dropna():
                        try:
                            caps.append(
                                int(float(str(v).replace(",", ""))) * 100_000_000
                            )
                        except ValueError:
                            caps.append(0)
            except Exception:
                pass

            if not caps:
                caps = [0] * len(codes)

            for code, cap in zip(codes, caps):
                results.append((code, cap, market_name))

    return results


# ---------------------------------------------------------------------------
# 공개 함수
# ---------------------------------------------------------------------------

def get_ticker_list(market: str = "ALL") -> list[str]:
    """코스피·코스닥 전체 종목 코드 리스트를 시가총액 내림차순으로 반환한다.

    1차: pykrx  2차: Naver Finance
    """
    global _MARCAP_CACHE, _MARKET_CACHE

    # 1차: pykrx (KRX 인증 자격증명이 있을 때만 시도)
    if _KRX_AUTH_AVAILABLE:
        try:
            date = _last_weekday()
            df = stock.get_market_cap_by_ticker(date, market=market)
            if not df.empty and "시가총액" in df.columns:
                df = df.sort_values("시가총액", ascending=False)
                if not _MARCAP_CACHE:
                    _MARCAP_CACHE = {
                        ticker: int(row["시가총액"])
                        for ticker, row in df.iterrows()
                        if row["시가총액"] > 0
                    }
                return df.index.tolist()
        except Exception as e:
            print(f"[get_ticker_list] KRX 조회 실패, Naver Finance로 전환: {e}")
    else:
        print("[get_ticker_list] KRX 인증 정보 없음 → Naver Finance 사용 (.env에 KRX_ID/KRX_PW 추가하면 KRX 직접 조회 가능)")

    # 2차: Naver Finance
    try:
        print("[get_ticker_list] Naver Finance에서 종목 목록 수집 중...")
        triples = _fetch_naver_listing(market)
        if not triples:
            return []

        triples.sort(key=lambda x: x[1], reverse=True)

        if not _MARCAP_CACHE:
            _MARCAP_CACHE = {code: cap for code, cap, _ in triples if cap > 0}
        if not _MARKET_CACHE:
            _MARKET_CACHE = {code: mkt for code, _, mkt in triples}

        return [code for code, _, _ in triples]
    except Exception as e:
        print(f"[get_ticker_list] Naver Finance 조회도 실패: {e}")
        return []


def get_ohlcv(ticker: str, days: int = 120) -> pd.DataFrame | None:
    """특정 종목의 최근 N 거래일치 OHLCV 데이터를 반환한다.

    1차: pykrx  2차: yfinance (.KS / .KQ)
    """
    # 1차: pykrx (import 성공 시 인증 없이도 사용 가능)
    if _PYKRX_AVAILABLE:
        try:
            fromdate = _days_ago(days * 2)
            todate = _last_weekday()
            df = stock.get_market_ohlcv(fromdate, todate, ticker)
            if df is not None and not df.empty:
                return df[["시가", "고가", "저가", "종가", "거래량"]].tail(days)
        except Exception:
            pass

    # 2차: yfinance
    try:
        market = _MARKET_CACHE.get(ticker, "KOSPI")
        suffix = ".KS" if market == "KOSPI" else ".KQ"
        start = _days_ago(days * 2)
        start_dt = f"{start[:4]}-{start[4:6]}-{start[6:8]}"

        ydf = yf.download(
            ticker + suffix,
            start=start_dt,
            progress=False,
            auto_adjust=True,
        )
        if ydf is None or ydf.empty:
            # suffix 반대로도 시도
            other = ".KQ" if suffix == ".KS" else ".KS"
            ydf = yf.download(
                ticker + other,
                start=start_dt,
                progress=False,
                auto_adjust=True,
            )
        if ydf is None or ydf.empty:
            return None

        # MultiIndex 컬럼 평탄화
        if isinstance(ydf.columns, pd.MultiIndex):
            ydf.columns = ydf.columns.get_level_values(0)

        ydf = ydf[["Open", "High", "Low", "Close", "Volume"]].tail(days).copy()
        ydf.columns = ["시가", "고가", "저가", "종가", "거래량"]
        ydf["거래량"] = ydf["거래량"].astype(int)
        return ydf
    except Exception as e:
        print(f"[get_ohlcv] {ticker} 오류 발생: {e}")
        return None


def get_market_cap(ticker: str) -> int | None:
    """특정 종목의 최신 시가총액(원)을 반환한다."""
    _load_marcap_cache()
    cap = _MARCAP_CACHE.get(str(ticker))
    return cap if cap else None


def is_valid_ticker(ticker: str) -> bool:
    """관리종목·거래정지 종목을 제외한 정상 거래 가능 종목인지 확인한다."""
    try:
        # pykrx 직접 조회 (import 성공 시 사용)
        df = None
        if _PYKRX_AVAILABLE:
            fromdate = _days_ago(14)
            todate = _last_weekday()
            df = stock.get_market_ohlcv(fromdate, todate, ticker)

        if df is None or df.empty:
            # get_ohlcv 폴백 (yfinance 포함)
            df = get_ohlcv(ticker, days=10)
            if df is None or df.empty:
                return False
            if df.tail(5)["거래량"].sum() == 0:
                return False
            cap = get_market_cap(ticker)
            return cap is not None and cap > 0

        if df.tail(5)["거래량"].sum() == 0:
            return False

        cap = get_market_cap(ticker)
        if cap is None or cap <= 0:
            return False

        return True
    except Exception as e:
        print(f"[is_valid_ticker] {ticker} 오류 발생: {e}")
        return False
