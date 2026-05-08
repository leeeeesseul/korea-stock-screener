# 기본적 분석 모듈
# FinanceDataReader와 네이버 금융을 사용해
# PER·PBR·ROE·EPS·부채비율·유동비율·재무제표·52주 정보·외국인·기관 동향을 수집한다.

import warnings
from datetime import datetime, timedelta
from functools import lru_cache

import FinanceDataReader as fdr
import pandas as pd
import requests

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 내부 유틸
# ---------------------------------------------------------------------------

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def _latest(series: pd.Series) -> float | None:
    """NaN을 제외한 가장 최근 값을 float으로 반환한다. 없으면 None."""
    s = series.dropna()
    if s.empty:
        return None
    return float(s.iloc[-1])


def _col_by_name(df: pd.DataFrame, name: str) -> pd.Series | None:
    """MultiIndex 컬럼에서 ACC_NM(두 번째 레벨)이 name인 첫 번째 열을 반환한다."""
    for col in df.columns:
        label = col[1] if isinstance(col, tuple) else col
        if label == name:
            return df[col]
    return None


# ---------------------------------------------------------------------------
# 1. 기본 재무지표 (PER, PBR, ROE, EPS, 부채비율, 유동비율)
# ---------------------------------------------------------------------------

def _fetch_valuation(ticker: str) -> dict:
    """invest_index(rpt=5, frq=1) — 가치분석 분기 지표에서 PER·PBR·EPS를 수집한다."""
    from FinanceDataReader.naver.snap import invest_index

    result: dict = {"per": None, "pbr": None, "eps": None}
    try:
        df = invest_index(ticker, rpt="5", frq="1")
        for key, name in [("per", "PER"), ("pbr", "PBR"), ("eps", "EPS")]:
            col = _col_by_name(df, name)
            result[key] = _latest(col) if col is not None else None
    except Exception as e:
        print(f"[fundamental] {ticker} 가치지표 오류: {e}")
    return result


def _fetch_profitability(ticker: str) -> dict:
    """invest_index(rpt=1) — 수익성 지표에서 ROE를 수집한다."""
    from FinanceDataReader.naver.snap import invest_index

    result: dict = {"roe": None}
    try:
        df = invest_index(ticker, rpt="1", frq="0")
        col = _col_by_name(df, "ROE")
        result["roe"] = _latest(col) if col is not None else None
    except Exception as e:
        print(f"[fundamental] {ticker} 수익성지표 오류: {e}")
    return result


def _fetch_stability(ticker: str) -> dict:
    """invest_index(rpt=3) — 안정성 지표에서 부채비율·유동비율을 수집한다."""
    from FinanceDataReader.naver.snap import invest_index

    result: dict = {"debt_ratio": None, "current_ratio": None}
    try:
        df = invest_index(ticker, rpt="3", frq="0")
        for key, name in [("debt_ratio", "부채비율"), ("current_ratio", "유동비율")]:
            col = _col_by_name(df, name)
            result[key] = _latest(col) if col is not None else None
    except Exception as e:
        print(f"[fundamental] {ticker} 안정성지표 오류: {e}")
    return result


# ---------------------------------------------------------------------------
# 2. 재무제표 — 매출액·영업이익·순이익 (최근 4분기)
# ---------------------------------------------------------------------------

def _fetch_income_statement(ticker: str) -> dict:
    """finstate_summary(freq='Q') — 분기 재무제표에서 최근 4분기 합산 손익을 수집한다.

    Returns:
        {
          "revenue_ttm"       : float | None  — 최근 4분기 매출액 합계 (억원)
          "op_income_ttm"     : float | None  — 최근 4분기 영업이익 합계 (억원)
          "net_income_ttm"    : float | None  — 최근 4분기 순이익 합계 (억원)
          "revenue_recent"    : list[float]   — 분기별 매출액 (최근 4개, 오래된 순)
          "op_income_recent"  : list[float]   — 분기별 영업이익
          "net_income_recent" : list[float]   — 분기별 순이익
        }
    """
    from FinanceDataReader.naver.snap import finstate_summary

    result: dict = {
        "revenue_ttm": None, "op_income_ttm": None, "net_income_ttm": None,
        "revenue_recent": [], "op_income_recent": [], "net_income_recent": [],
    }
    try:
        df = finstate_summary(ticker, freq="Q")

        # 단순 컬럼명 (MultiIndex 아닌 경우) 처리
        def _get_col(name: str) -> pd.Series | None:
            if name in df.columns:
                return df[name]
            return _col_by_name(df, name)

        rev = _get_col("매출액")
        opi = _get_col("영업이익")
        net = _get_col("당기순이익")

        def _quarterly(series: pd.Series | None, n: int = 4) -> list[float]:
            if series is None:
                return []
            s = series.dropna().tail(n)
            return [float(v) for v in s]

        def _ttm(series: pd.Series | None) -> float | None:
            vals = _quarterly(series, 4)
            return float(sum(vals)) if len(vals) == 4 else None

        result["revenue_ttm"]       = _ttm(rev)
        result["op_income_ttm"]     = _ttm(opi)
        result["net_income_ttm"]    = _ttm(net)
        result["revenue_recent"]    = _quarterly(rev)
        result["op_income_recent"]  = _quarterly(opi)
        result["net_income_recent"] = _quarterly(net)

    except Exception as e:
        print(f"[fundamental] {ticker} 재무제표 오류: {e}")
    return result


# ---------------------------------------------------------------------------
# 3. 52주 정보
# ---------------------------------------------------------------------------

def _fetch_52week(ticker: str) -> dict:
    """fdr.DataReader — 최근 1년 가격 데이터에서 52주 고저 및 위치를 계산한다.

    Returns:
        {
          "week52_high"     : float | None  — 52주 신고가
          "week52_low"      : float | None  — 52주 신저가
          "week52_position" : float | None  — 현재가의 52주 고가 대비 위치 (%)
        }
    """
    result: dict = {
        "week52_high": None, "week52_low": None, "week52_position": None,
    }
    try:
        end   = datetime.today()
        start = end - timedelta(days=365)
        df    = fdr.DataReader(ticker, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))

        if df.empty:
            return result

        high52  = float(df["High"].max())
        low52   = float(df["Low"].min())
        current = float(df["Close"].iloc[-1])

        result["week52_high"]     = high52
        result["week52_low"]      = low52
        result["week52_position"] = round(current / high52 * 100, 2) if high52 > 0 else None

    except Exception as e:
        print(f"[fundamental] {ticker} 52주 정보 오류: {e}")
    return result


# ---------------------------------------------------------------------------
# 4. 외국인·기관 동향 (네이버 금융 frgn 페이지 직접 파싱)
# ---------------------------------------------------------------------------

def _fetch_investors(ticker: str, days: int = 20) -> dict:
    """네이버 금융 외국인 매매 페이지에서 최근 N일 기관·외국인 순매수를 수집한다.

    fdr.naver.snap.investors()는 pandas 컬럼 길이 불일치 버그가 있어
    직접 HTML을 파싱한다.

    Returns:
        {
          "foreign_net_buy"     : int | None  — 최근 20일 외국인 순매수 합계 (주)
          "institution_net_buy" : int | None  — 최근 20일 기관 순매수 합계 (주)
        }
    """
    result: dict = {"foreign_net_buy": None, "institution_net_buy": None}
    try:
        url  = f"https://finance.naver.com/item/frgn.naver?code={ticker}"
        resp = requests.get(url, headers=_HEADERS, timeout=10)
        resp.raise_for_status()

        # pandas read_html로 테이블 파싱 (euc-kr 인코딩)
        import io
        tables = pd.read_html(io.StringIO(resp.text), encoding="euc-kr")

        # 날짜·기관·외국인 컬럼이 있는 테이블 탐색
        target = None
        for tbl in tables:
            cols = [str(c) for c in tbl.columns]
            if any("기관" in c for c in cols) and any("외국인" in c for c in cols):
                target = tbl
                break

        if target is None:
            return result

        # 컬럼명 정규화: 날짜 / 기관 / 외국인 열 식별
        col_map: dict = {}
        for col in target.columns:
            s = str(col)
            if "날짜" in s:
                col_map["date"] = col
            elif "기관" in s:
                col_map["institution"] = col
            elif "외국인" in s and "한도" not in s and "보유" not in s:
                col_map["foreign"] = col

        if "date" not in col_map:
            return result

        # 날짜 행만 필터 (NaN 제거)
        df = target.dropna(subset=[col_map["date"]]).copy()
        df = df[df[col_map["date"]].astype(str).str.match(r"\d{4}\.\d{2}\.\d{2}")]
        df = df.head(days)

        def _sum_col(col_key: str) -> int | None:
            if col_key not in col_map:
                return None
            series = (
                df[col_map[col_key]]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.replace("+", "", regex=False)
            )
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if numeric.empty:
                return None
            return int(numeric.sum())

        result["foreign_net_buy"]     = _sum_col("foreign")
        result["institution_net_buy"] = _sum_col("institution")

    except Exception as e:
        print(f"[fundamental] {ticker} 외국인/기관 동향 오류: {e}")
    return result


# ---------------------------------------------------------------------------
# 공개 함수
# ---------------------------------------------------------------------------

@lru_cache(maxsize=256)
def get_fundamental(ticker: str) -> dict:
    """종목의 기본적 분석 데이터를 딕셔너리로 반환한다.

    수집 항목:
        [기본 재무지표]
          per             (float | None) — 주가수익비율
          pbr             (float | None) — 주가순자산비율
          roe             (float | None) — 자기자본이익률 (%)
          eps             (float | None) — 주당순이익 (원)
          debt_ratio      (float | None) — 부채비율 (%)
          current_ratio   (float | None) — 유동비율 (%)

        [손익 (최근 4분기 TTM, 단위: 억원)]
          revenue_ttm     (float | None) — 매출액
          op_income_ttm   (float | None) — 영업이익
          net_income_ttm  (float | None) — 순이익
          revenue_recent    (list[float]) — 분기별 매출액 (최근 4개)
          op_income_recent  (list[float]) — 분기별 영업이익
          net_income_recent (list[float]) — 분기별 순이익

        [52주 정보]
          week52_high     (float | None) — 52주 신고가
          week52_low      (float | None) — 52주 신저가
          week52_position (float | None) — 현재가의 52주 고가 대비 위치 (%)

        [외국인·기관 동향 (최근 20일)]
          foreign_net_buy     (int | None) — 외국인 순매수 합계 (주)
          institution_net_buy (int | None) — 기관 순매수 합계 (주)

    Args:
        ticker: 종목 코드 (예: "005930")

    Returns:
        수집 실패 항목은 None(또는 빈 리스트)으로 채워진 딕셔너리.
    """
    data: dict = {
        # 기본 재무지표
        "per": None, "pbr": None, "roe": None, "eps": None,
        "debt_ratio": None, "current_ratio": None,
        # 손익
        "revenue_ttm": None, "op_income_ttm": None, "net_income_ttm": None,
        "revenue_recent": [], "op_income_recent": [], "net_income_recent": [],
        # 52주
        "week52_high": None, "week52_low": None, "week52_position": None,
        # 외국인·기관
        "foreign_net_buy": None, "institution_net_buy": None,
    }

    try:
        data.update(_fetch_valuation(ticker))
        data.update(_fetch_profitability(ticker))
        data.update(_fetch_stability(ticker))
        data.update(_fetch_income_statement(ticker))
        data.update(_fetch_52week(ticker))
        data.update(_fetch_investors(ticker))
    except Exception as e:
        print(f"[get_fundamental] {ticker} 통합 수집 오류: {e}")

    return data


def evaluate_fundamentals(fund: dict) -> dict:
    """수집된 재무 지표를 평가해 투자 매력도 점수를 반환한다.

    평가 기준 (각 1점, 최대 6점):
        per_ok        — 0 < PER ≤ 20
        pbr_ok        — 0 < PBR ≤ 2
        roe_ok        — ROE ≥ 10%
        debt_ok       — 부채비율 ≤ 200%
        eps_positive  — EPS > 0
        near_52w_high — 52주 고가 대비 위치 ≥ 80% (가격 강도)

    Returns:
        {
          "score"        : int,   # 0~6
          "per_ok"       : bool,
          "pbr_ok"       : bool,
          "roe_ok"       : bool,
          "debt_ok"      : bool,
          "eps_positive" : bool,
          "near_52w_high": bool,
          "grade"        : str,   # "우수" / "양호" / "보통" / "주의"
        }
    """
    per  = fund.get("per")
    pbr  = fund.get("pbr")
    roe  = fund.get("roe")
    debt = fund.get("debt_ratio")
    eps  = fund.get("eps")
    pos  = fund.get("week52_position")

    per_ok        = bool(per  is not None and 0 < per  <= 20)
    pbr_ok        = bool(pbr  is not None and 0 < pbr  <= 2)
    roe_ok        = bool(roe  is not None and roe  >= 10)
    debt_ok       = bool(debt is not None and debt <= 200)
    eps_positive  = bool(eps  is not None and eps  > 0)
    near_52w_high = bool(pos  is not None and pos  >= 80)

    score = sum([per_ok, pbr_ok, roe_ok, debt_ok, eps_positive, near_52w_high])

    if score >= 5:
        grade = "우수"
    elif score >= 4:
        grade = "양호"
    elif score >= 3:
        grade = "보통"
    else:
        grade = "주의"

    return {
        "score"        : score,
        "per_ok"       : per_ok,
        "pbr_ok"       : pbr_ok,
        "roe_ok"       : roe_ok,
        "debt_ok"      : debt_ok,
        "eps_positive" : eps_positive,
        "near_52w_high": near_52w_high,
        "grade"        : grade,
    }
