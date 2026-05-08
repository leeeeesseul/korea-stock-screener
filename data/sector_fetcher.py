# 업종/테마 데이터 수집 모듈
# 네이버 금융 업종·테마 분류 페이지를 수집해 {ticker: sector}, {ticker: [themes]} 매핑을 반환한다.
# 캐시는 프로세스 수명 동안 유지 (1회 빌드 후 재사용).

from __future__ import annotations

import re
import time

import requests

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Referer":    "https://finance.naver.com/",
}
_BASE = "https://finance.naver.com/sise"

_sector_map: dict[str, str]        = {}   # ticker → 업종명
_theme_map:  dict[str, list[str]]  = {}   # ticker → [테마명, ...]
_sector_done = False
_theme_done  = False


# ---------------------------------------------------------------------------
# 내부 헬퍼
# ---------------------------------------------------------------------------

def _fetch_tickers(group_type: str, no: str) -> list[str]:
    """업종/테마 상세 페이지에서 종목 코드 목록을 가져온다."""
    url = f"{_BASE}/sise_group_detail.naver?type={group_type}&no={no}"
    try:
        r = requests.get(url, headers=_HEADERS, timeout=10)
        r.encoding = "euc-kr"
        return list(set(re.findall(r"item/main\.naver\?code=(\d+)", r.text)))
    except Exception:
        return []


def _fetch_group_links(group_type: str) -> list[tuple[str, str]]:
    """업종/테마 목록 페이지에서 [(no, name), ...] 를 가져온다."""
    url = f"{_BASE}/sise_group.naver?type={group_type}"
    try:
        r = requests.get(url, headers=_HEADERS, timeout=10)
        r.encoding = "euc-kr"
        return re.findall(rf"type={group_type}&no=(\d+)\">([^<]+)<", r.text)
    except Exception:
        return []


# ---------------------------------------------------------------------------
# 공개 함수
# ---------------------------------------------------------------------------

def build_sector_cache(verbose: bool = True) -> None:
    """업종 캐시를 빌드한다. 이미 빌드됐으면 즉시 반환."""
    global _sector_done
    if _sector_done:
        return

    links = _fetch_group_links("upjong")
    if not links:
        _sector_done = True
        return

    if verbose:
        print(f"  [업종] {len(links)}개 업종 수집 중...", end=" ", flush=True)

    for no, name in links:
        for ticker in _fetch_tickers("upjong", no):
            _sector_map[ticker] = name.strip()
        time.sleep(0.05)

    if verbose:
        print(f"{len(_sector_map)}개 종목 매핑 완료")
    _sector_done = True


def build_theme_cache(verbose: bool = True) -> None:
    """테마 캐시를 빌드한다. 이미 빌드됐으면 즉시 반환."""
    global _theme_done
    if _theme_done:
        return

    links = _fetch_group_links("theme")
    if not links:
        _theme_done = True
        return

    if verbose:
        print(f"  [테마] {len(links)}개 테마 수집 중...", end=" ", flush=True)

    for no, name in links:
        for ticker in _fetch_tickers("theme", no):
            _theme_map.setdefault(ticker, []).append(name.strip())
        time.sleep(0.05)

    if verbose:
        print(f"{len(_theme_map)}개 종목 매핑 완료")
    _theme_done = True


def get_sector(ticker: str) -> str:
    """종목 코드의 업종명을 반환한다. 캐시 미빌드 시 자동 빌드."""
    if not _sector_done:
        build_sector_cache()
    return _sector_map.get(ticker, "")


def get_themes(ticker: str, max_themes: int = 5) -> list[str]:
    """종목 코드의 테마 목록을 반환한다 (최대 max_themes개). 캐시 미빌드 시 자동 빌드."""
    if not _theme_done:
        build_theme_cache()
    return _theme_map.get(ticker, [])[:max_themes]


def get_themes_str(ticker: str, max_themes: int = 5, sep: str = ", ") -> str:
    """테마 목록을 문자열로 반환한다."""
    return sep.join(get_themes(ticker, max_themes))
