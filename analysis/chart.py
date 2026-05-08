# 차트 시각화 모듈
# mplfinance와 matplotlib을 사용해 캔들차트, 이동평균선, 거래량,
# 볼린저밴드, RSI, MACD, 스토캐스틱을 시각화하고 이미지로 저장한다.

import warnings
from datetime import datetime
from pathlib import Path

import platform
import matplotlib
import matplotlib.font_manager as fm
import matplotlib.text
import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD
from ta.volatility import BollingerBands

# ---------------------------------------------------------------------------
# 한글 폰트 설정
# mplfinance 가 figure 생성 시 rcParams 를 덮어쓰는 경우가 있으므로,
# 폰트 파일 경로를 모듈 수준에서 저장해두고 draw_chart 내부에서
# 모든 텍스트 요소에 직접 적용한다.
# ---------------------------------------------------------------------------
_OS         = platform.system()
_KR_FONT_FP : str | None = None   # 사용할 폰트 파일 절대 경로

if _OS == "Darwin":
    _KR_FONT_FP = None  # AppleGothic 은 파일 경로 없이 이름으로 접근
    matplotlib.rc("font", family="AppleGothic")
elif _OS == "Windows":
    for _candidate in [
        "C:/Windows/Fonts/malgun.ttf",
        "C:/Windows/Fonts/malgunbd.ttf",
        "C:/Windows/Fonts/NanumGothic.ttf",
    ]:
        if Path(_candidate).exists():
            fm.fontManager.addfont(_candidate)
            _KR_FONT_FP = _candidate
            matplotlib.rc("font", family=fm.FontProperties(fname=_candidate).get_name())
            break
    if not _KR_FONT_FP:
        matplotlib.rc("font", family="Malgun Gothic")
else:  # Linux
    matplotlib.rc("font", family="NanumGothic")

matplotlib.rcParams["axes.unicode_minus"] = False
warnings.filterwarnings("ignore")


def _apply_kr_font(fig) -> None:
    """figure 안의 모든 텍스트 요소에 한글 폰트를 직접 적용한다.

    mplfinance 가 rcParams 를 재설정하더라도 이미 생성된 텍스트 객체에
    FontProperties 를 직접 지정하면 올바르게 렌더링된다.
    """
    if _KR_FONT_FP:
        fp = fm.FontProperties(fname=_KR_FONT_FP)
    elif _OS == "Darwin":
        fp = fm.FontProperties(family="AppleGothic")
    else:
        fp = fm.FontProperties(family="NanumGothic")

    for obj in fig.findobj(matplotlib.text.Text):
        try:
            obj.set_fontproperties(fp)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 내부 유틸
# ---------------------------------------------------------------------------

def _to_mpf_df(df: pd.DataFrame) -> pd.DataFrame:
    """OHLCV 한글 컬럼을 mplfinance 요구 형식(영문)으로 변환한다."""
    result = df.rename(columns={
        "시가": "Open", "고가": "High", "저가": "Low",
        "종가": "Close", "거래량": "Volume",
    }).astype(float)
    if not isinstance(result.index, pd.DatetimeIndex):
        result.index = pd.to_datetime(result.index)
    return result


def _const_series(value: float, index: pd.Index) -> pd.Series:
    """지정값으로 채워진 Series를 반환한다 (참조선 용도)."""
    return pd.Series(np.full(len(index), value), index=index, dtype=float)


# ---------------------------------------------------------------------------
# 타점 시각화 헬퍼
# ---------------------------------------------------------------------------

def _fix_label_overlaps(fig, ax, annotations: list) -> None:
    """렌더링 후 실제 픽셀 bbox 기준으로 라벨 겹침을 완전히 해소한다.

    1) fig.canvas.draw() 로 강제 렌더링 → 실제 픽셀 bbox 획득
    2) 픽셀 공간에서 반복 분산 (위·아래로 절반씩 밀어냄)
    3) ax.transData.inverted() 로 data 좌표 역변환 후 ann.xyann 갱신
    """
    if not annotations or fig is None:
        return

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    # 실제 픽셀 bbox 수집
    raw_bboxes = [ann.get_window_extent(renderer) for ann in annotations]

    # y 중심 기준 내림차순 정렬 (화면 위쪽 = 높은 pixel y)
    order = sorted(
        range(len(raw_bboxes)),
        key=lambda i: (raw_bboxes[i].y0 + raw_bboxes[i].y1) / 2,
        reverse=True,
    )
    sorted_anns = [annotations[i] for i in order]
    centers     = [(raw_bboxes[i].y0 + raw_bboxes[i].y1) / 2 for i in order]
    heights     = [raw_bboxes[i].y1 - raw_bboxes[i].y0      for i in order]

    GAP_PX = 5  # 라벨 사이 최소 여백 (픽셀)

    for _ in range(3000):
        moved = False
        for i in range(len(centers) - 1):
            top_bottom = centers[i]     - heights[i]     / 2  # 위쪽 라벨의 아래 끝
            bot_top    = centers[i + 1] + heights[i + 1] / 2  # 아래쪽 라벨의 위 끝
            gap = top_bottom - bot_top
            if gap < GAP_PX:
                push = (GAP_PX - gap) / 2
                centers[i]     += push
                centers[i + 1] -= push
                moved = True
        if not moved:
            break

    # 새 y 위치를 data 좌표로 변환해 annotation 갱신
    inv = ax.transData.inverted()
    for ann, cy_px in zip(sorted_anns, centers):
        _, data_y = inv.transform((0.0, cy_px))
        x_frac = ann.xyann[0]          # axes fraction x 고정
        ann.xyann = (x_frac, data_y)


def _draw_targets(ax, targets: dict) -> list:
    """메인 캔들 패널(ax)에 지지·저항·타점·손절·목표가를 그린다.

    라벨 annotation 객체 목록을 반환한다.
    겹침 보정은 호출자가 레이아웃 확정 후 _fix_label_overlaps()를 호출해 수행한다.
    """

    def _hline(price: float, color: str, lw: float, ls: str, alpha: float = 0.9) -> None:
        ax.axhline(price, color=color, linewidth=lw, linestyle=ls, alpha=alpha)

    def _hband(low: float, high: float, color: str, alpha: float = 0.12) -> None:
        ax.axhspan(low, high, color=color, alpha=alpha)

    # ── 지지선 (선만, 라벨 없음) ─────────────────────────────────────────
    sup = targets.get("support", {})
    for lv in sup.get("strong", [])[:3]:
        if p := lv.get("price"):
            _hline(p, "#00aa44", 1.3, "-")
    for lv in sup.get("weak", [])[:3]:
        if p := lv.get("price"):
            _hline(p, "#44cc77", 0.8, "--")

    # ── 저항선 (선만, 라벨 없음) ─────────────────────────────────────────
    res = targets.get("resistance", {})
    for lv in res.get("strong", [])[:3]:
        if p := lv.get("price"):
            _hline(p, "#cc2222", 1.3, "-")
    for lv in res.get("weak", [])[:3]:
        if p := lv.get("price"):
            _hline(p, "#ee6666", 0.8, "--")

    # ── 라벨이 필요한 항목 수집 ───────────────────────────────────────────
    # 각 항목: (actual_price, label_text, line_color, fg_color, bg_color, lw, ls)
    items: list[tuple] = []
    bands: list[tuple] = []  # (lo, hi, color, alpha)

    # 매수 타점
    for i, pt in enumerate(targets.get("buy_points", [])[:3], 1):
        bp = pt.get("price")
        if not bp:
            continue
        lo    = pt.get("entry_zone_low",  bp)
        hi    = pt.get("entry_zone_high", bp)
        stars = "★" * max(1, min(3, pt.get("condition_count", 1)))
        src   = pt.get("support_sources", "")
        text  = f"매수{i} {stars}\n{int(bp):,}원" + (f"\n{src}" if src else "")
        bands.append((lo, hi, "#00cc44", 0.15))
        items.append((bp, text, "#007733", "#004d1a", "#ccffdd", 1.5, "-."))

    # 매도 타점
    for i, pt in enumerate(targets.get("sell_points", [])[:3], 1):
        sp = pt.get("price")
        if not sp:
            continue
        lo    = pt.get("exit_zone_low",  pt.get("entry_zone_low",  sp))
        hi    = pt.get("exit_zone_high", pt.get("entry_zone_high", sp))
        stars = "★" * max(1, min(3, pt.get("condition_count", 0))) if pt.get("condition_count") else "─"
        src   = pt.get("resistance_sources", pt.get("support_sources", ""))
        text  = f"매도{i} {stars}\n{int(sp):,}원" + (f"\n{src}" if src else "")
        bands.append((lo, hi, "#cc0000", 0.12))
        items.append((sp, text, "#990000", "#660000", "#ffe0e0", 1.5, "-."))

    # 손절선
    sl       = targets.get("stop_loss", {})
    sl_price = sl.get("stop_loss") if isinstance(sl, dict) else sl
    if sl_price:
        loss_pct = sl.get("loss_pct", "") if isinstance(sl, dict) else ""
        text = f"손절\n{int(sl_price):,}원" + (f" ({loss_pct}%)" if loss_pct else "")
        items.append((sl_price, text, "#ff8800", "#7a3c00", "#fff0d0", 1.8, "--"))

    # 목표가
    tp = targets.get("target_price", {})
    if isinstance(tp, dict):
        t1  = tp.get("target_primary")
        t2  = tp.get("target_resistance") or tp.get("target_pnf")
        ret = tp.get("potential_return", "")
        if t1:
            text = f"목표1\n{int(t1):,}원" + (f" (+{ret}%)" if ret else "")
            items.append((t1, text, "#7700cc", "#3d0066", "#f0e0ff", 1.8, "--"))
        if t2 and t2 != t1:
            items.append((t2, f"목표2\n{int(t2):,}원", "#aa44ee", "#3d0066", "#f0e0ff", 1.0, ":"))

    # ── 구역 밴드 & 가격선 ───────────────────────────────────────────────
    for lo, hi, color, alpha in bands:
        _hband(lo, hi, color, alpha)
    for price, _, lc, _, _, lw, ls in items:
        _hline(price, lc, lw, ls)

    if not items:
        return

    # ── 라벨 + 화살표 그리기 (초기 위치 = 실제 가격, 렌더 후 겹침 해소) ───
    items.sort(key=lambda x: x[0], reverse=True)   # 높은 가격 → 위
    annotations = []
    for price, text, lc, fg, bg, lw, ls in items:
        ann = ax.annotate(
            text,
            xy=(1.0,    price),      # 화살표 끝: axes 오른쪽 끝, 실제 가격
            xytext=(1.018, price),   # 초기 라벨 위치 = 실제 가격 (렌더 후 보정)
            xycoords=("axes fraction", "data"),
            textcoords=("axes fraction", "data"),
            fontsize=7,
            color=fg,
            va="center",
            ha="left",
            fontweight="bold",
            multialignment="left",
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor=bg,
                edgecolor=lc,
                linewidth=0.8,
                alpha=0.92,
            ),
            arrowprops=dict(
                arrowstyle="-",          # 직선 화살표 (끝 화살촉 없음)
                color=lc,
                lw=0.9,
                relpos=(0.0, 0.5),       # 라벨 왼쪽 중앙에서 출발
            ),
            annotation_clip=False,
        )
        annotations.append(ann)

    return annotations


# ---------------------------------------------------------------------------
# 공개 함수
# ---------------------------------------------------------------------------

def draw_chart(
    df: pd.DataFrame,
    ticker: str,
    targets: dict | None = None,
    output_dir: str = "output/charts",
) -> str | None:
    """캔들스틱·보조지표·타점 통합 차트를 PNG로 저장한다.

    차트 구성:
        Panel 0 (메인): 캔들스틱 + MA(5·20·60) + 볼린저밴드
                        + 지지/저항선 + 매수/매도 타점 + 손절/목표가
        Panel 1 (자동): 거래량 바
        Panel 2: RSI(14)
        Panel 3: MACD(12·26·9)
        Panel 4: 스토캐스틱(14·3)

    Args:
        df:         OHLCV DataFrame (한글 컬럼)
        ticker:     종목 코드
        targets:    analysis/targets.py 결과 dict (None이면 타점 표시 없음)
        output_dir: PNG 저장 폴더
    """
    if df is None or df.empty or len(df) < 30:
        print(f"[draw_chart] {ticker}: 데이터 부족 (최소 30행 필요)")
        return None

    try:
        df_mpf = _to_mpf_df(df)
        close  = df_mpf["Close"]
        high   = df_mpf["High"]
        low    = df_mpf["Low"]
        idx    = df_mpf.index

        # ── 지표 계산 ────────────────────────────────────────────────────
        bb      = BollingerBands(close=close, window=20, window_dev=2)
        bb_up   = bb.bollinger_hband()
        bb_mid  = bb.bollinger_mavg()
        bb_lo   = bb.bollinger_lband()

        rsi = RSIIndicator(close=close, window=14).rsi()

        _macd   = MACD(close=close, window_fast=12, window_slow=26, window_sign=9)
        macd_l  = _macd.macd()
        macd_s  = _macd.macd_signal()
        macd_h  = _macd.macd_diff()
        hist_colors = ["red" if v >= 0 else "blue" for v in macd_h.fillna(0)]

        _sto    = StochasticOscillator(high=high, low=low, close=close,
                                       window=14, smooth_window=3)
        stoch_k = _sto.stoch()
        stoch_d = _sto.stoch_signal()

        # ── addplot 구성 ─────────────────────────────────────────────────
        addplots = [
            # Panel 0: 볼린저밴드
            mpf.make_addplot(bb_up,  panel=0, color="#888888", width=0.8,
                             linestyle="--", alpha=0.7),
            mpf.make_addplot(bb_mid, panel=0, color="#4488cc", width=0.8,
                             linestyle="--", alpha=0.6),
            mpf.make_addplot(bb_lo,  panel=0, color="#888888", width=0.8,
                             linestyle="--", alpha=0.7),

            # Panel 2: RSI
            mpf.make_addplot(rsi,                        panel=2, color="#8844cc",
                             width=1.3, ylabel="RSI"),
            mpf.make_addplot(_const_series(70.0, idx),   panel=2, color="#cc4444",
                             width=0.7, linestyle="--", alpha=0.6),
            mpf.make_addplot(_const_series(30.0, idx),   panel=2, color="#44aa44",
                             width=0.7, linestyle="--", alpha=0.6),

            # Panel 3: MACD
            mpf.make_addplot(macd_h, panel=3, type="bar",
                             color=hist_colors, alpha=0.7, ylabel="MACD"),
            mpf.make_addplot(macd_l, panel=3, color="#2266cc", width=1.1),
            mpf.make_addplot(macd_s, panel=3, color="#cc6622", width=1.1),
            mpf.make_addplot(_const_series(0.0, idx),    panel=3, color="#666666",
                             width=0.7, linestyle="--", alpha=0.5),

            # Panel 4: 스토캐스틱
            mpf.make_addplot(stoch_k,                    panel=4, color="#2266cc",
                             width=1.2, ylabel="Stoch"),
            mpf.make_addplot(stoch_d,                    panel=4, color="#cc6622",
                             width=1.0, linestyle="--"),
            mpf.make_addplot(_const_series(80.0, idx),   panel=4, color="#cc4444",
                             width=0.7, linestyle="--", alpha=0.6),
            mpf.make_addplot(_const_series(20.0, idx),   panel=4, color="#44aa44",
                             width=0.7, linestyle="--", alpha=0.6),
        ]

        # ── 스타일 ────────────────────────────────────────────────────────
        mc = mpf.make_marketcolors(
            up="red", down="blue",
            edge="inherit", wick="inherit",
            volume={"up": "#ffaaaa", "down": "#aaaaff"},
        )
        style = mpf.make_mpf_style(
            marketcolors=mc,
            gridstyle="--",
            gridcolor="#dddddd",
            facecolor="#fafafa",
            figcolor="#ffffff",
        )

        # ── 저장 경로 ─────────────────────────────────────────────────────
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        date_str  = datetime.today().strftime("%Y%m%d")
        filepath  = str(Path(output_dir) / f"{ticker}_{date_str}.png")
        last_date = idx[-1].strftime("%Y-%m-%d")

        # ── 플롯 (title 제거 → fig.suptitle 로 분리) ─────────────────────
        fig, axes = mpf.plot(
            df_mpf,
            type="candle",
            mav=(5, 20, 60),
            volume=True,
            addplot=addplots,
            style=style,
            figsize=(20, 14),
            panel_ratios=(5, 1.5, 1.5, 1.5, 1.5),
            returnfig=True,
            tight_layout=False,
        )

        # axes 구조: 패널당 2개(main + twin) → axes[panel * 2]
        ax_main  = axes[0]
        ax_rsi   = axes[4]
        ax_stoch = axes[8]

        ax_rsi.set_ylim(0, 100)
        ax_stoch.set_ylim(0, 100)

        # ── 타점 시각화 ───────────────────────────────────────────────────
        target_annotations: list = []
        if targets:
            target_annotations = _draw_targets(ax_main, targets)

        # ── 상단 범례: 선 색상·종류별 의미 ──────────────────────────────
        legend_items = [
            (plt.Line2D([0], [0], color="#888888", linestyle="--", lw=1.2), "볼린저밴드"),
            (plt.Line2D([0], [0], color="#4488cc", linestyle="--", lw=1.2), "BB 중심"),
            (plt.Line2D([0], [0], color="#00aa44", linestyle="-",  lw=1.5), "강한 지지선"),
            (plt.Line2D([0], [0], color="#44cc77", linestyle="--", lw=1.0), "지지선"),
            (plt.Line2D([0], [0], color="#cc2222", linestyle="-",  lw=1.5), "강한 저항선"),
            (plt.Line2D([0], [0], color="#ee6666", linestyle="--", lw=1.0), "저항선"),
        ]
        if targets:
            buy_cnt  = len(targets.get("buy_points",  []))
            sell_cnt = len(targets.get("sell_points", []))
            sl_val   = targets.get("stop_loss", {})
            tp_val   = targets.get("target_price", {})

            if buy_cnt:
                legend_items.append(
                    (plt.Line2D([0], [0], color="#007733", linestyle="-.", lw=1.6),
                     f"매수 타점 ({buy_cnt}개)"))
            if sell_cnt:
                legend_items.append(
                    (plt.Line2D([0], [0], color="#990000", linestyle="-.", lw=1.6),
                     f"매도 타점 ({sell_cnt}개)"))
            if isinstance(sl_val, dict) and sl_val.get("stop_loss"):
                legend_items.append(
                    (plt.Line2D([0], [0], color="#ff8800", linestyle="--", lw=1.8),
                     "손절선"))
            if isinstance(tp_val, dict) and tp_val.get("target_primary"):
                legend_items.append(
                    (plt.Line2D([0], [0], color="#7700cc", linestyle="--", lw=1.8),
                     "목표가 (1차)"))
                if tp_val.get("target_resistance") or tp_val.get("target_pnf"):
                    legend_items.append(
                        (plt.Line2D([0], [0], color="#aa44ee", linestyle=":", lw=1.2),
                         "목표가 (2차)"))

        handles, labels = zip(*legend_items)
        _legend_fp   = (fm.FontProperties(fname=_KR_FONT_FP, size=7.5)
                        if _KR_FONT_FP else fm.FontProperties(size=7.5))
        _title_fp    = (fm.FontProperties(fname=_KR_FONT_FP, size=13, weight="bold")
                        if _KR_FONT_FP else fm.FontProperties(size=13, weight="bold"))

        # ── 여백: 오른쪽(라벨), 위쪽(제목+범례), 아래쪽 ─────────────────
        fig.subplots_adjust(left=0.055, right=0.74, top=0.90, bottom=0.05, hspace=0.10)

        # ── figure 제목 (axes 밖, 최상단) ────────────────────────────────
        title_obj = fig.suptitle(
            f"{ticker}  ·  {last_date} 기준",
            x=0.40, y=0.975,
            ha="center", va="top",
        )
        title_obj.set_fontproperties(_title_fp)

        # ── 범례: axes 바로 위쪽(figure 좌표) ────────────────────────────
        leg = fig.legend(
            handles, labels,
            prop=_legend_fp,
            loc="lower left",
            bbox_to_anchor=(0.055, 0.905),   # figure 좌표 (title 아래)
            bbox_transform=fig.transFigure,
            ncol=len(legend_items),           # 한 줄로 나열
            framealpha=0.80,
            handlelength=2.0,
            columnspacing=1.0,
            borderpad=0.5,
        )
        for txt in leg.get_texts():
            if _KR_FONT_FP:
                txt.set_fontproperties(fm.FontProperties(fname=_KR_FONT_FP, size=7.5))

        # mplfinance 가 덮어쓴 폰트를 모든 텍스트에 재적용
        _apply_kr_font(fig)

        # ── 레이아웃·폰트 확정 후 실제 픽셀 bbox 기준 라벨 겹침 해소 ──────
        # subplots_adjust(right=0.74) 이후에 측정해야 좌표가 정확하다.
        if target_annotations:
            _fix_label_overlaps(fig, ax_main, target_annotations)

        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close(fig)

        print(f"[draw_chart] 저장 완료: {filepath}")
        return filepath

    except Exception as e:
        print(f"[draw_chart] {ticker} 오류 발생: {e}")
        plt.close("all")
        return None
