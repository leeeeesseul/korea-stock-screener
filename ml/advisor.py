"""ml/advisor.py

스크리너 기준 개선 제안 모듈.

ml/trainer.py 의 Feature Importance 와
ml/analyzer.py 의 FP/FN 패턴을 바탕으로
screener/filter.py 의 현재 기준과 비교해 개선 방향을 제안한다.

실제 코드를 자동으로 수정하지 않는다. 제안만 출력한다.

사용법:
    python ml/advisor.py
"""

from __future__ import annotations

import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from ml.trainer import ALL_FEATURE_COLS, _INDICATOR_COLS, _SCORE_COLS


# ---------------------------------------------------------------------------
# 현재 스크리너 기준 (screener/filter.py 와 동기화 유지)
# ---------------------------------------------------------------------------

CURRENT_RULES = {
    "stage1": {
        "label"      : "1단계 — 기본 조건 (AND)",
        "conditions" : [
            ("volume",     "거래량",    "≥ 100,000주"),
            ("market_cap", "시가총액",  "≥ 500억"),
        ],
    },
    "stage2": {
        "label"      : "2단계 — 추세 (4개 중 2개 이상)",
        "threshold"  : 2,
        "total"      : 4,
        "conditions" : [
            ("ma_aligned",   "이동평균 정배열",   "MA5>MA20>MA60>MA120"),
            ("ichimoku_ok",  "일목균형표",        "구름 위 + 전환선>기준선"),
            ("adx_ok",       "DMI/ADX",           "ADX>25 & +DI>-DI"),
            ("grid_ok",      "그리드 차트",        "4개 이상 격자 위"),
        ],
    },
    "stage3": {
        "label"      : "3단계 — 타이밍 (6개 중 3개 이상)",
        "threshold"  : 3,
        "total"      : 6,
        "conditions" : [
            ("rsi_ok",    "RSI",         "50~70 구간"),
            ("macd_ok",   "MACD",        "골든크로스 또는 히스토그램 상승"),
            ("stoch_ok",  "스토캐스틱",  "골든크로스"),
            ("bb_ok",     "볼린저밴드",  "수축 또는 상향돌파"),
            ("cci_ok",    "CCI",         "과매도 반등"),
            ("co_ok",     "차이킨오실",  "제로선 상향돌파"),
        ],
    },
    "stage4": {
        "label"      : "4단계 — 모멘텀·패턴 (6개 중 2개 이상)",
        "threshold"  : 2,
        "total"      : 6,
        "conditions" : [
            ("surge_ok",      "거래량급증",    "평균 대비 1.5배 이상"),
            ("psych_ok",      "심리선",        "25~75 구간"),
            ("disparity_ok",  "이격도",        "±10% 이내"),
            ("tlb_ok",        "삼선전환도",    "음봉→양봉 전환"),
            ("pnf_ok",        "P&F",           "더블탑 돌파"),
            ("rc_ok",         "역시계곡선",    "매수 국면"),
        ],
    },
    "entry_bonus": {
        "label"      : "진입 타이밍 보너스 (최대 +3점)",
        "conditions" : [
            ("entry_near_ma20",   "MA20 근접",   "현재가 ±5% 이내"),
            ("entry_near_ma60",   "MA60 근접",   "현재가 ±5% 이내"),
            ("entry_near_bb_low", "볼린저 하단", "현재가 ±5% 이내"),
        ],
    },
}

# 지표 → (단계, 한글명) 매핑
_INDICATOR_META = {
    cond[0]: (stage_key, cond[1])
    for stage_key, stage in CURRENT_RULES.items()
    for cond in stage.get("conditions", [])
}


# ---------------------------------------------------------------------------
# 데이터 로드
# ---------------------------------------------------------------------------

def _load_model_and_importance() -> tuple[object, dict[str, float], list[str]]:
    """모델 로드 + feature importance dict 반환."""
    model_path   = Path("ml/models/screener_model.pkl")
    feature_path = Path("ml/models/feature_columns.json")

    if not model_path.exists():
        print("오류: ml/models/screener_model.pkl 이 없습니다.")
        print("  python ml/trainer.py 를 먼저 실행해주세요.")
        sys.exit(1)

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(feature_path, "r", encoding="utf-8") as f:
        feature_cols = json.load(f)

    importance = dict(zip(feature_cols, model.feature_importances_))
    return model, importance, feature_cols


def _load_full_dataset() -> pd.DataFrame:
    """screening_log + backtest 결과 조인 데이터셋 반환."""
    log_path = Path("data/screening_log.csv")
    if not log_path.exists():
        print("오류: data/screening_log.csv 가 없습니다.")
        sys.exit(1)

    result_dir = Path("backtest/results")
    csv_files  = sorted(result_dir.glob("*.csv")) if result_dir.exists() else []
    if not csv_files:
        print("오류: backtest/results/ 에 CSV 파일이 없습니다.")
        sys.exit(1)

    log_df = pd.read_csv(log_path, dtype={"ticker": str})
    log_df["screening_date"] = log_df["screening_date"].astype(str)

    frames  = [pd.read_csv(f, dtype={"ticker": str}) for f in csv_files]
    back_df = pd.concat(frames, ignore_index=True)
    back_df["screening_date"] = back_df["screening_date"].astype(str)
    back_df = back_df.drop_duplicates(subset=["ticker", "screening_date"], keep="last")
    back_df = back_df[back_df["result"].isin(["✅ 성공", "❌ 실패"])].copy()
    back_df["label"] = (back_df["result"] == "✅ 성공").astype(int)

    back_df = back_df.rename(columns={
        "timing"     : "bt_timing",
        "pass_stage" : "bt_pass_stage",
        "sector"     : "bt_sector",
        "total_score": "bt_total_score",
    })
    keep = ["ticker", "screening_date", "label", "return_pct",
            "bt_timing", "bt_pass_stage", "bt_sector", "bt_total_score"]
    keep = [c for c in keep if c in back_df.columns]

    df = pd.merge(log_df, back_df[keep], on=["ticker", "screening_date"], how="inner")
    if df.empty:
        print("오류: screening_log 와 backtest 결과의 공통 데이터가 없습니다.")
        sys.exit(1)
    return df


# ---------------------------------------------------------------------------
# 분석 헬퍼
# ---------------------------------------------------------------------------

def _rank_importance(importance: dict[str, float]) -> list[tuple[str, float, int]]:
    """(지표명, importance, 순위) 내림차순 리스트 반환."""
    sorted_items = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    return [(name, imp, rank + 1) for rank, (name, imp) in enumerate(sorted_items)]


def _stage_success_rates(df: pd.DataFrame) -> dict[str, dict]:
    """각 단계별 통과/미통과 그룹의 실제 성공률을 계산한다."""
    result = {}
    for col in ("stage2", "stage3", "stage4"):
        if col not in df.columns:
            continue
        passed  = df[df[col] == True]
        failed  = df[df[col] == False]
        result[col] = {
            "pass_rate"  : round(passed["label"].mean() * 100, 1) if len(passed) else None,
            "fail_rate"  : round(failed["label"].mean() * 100, 1) if len(failed) else None,
            "pass_count" : len(passed),
            "fail_count" : len(failed),
        }
    return result


def _per_indicator_success_rate(df: pd.DataFrame) -> dict[str, dict]:
    """각 지표별 OK 종목 vs 미충족 종목의 실제 성공률을 계산한다."""
    result = {}
    for col in _INDICATOR_COLS:
        if col not in df.columns:
            continue
        ok   = df[df[col].astype(bool)]
        nok  = df[~df[col].astype(bool)]
        if len(ok) < 3 or len(nok) < 3:
            continue
        ok_rate  = round(ok["label"].mean()  * 100, 1)
        nok_rate = round(nok["label"].mean() * 100, 1)
        result[col] = {
            "ok_rate"  : ok_rate,
            "nok_rate" : nok_rate,
            "lift"     : round(ok_rate - nok_rate, 1),   # 양수 = 지표 충족 시 성공률 높음
            "ok_count" : len(ok),
            "nok_count": len(nok),
        }
    return result


def _score_threshold_analysis(df: pd.DataFrame) -> dict[str, dict]:
    """각 단계 점수 컬럼에서 최적 임계값을 찾는다."""
    result = {}
    score_map = {
        "s2_score": ("stage2", CURRENT_RULES["stage2"]["threshold"], CURRENT_RULES["stage2"]["total"]),
        "s3_score": ("stage3", CURRENT_RULES["stage3"]["threshold"], CURRENT_RULES["stage3"]["total"]),
        "s4_score": ("stage4", CURRENT_RULES["stage4"]["threshold"], CURRENT_RULES["stage4"]["total"]),
    }
    for col, (stage, cur_thr, total) in score_map.items():
        if col not in df.columns:
            continue
        best_thr, best_acc = cur_thr, 0.0
        rows = []
        for thr in range(1, total + 1):
            subset = df[df[col] >= thr]
            if len(subset) < 5:
                continue
            rate = subset["label"].mean() * 100
            rows.append((thr, len(subset), round(rate, 1)))
            if rate > best_acc:
                best_acc, best_thr = rate, thr
        result[col] = {
            "current_threshold": cur_thr,
            "best_threshold"   : best_thr,
            "best_success_rate": round(best_acc, 1),
            "breakdown"        : rows,
        }
    return result


# ---------------------------------------------------------------------------
# 제안 생성
# ---------------------------------------------------------------------------

def _generate_recommendations(
    ranked       : list[tuple[str, float, int]],
    indicator_sr : dict[str, dict],
    score_thr    : dict[str, dict],
    stage_sr     : dict[str, dict],
) -> list[str]:
    """분석 결과로부터 제안 문자열 리스트를 생성한다."""
    suggestions = []
    total_feats = len(ranked)

    for name, imp, rank in ranked:
        meta   = _INDICATOR_META.get(name)
        stage  = meta[0] if meta else None
        label  = meta[1] if meta else name
        sr     = indicator_sr.get(name, {})
        lift   = sr.get("lift")

        pct_rank = rank / total_feats  # 0 = 최상위, 1 = 최하위

        # ── 핵심 지표 (상위 20%) ──────────────────────────────────────────
        if pct_rank <= 0.20:
            if lift is not None and lift < 0:
                suggestions.append(
                    f"⚠ [{label}] Feature Importance {rank}위(핵심)이지만 "
                    f"지표 충족 시 성공률이 오히려 {lift:+.1f}%p 낮음 → "
                    f"조건 방향 재검토 권장"
                )
            else:
                suggestions.append(
                    f"✅ [{label}] Feature Importance {rank}위 → 현행 유지 필수"
                )

        # ── 하위 30% 지표 ────────────────────────────────────────────────
        elif pct_rank >= 0.70:
            if lift is not None and abs(lift) < 3:
                suggestions.append(
                    f"🔻 [{label}] Feature Importance {rank}위 (하위 {100-int(pct_rank*100)}%) "
                    f"+ 충족 여부 성공률 차이 {lift:+.1f}%p → "
                    f"통과 조건에서 제거 또는 가중치 0으로 하향 검토"
                )
            elif lift is not None and lift < 0:
                suggestions.append(
                    f"⚠ [{label}] Feature Importance {rank}위이며 "
                    f"충족 시 성공률 {lift:+.1f}%p → 역방향 가능성, 조건 반전 검토"
                )
            else:
                suggestions.append(
                    f"🔻 [{label}] Feature Importance {rank}위 → 가중치 하향 검토"
                )

        # ── 중위권이지만 Lift 이상 ────────────────────────────────────────
        elif lift is not None and lift >= 15:
            suggestions.append(
                f"⬆ [{label}] Feature Importance {rank}위이지만 실제 성공률 기여 "
                f"{lift:+.1f}%p → 통과 필수 조건 격상 검토"
            )
        elif lift is not None and lift < -5:
            suggestions.append(
                f"⚠ [{label}] Feature Importance {rank}위이나 충족 시 성공률 "
                f"{lift:+.1f}%p → 조건 재검토 필요"
            )

    # ── 단계별 임계값 제안 ────────────────────────────────────────────────
    label_map = {"s2_score": "2단계(추세)", "s3_score": "3단계(타이밍)", "s4_score": "4단계(모멘텀)"}
    for col, info in score_thr.items():
        cur = info["current_threshold"]
        best = info["best_threshold"]
        if best != cur:
            direction = "강화(상향)" if best > cur else "완화(하향)"
            suggestions.append(
                f"📐 [{label_map.get(col, col)} 임계값] 현재 {cur} → "
                f"ML 최적값 {best} ({direction}) — "
                f"변경 시 해당 점수대 성공률 {info['best_success_rate']:.1f}%"
            )

    # ── 단계 통과/미통과 성공률 역전 감지 ────────────────────────────────
    stage_label = {"stage2": "2단계(추세)", "stage3": "3단계(타이밍)", "stage4": "4단계(모멘텀)"}
    for col, info in stage_sr.items():
        if info["pass_rate"] is None or info["fail_rate"] is None:
            continue
        diff = info["pass_rate"] - info["fail_rate"]
        if diff < 0:
            suggestions.append(
                f"🚨 [{stage_label.get(col)} 필터] 미통과 종목 성공률({info['fail_rate']}%)이 "
                f"통과 종목({info['pass_rate']}%)보다 {abs(diff):.1f}%p 높음 → "
                f"해당 단계 조건 전면 재검토 필요"
            )
        elif diff < 5:
            suggestions.append(
                f"ℹ [{stage_label.get(col)} 필터] 통과/미통과 성공률 차이 미미 "
                f"({diff:+.1f}%p) → 변별력 약함, 조건 강화 검토"
            )

    return suggestions


# ---------------------------------------------------------------------------
# 리포트 포맷
# ---------------------------------------------------------------------------

def _build_report(
    ranked       : list[tuple[str, float, int]],
    indicator_sr : dict[str, dict],
    score_thr    : dict[str, dict],
    stage_sr     : dict[str, dict],
    suggestions  : list[str],
    sample_count : int,
) -> str:
    lines = []
    W = 60

    def sec(title: str) -> str:
        return f"\n{'='*W}\n  {title}\n{'='*W}"

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines += [
        f"스크리너 ML 기반 개선 제안 리포트",
        f"생성일시: {now}  |  학습 샘플: {sample_count}건",
    ]

    # ── 1. 현재 기준 ──────────────────────────────────────────────────────
    lines.append(sec("1. 현재 스크리너 기준 (screener/filter.py)"))
    for stage_key, stage in CURRENT_RULES.items():
        thr   = stage.get("threshold")
        total = stage.get("total")
        thr_str = f" ({thr}/{total}개 이상 통과)" if thr else ""
        lines.append(f"\n  [{stage['label']}{thr_str}]")
        for cond in stage.get("conditions", []):
            lines.append(f"    - {cond[1]:<14} : {cond[2]}")

    # ── 2. ML Feature Importance ──────────────────────────────────────────
    lines.append(sec("2. ML Feature Importance (XGBoost)"))
    lines.append(f"  {'순위':<5} {'지표명':<24} {'Importance':>10}  {'단계':<14}  {'충족→성공률':>10}  {'미충족→성공률':>12}")
    lines.append("  " + "─" * 74)

    for name, imp, rank in ranked:
        meta      = _INDICATOR_META.get(name)
        stage_lbl = CURRENT_RULES.get(meta[0], {}).get("label", "─")[:12] if meta else "점수 컬럼"
        sr        = indicator_sr.get(name, {})
        ok_r  = f"{sr['ok_rate']:.1f}%"  if sr.get("ok_rate")  is not None else "  N/A"
        nok_r = f"{sr['nok_rate']:.1f}%" if sr.get("nok_rate") is not None else "  N/A"
        lift  = sr.get("lift")
        lift_str = f"({lift:+.1f}%p)" if lift is not None else ""
        lines.append(
            f"  {rank:>3}위  {name:<24} {imp:>10.4f}  {stage_lbl:<14}  {ok_r:>8}  {nok_r:>10}  {lift_str}"
        )

    # ── 3. 단계별 임계값 분석 ─────────────────────────────────────────────
    lines.append(sec("3. 단계별 점수 임계값 분석"))
    stage_name = {"s2_score": "2단계(추세)", "s3_score": "3단계(타이밍)", "s4_score": "4단계(모멘텀)"}
    for col, info in score_thr.items():
        cur  = info["current_threshold"]
        best = info["best_threshold"]
        lines.append(f"\n  [{stage_name.get(col, col)}]  현재 임계값: {cur}점  ML 최적: {best}점")
        lines.append(f"  {'임계값':>6}  {'샘플수':>6}  {'성공률':>7}")
        lines.append("  " + "─" * 24)
        for thr, cnt, rate in info["breakdown"]:
            mark = " ◀ 현재" if thr == cur else (" ★ ML최적" if thr == best and best != cur else "")
            lines.append(f"  {thr:>5}점+  {cnt:>6}건  {rate:>6.1f}%{mark}")

    # ── 4. 단계별 통과·미통과 성공률 ─────────────────────────────────────
    lines.append(sec("4. 단계별 통과 여부에 따른 실제 성공률"))
    for col, info in stage_sr.items():
        lbl  = stage_name.get(col.replace("stage", "s") + "_score", col)
        pr   = f"{info['pass_rate']:.1f}%" if info["pass_rate"] is not None else "N/A"
        fr   = f"{info['fail_rate']:.1f}%" if info["fail_rate"] is not None else "N/A"
        lines.append(
            f"  {col}: 통과({info['pass_count']}건) {pr}  /  미통과({info['fail_count']}건) {fr}"
        )

    # ── 5. 제안 사항 ──────────────────────────────────────────────────────
    lines.append(sec("5. 개선 제안 사항"))
    lines.append("  ※ 아래 제안은 ML 분석 결과이며, 반드시 사람이 검토 후 반영하세요.")
    lines.append("  ※ 실제 코드(screener/filter.py)는 자동으로 수정되지 않습니다.\n")
    if suggestions:
        for i, s in enumerate(suggestions, 1):
            lines.append(f"  {i:>2}. {s}")
    else:
        lines.append("  현재 기준이 ML 분석 결과와 큰 차이 없음 — 유지 권장")

    # ── 6. 적용 방법 안내 ─────────────────────────────────────────────────
    lines.append(sec("6. screener/filter.py 적용 방법 안내"))
    lines.append("""
  [임계값 변경 예시]
    _apply_stages() 함수 내:
      s2 = s2_score >= 2   →  s2 = s2_score >= 3   (강화)
      s3 = s3_score >= 3   →  s3 = s3_score >= 2   (완화)

  [지표 제거 예시]
    s4_conditions 리스트에서 해당 항목 주석 처리:
      # "pnf_ok",   ← 영향력 낮아 제거

  [진입타이밍 보너스 점수 조정 예시]
    entry_score 의 조건별 가중치:
      int(row.get("entry_near_ma20", False)) * 2   ← 가중치 2 부여
    """)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def run() -> None:
    print("\n스크리너 개선 제안 분석 시작")
    print("─" * 50)

    # ── 로드 ──────────────────────────────────────────────────────────────
    print("[1/4] 모델 및 데이터 로드 중...")
    model, importance, feature_cols = _load_model_and_importance()
    df = _load_full_dataset()
    print(f"  샘플 {len(df)}건  |  피처 {len(feature_cols)}개")

    # ── 분석 ──────────────────────────────────────────────────────────────
    print("[2/4] Feature Importance 및 지표별 성공률 분석 중...")
    ranked       = _rank_importance(importance)
    indicator_sr = _per_indicator_success_rate(df)
    score_thr    = _score_threshold_analysis(df)
    stage_sr     = _stage_success_rates(df)

    print("[3/4] 개선 제안 생성 중...")
    suggestions = _generate_recommendations(ranked, indicator_sr, score_thr, stage_sr)

    # ── 콘솔 요약 출력 ────────────────────────────────────────────────────
    print()
    print("  [현재 기준 vs ML 분석]")
    print(f"  {'지표명':<24} {'순위':>4}  {'충족→성공%':>9}  {'미충족→성공%':>11}  {'차이':>6}")
    print("  " + "─" * 60)
    for name, imp, rank in ranked:
        if name in _SCORE_COLS:
            continue
        sr    = indicator_sr.get(name, {})
        if not sr:
            continue
        lift  = sr.get("lift", 0)
        mark  = "▲" if lift >= 10 else ("▼" if lift <= -5 else " ")
        print(f"  {name:<24} {rank:>4}위  {sr['ok_rate']:>8.1f}%  {sr['nok_rate']:>10.1f}%  {lift:>+6.1f}%p {mark}")

    print()
    print("  [개선 제안]")
    for i, s in enumerate(suggestions, 1):
        print(f"  {i:>2}. {s}")

    # ── 리포트 저장 ────────────────────────────────────────────────────────
    print("\n[4/4] 리포트 저장 중...")
    report_text = _build_report(ranked, indicator_sr, score_thr, stage_sr, suggestions, len(df))

    report_dir  = Path("ml/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "recommendation.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"  저장 완료: {report_path}")
    print("\n분석 완료 — 제안 내용을 검토 후 screener/filter.py 에 직접 반영해주세요.")


if __name__ == "__main__":
    run()
