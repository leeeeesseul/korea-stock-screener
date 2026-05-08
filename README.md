# stock_mac — 한국 주식 스크리너 & 분석 시스템

pykrx 기반 한국 주식 스크리너입니다.  
KOSPI/KOSDAQ 전종목을 다단계 필터로 스크리닝하고, 통과 종목의 기술적·기본적 분석 리포트를 Notion에 자동 업로드합니다.  
ML 모델 기반 매매 조언, 백테스트, 자동매매 시스템 연동까지 지원합니다.

---

## 주요 기능

| 기능 | 설명 |
|---|---|
| **다단계 스크리닝** | 거래량·추세·모멘텀·진입타이밍 4단계 필터, 최대 19점 스코어링 |
| **상세 분석** | 기술적 지표 + 기본적 분석(PER/PBR/ROE) + 차트 이미지 자동 생성 |
| **Notion 자동 업로드** | 스크리닝 결과 및 종목 분석 리포트를 Notion DB에 자동 저장 |
| **백테스트** | 과거 스크리닝 기준의 성과 검증 + 기준 자동 최적화 |
| **ML 조언** | 과거 성공/실패 패턴 학습 기반 매매 타이밍 조언 |
| **자동매매 연동** | 스크리닝 결과를 full_stock 자동매매 API에 자동 push |

---

## 시스템 아키텍처

```
main.py (CLI 진입점)
    │
    ├── data/fetcher.py          종목 리스트 수집 (pykrx)
    │
    ├── screener/filter.py       다단계 스크리닝
    │       │
    │       ├── indicators/trend.py       추세 지표 (MA, MACD)
    │       ├── indicators/momentum.py   모멘텀 지표 (RSI, Stochastic)
    │       ├── indicators/timing.py     진입 타이밍 (지지선 근접)
    │       └── indicators/pattern.py   캔들 패턴
    │
    ├── analyze.py               종목 상세 분석
    │       │
    │       ├── analysis/fundamental.py  기본적 분석 (PER/PBR/ROE)
    │       ├── analysis/signal.py       매매 신호 종합
    │       ├── analysis/chart.py        차트 이미지 생성
    │       └── analysis/report.py      분석 리포트 생성
    │
    ├── output/notion_uploader.py   Notion API 업로드
    │
    ├── ml/trainer.py + advisor.py  ML 기반 매매 조언
    │
    └── backtest/                   백테스트 & 기준 최적화
```

---

## 스크리닝 로직

```
전종목 (KOSPI + KOSDAQ ~2,500개)
    │
    ▼ Stage 1 — 기본 필터
    거래량 ≥ 50만, 주가 1천~50만원 범위
    │
    ▼ Stage 2 — 추세 필터
    MA20 위에 있고 MACD 양전환 중
    │
    ▼ Stage 3 — 모멘텀 필터
    RSI 20~65 구간 (과매도 탈출 ~ 과매수 이전)
    │
    ▼ Stage 4 — 진입 타이밍
    현재가가 MA20·MA60·볼린저하단 5% 이내 (즉시 진입 가능)
    │
    ▼ 스코어링 (최대 19점)
    각 지표별 가중치 합산 → 상위 종목 Notion 업로드
```

---

## 기술 스택

- **언어**: Python 3.11
- **데이터**: pykrx (KRX 시세), pandas, numpy
- **기술적 지표**: ta (Technical Analysis library)
- **출력**: Notion API, matplotlib (차트)
- **ML**: scikit-learn (RandomForest 기반 패턴 분류)

---

## 실행 방법

```bash
# 1. 의존성 설치
pip install -r requirements.txt
pip install python-dotenv notion-client matplotlib scikit-learn requests

# 2. 환경변수 설정
cp .env.example .env
# .env 열어서 Notion 토큰 및 DB ID 입력

# 3. 전체 스크리닝 실행 (KOSPI + KOSDAQ)
python main.py

# 4. 특정 시장만 실행
python main.py --market KOSPI

# 5. 테스트 모드 (상위 50개만)
python main.py --test

# 6. Notion 업로드 없이 실행
python main.py --no-notion

# 7. 특정 종목 단독 분석
python analyze.py 005930   # 삼성전자
```

---

## 파일 구조

```
stock_mac/
├── main.py                      # CLI 진입점 + 전체 흐름 조율
├── analyze.py                   # 단일 종목 상세 분석
├── filter_config.json           # 스크리닝 필터 파라미터
├── .env.example                 # 환경변수 예시 (실제 값은 .env에)
│
├── data/
│   ├── fetcher.py               # pykrx 종목 리스트 & OHLCV 수집
│   └── sector_fetcher.py        # 섹터/업종 데이터 수집
│
├── screener/
│   └── filter.py                # 다단계 스크리닝 + 스코어링
│
├── indicators/
│   ├── trend.py                 # MA, MACD, 추세 강도
│   ├── momentum.py              # RSI, Stochastic, CCI
│   ├── timing.py                # 지지선 근접 여부 (진입 타이밍)
│   └── pattern.py               # 캔들 패턴 감지
│
├── analysis/
│   ├── fundamental.py           # PER, PBR, ROE, 재무 데이터
│   ├── signal.py                # 매매 신호 종합 판단
│   ├── chart.py                 # matplotlib 차트 이미지 생성
│   ├── report.py                # 분석 리포트 텍스트 생성
│   └── targets.py               # 목표가 / 손절가 계산
│
├── output/
│   ├── notion_uploader.py       # Notion API 업로드 (스크리닝/분석)
│   └── result.py                # 결과 저장 + 요약 출력
│
├── ml/
│   ├── trainer.py               # 과거 데이터 학습 (RandomForest)
│   ├── analyzer.py              # 패턴 분석
│   └── advisor.py               # 매매 타이밍 조언 생성
│
├── backtest/
│   ├── accumulator.py           # 스크리닝 이력 누적
│   ├── analyzer.py              # 백테스트 성과 분석
│   ├── validator.py             # 기준 유효성 검증
│   ├── pattern_miner.py         # 성공 패턴 마이닝
│   ├── apply.py                 # 최적화된 기준 적용
│   ├── auto_check.py            # 자동 성과 체크
│   └── notion_criteria_uploader.py  # 기준 변경 이력 Notion 기록
│
└── requirements.txt
```

---

## 연동: full_stock 자동매매

스크리닝 완료 후 기준 충족 종목(즉시가능 + 7점 이상)을 `full_stock` 자동매매 시스템 API에 자동 push합니다.

```bash
# .env에 자동매매 API 주소 설정
AUTO_TRADER_API_URL=http://localhost:8000
AUTO_PUSH_MIN_SCORE=7   # 기본값, 선택 사항
```

---

## 주의사항

- `.env`는 `.gitignore`에 포함되어 있으며 절대 커밋하지 않습니다
- Notion 연동 없이도 로컬 CSV/콘솔 출력으로 모든 기능 사용 가능 (`--no-notion`)
- pykrx는 KRX 데이터 포털 기반으로 장 마감 후 당일 데이터 조회 가능
