# FLY AI 1-Day 미니프로젝트 (ML + DL)

6개 팀(팀당 5–6명)이 3개 트랙(의료·투자·ESG) 중 하나를 골라 **머신러닝과 딥러닝을 비교**하고, 결과를 발표하는 1일(09:00–18:00) 프로젝트입니다.
Codespaces에서 바로 실행됩니다.

| 트랙 | 데이터 | 과제 | 주 지표 |
|---|---|---|---|
| `med` 의료 | MedMNIST PneumoniaMNIST (28×28 흉부 X-ray) | 폐렴 이진 분류 | F1 (재현율 중시) |
| `fraud` 투자 | Credit Card Fraud (서브샘플) | 사기 거래 탐지 | PR-AUC |
| `esg` ESG | OWID CO2/에너지 국가 패널 (1990–2022) | 다음 해 1인당 CO2 예측 | RMSE |

## 시작하기

1. 강사가 알려 준 팀 저장소를 엽니다 (또는 **Use this template → Create a new repository**).
2. **Code → Codespaces → Create codespace** (4 core / 16 GB 권장). 환경 구성은 자동이며 Windows·macOS·Linux 모두 같은 절차입니다.
3. 생성이 끝나면 팀 트랙의 `notebooks/<트랙>/` 노트북을 순서대로 실행합니다.
   - `01_eda` → `02_ml` → `03_dl` → `04_report`
4. 개인으로 `# TODO` 셀을 채웁니다. 막히면 팀 협업으로 문제를 해결합니다
5. 실험 결과는 `log_result(...)` 로 `reports/results.csv` 에 기록됩니다.
6. 발표 전 `reports/REPORT_TEMPLATE.md` 를 채워 슬랙에 제출합니다.

> 테스트셋은 `04_report` 에서 **딱 한 번**만 평가합니다. 모델 선택은 검증(val) 점수로만 하세요.

## 구조

```
.devcontainer/   Codespaces 설정 (python 3.12, 4 CPU/16GB)
data/<track>/    트랙별 데이터 + SOURCE.md(출처·라이선스)
src/miniproj/    공통 로더·평가·로깅 (load_track, evaluate, log_result)
notebooks/       뼈대 노트북 (트랙별 4개)
reports/         보고서·AI 로그·동료평가 템플릿
docs/            일정, 역할, 평가 기준, 트랙 스토리 카드
```

## 공통 API

```python
from miniproj import load_track, evaluate, log_result, set_seed
d = load_track("esg")          # d.X_train, d.y_train, d.X_val, ... d.primary
metrics = evaluate(d, y_true, y_pred, y_score)
log_result(d, "RF", "ML", metrics, split="val", note="n=300")
```

## 로컬 실행 (선택)

macOS / Linux
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```
Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
pip install -r requirements.txt
pip install -e .
```

## 유의 사항

- 의료 데이터는 교육용 저해상도 이미지이며 **임상 진단에 사용할 수 없습니다**. 투자 트랙은 투자 권유가 아니며, ESG는 국가 단위 집계입니다.
- AI 도구(Copilot 등)는 허용되지만 `reports/ai_log.md` 에 프롬프트·검증·오류 사례를 기록해야 합니다.
- 사용하지 않는 Codespace는 Stop 하고, 작업은 자주 커밋·푸시하세요.
