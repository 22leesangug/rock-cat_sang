# rock-cat

강화학습 팀 프로젝트의 시뮬레이션 코드, 목표 곡선 평가기와 실험 보고서 도구를 관리합니다.

## 곡선 비교

입력은 첫 줄이 `time,value`인 CSV 두 개입니다. 저장소 루트에서 다음 명령을 실행하면 최대 오차, 평균 절대 오차(MAE), 최대 오차 위치와 통과 여부가 JSON으로 출력됩니다.

```powershell
python compare_csv.py target.csv result.csv
```

두 곡선은 각각 시간 범위와 높이를 정규화한 뒤 비교합니다. 현재 기본 통과 기준은 최대 오차 5% 이하와 MAE 2% 이하를 모두 만족하는 것입니다.

## 평가기와 보고서 테스트

```powershell
python -m pytest -q tests/test_grainrl_curves.py tests/test_report_inputs.py tests/test_report_recovery.py
```

이 테스트들은 곡선 계산, 잘못된 입력 처리, 보고서 저장 중 중단과 복구를 확인합니다.

## 프로젝트 문서

| 문서 | 내용 |
| --- | --- |
| [팀 회의안](docs/TEAM_COMPARISON.md) | 기준 입력, 곡선 전처리, 평가 기준 및 결과 교환 형식 |
| [환경과 평가 기준](docs/GRAIN_RL.md) | 프로젝트 구성과 실험 결과의 해석 |
| [학습 모델](docs/LEARNED_MODELS.md) | 모델별 실험 기록과 검증 범위 |
| [고정 입력 벤치마크](docs/FIXED_BENCHMARK.md) | 측정 환경 설정과 실행 방법 |
| [측정 기록](docs/MEASUREMENTS.md) | 실행 환경별 처리 시간과 측정 조건 |
