# 그레인 형상 강화학습 (시뮬레이션 전용)

목표: 추력–시간 목표 곡선을 받아 openMotor 안에서 BATES 스택의 형상 변수를 편집해 가며 목표에 가까워지게 하는 정책을 PPO로 학습하고,
처음 보는 목표에서의 오차 감소 과정을 무작위·진화 탐색과 비교한다. 실물 제작·추진제·연소 시험은 다루지 않는다. 모든 결과는 "시뮬레이터 안의 성능"이다.

## 구성

| 파일 | 역할 |
| --- | --- |
| `grainrl/curves.py`, `compare_csv.py` | 인수인계 문서 3절의 정규화·오차·통과 판정 (+선택 블러) |
| `grainrl/grain_rules.py` | 설계 변수(코어 지름·길이 ×4개 BATES), 사전 규칙, 편집 행동 |
| `grainrl/om_sim.py` | 실제 `Motor.runSimulation()` 호출, 사후 규칙, 0 추력 끝점 제거 |
| `grainrl/targets.py` | 목표 L1(시뮬레이터 곡선) / L2(L1 이어붙임) / L3(문서 2절 임의 곡선) |
| `grainrl/env.py` | Gymnasium 환경(편집 행동, 최저기록 개선 보상) |
| `grainrl/baselines.py` | 무작위 편집, 무작위 탐색, (1+4) 진화, 도달가능성 참고 탐색 |
| `scripts/make_targets.py`, `train_ppo.py`, `evaluate.py` | 목표 라이브러리 생성 → 학습 → 평가·그래프 |

## 실행 (Windows PowerShell, 프로젝트 루트, 기존 README의 openMotor 설치 후)

```powershell
pip install -r requirements.txt

# 0) 파이프라인 점검 — openMotor 없이 해석식 모의 시뮬레이터 (결과를 보고하지 말 것)
python scripts/make_targets.py --sim fake --n 400 --workers 4 --out results/targets_fake.npz
python scripts/train_ppo.py --sim fake --library results/targets_fake.npz --n-envs 4 --total-steps 20000 --eval-every 5000

# 1) 실제 openMotor로 L1 목표 라이브러리 생성 (3000개, 병렬)
python scripts/make_targets.py --source-root vendor/openMotor --fixture vendor/openMotor/test/data/regression/simple/motor.ric --n 3000 --workers 12 --out results/targets_l1.npz

# 2) 학습 (결과: results/ppo-<시각>-s<시드>/)
python scripts/train_ppo.py --source-root vendor/openMotor --fixture vendor/openMotor/test/data/regression/simple/motor.ric --library results/targets_l1.npz --n-envs 12 --total-steps 300000 --blur 0.02

# 3) 평가 (검증에서 고른 best 체크포인트, 미학습 시험 목표 레벨별 64개)
python scripts/evaluate.py --run-dir results/ppo-<...> --which best --n-test 64 --workers 12 --reference-budget 600

# 테스트
$env:OPENMOTOR_ROOT = "vendor/openMotor"; pytest tests/test_grainrl_*.py -q
```

`--blur 0`(기본)은 공식 기준 그대로다. 평가는 어떤 설정이든 공식 기준(블러 없음) 결과를 항상 함께 기록한다.

## 설계 요약

- 설계 벡터 p∈[0,1]^8: 그레인 4개의 코어 지름(바깥지름의 25~80%)과 길이(기준의 50~150%). 바깥지름·노즐·추진제·해석 설정은 공식 `simple` 고정 사례 값으로 고정.
- 에피소드: 중심 설계(p=0.5)에서 시작, 최대 40회 편집(변수 하나를 ±0.1 또는 ±0.025). 목표 달성 시 조기 종료.
- 관측: 목표 곡선 64점 + 현재 곡선 64점 + 설계 변수 + 최저 최대오차/MAE, 현재 오차, 남은 횟수, 직전 무효 여부.
- 보상: 최대오차·MAE 각각 "종전 최저 기록 대비 줄어든 양 ÷ 초기값"의 평균. 기록 회복·악화에는 보상/감점 없음. 무효 설계는 거부(상태 유지, 보상 0)하고 횟수를 기록.
- 최종 반환: 초기 후보 포함, 통과 우선 → 최대오차 → MAE → 먼저 도달한 순. 서로 다른 후보의 최저값을 합산하지 않음.
- 분할: 라이브러리 인덱스로 train/val/test 분리(검증 16, 시험 64 / 레벨). L2는 같은 분할 안의 L1끼리만 이어붙임. L3는 시드 대역으로 분리. 생성기 버전은 `grainrl.GENERATOR_VERSION`, 규칙 버전은 `RULES_VERSION`.

## 이번에 실제 openMotor로 확인한 것

- 무작위 BATES 스택 440개 전부 유효, 1회 약 0.05초(2코어 샌드박스). 400개 라이브러리 생성 12~13초.
- 환경·기준선·평가 스크립트·그래프가 실제 openMotor 위에서 동작. 테스트 20개 통과(실제 openMotor 테스트 3개 포함).
- 고정 사례의 경고: 노즐 `fsolve` RuntimeWarning(분모 0, sqrt 음수, 수렴 불량)과 알림 2건("Max core Mach number exceeded", "Low exit pressure, nozzle flow may separate"). 경고가 없는 설계도 있는지는 확인하지 않았다.

## 반드시 알아야 할 발견

1. **끝점 0 추력**: openMotor는 첫·마지막 샘플의 추력이 0이다. 그대로 비교하면 완벽한 수평선과도 최대오차 1.0이 되어 어떤 설계도 통과할 수 없다(고정 사례의 "최대오차 1.0"과 같은 현상). `om_sim.trim_zero_ends`가 추력이 최대의 0.1% 이하인 양 끝 샘플을 제거한다. **팀 합의가 필요한 처리**이며, CSV로 내보낼 때도 같은 처리를 해야 `compare_csv.py` 결과와 일치한다.
2. **최대오차 기준의 민감도**: BATES 곡선은 그레인이 차례로 소진될 때 계단 모양이라, 모서리 위치가 조금만 어긋나도 최대 수직 거리가 크다. 목표를 만든 설계에서 변수마다 N(0,σ)만큼 벗어났을 때(4그레인, 목표 30개):

   | 설계 오차 σ | 공식 기준 통과 | 블러 0.02 통과 | 공식 최대오차 중앙값 |
   | --- | ---: | ---: | ---: |
   | 0 | 30/30 | 30/30 | 0.000 |
   | 0.005 | 3/30 | 18/30 | 0.26 |
   | 0.010 | 0/30 | 3/30 | 0.34 |
   | 0.025 | 0/30 | 2/30 | 0.39 |

   MAE는 같은 조건에서 0.005~0.017로 작다. 즉 "모양은 거의 맞지만 최대오차 0.05는 통과 못 하는" 경우가 대부분이다. 실제로 600회 탐색(국소 탐색·무작위 탐색)도 L1 목표에서 공식 기준 통과가 6개 중 0~1개였다. 통과율만으로는 개선 과정이 보이지 않을 수 있으니 **오차 감소율, 기준선 대비 격차, 도달가능성 참고값**을 함께 보고하는 것을 권한다. 기준을 바꿀지(블러 사용, 허용치 완화)는 팀과 교수님이 정할 사안이다.
3. 위 수치는 이 샌드박스에서 모은 소규모(목표 30개, 탐색 6~8개) 측정이며 통계적 결론이 아니다.

## 검증하지 못한 것 (솔직한 한계)

- **PPO 학습은 한 번도 실행하지 못했다.** 작성 환경에 torch·stable-baselines3가 없어 `train_ppo.py`는 문법 검사만 했고, 환경은 임시 gymnasium 스텁으로 점검했다. 실제 `check_env`(tests/test_grainrl_env.py)와 학습 실행은 로컬에서 처음 돈다. 하이퍼파라미터(`n_steps`, `ent_coef`, 신경망 크기, 보상 규모)는 조정되지 않은 초기값이다.
- 정책이 무작위·진화 탐색을 이기는지는 미지수다. 이기지 못해도 정직한 결과로 보고하면 된다.
- 유한한 BATES 스택의 표현력은 제한적이어서 L3(임의 곡선)는 대부분 도달 불가능할 가능성이 크다. `evaluate.py --reference-budget`이 목표별 도달 가능 하한을 추정한다.
- 시뮬레이터 결과의 물리적 타당성(알림 2건 포함)은 검증하지 않았다. finocyl 등 슬릿형은 아직 구현하지 않았다(같은 `grain_rules` 인터페이스로 확장 예정, FMM 계산이라 1회 시간부터 측정 필요).
- 시드 반복·함수 유형 단위 일반화 분할은 아직 없다(`--seed`, `--split-seed`로 시드 반복은 가능).
