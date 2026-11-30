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

## 실행 (Windows, 프로젝트 루트, 기존 README대로 openMotor를 빌드한 `.venv`에서)

**패키지 설치 주의**: 이 환경은 openMotor 빌드 때문에 `numpy==1.24.3`을 쓴다. `requirements.txt`의 numpy는 `>=1.26`이라 같은 `.venv`에서
`pip install -r requirements.txt`를 하면 numpy가 올라가 openMotor 확장이 깨질 수 있으니 **하지 말고**, README의 PPO 단계(80~81행)에 적힌 명령으로 설치하고
그래프용 패키지만 추가한다.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu   # 이미 설치했다면 생략
.\.venv\Scripts\python.exe -m pip install gymnasium==1.0.0 stable-baselines3==2.4.1                      # 이미 설치했다면 생략
.\.venv\Scripts\python.exe -m pip install "matplotlib>=3.8,<3.11"
.\.venv\Scripts\python.exe -c "import numpy, torch, gymnasium, stable_baselines3; print(numpy.__version__)"   # 1.24.3 이어야 함
```

### 1단계: 점검 (2~4분, 결과 아님)

```powershell
.\check-grain.cmd
```

패키지 → openMotor 1회 실행(시간·알림 수) → 작은 목표 라이브러리 → gymnasium `check_env` → PPO 미니 학습(워커 2개) → 평가·그래프까지 한 번에 확인한다.
첫 `FAIL`에서 멈추고 원인을 출력한다. 실패하면 출력 전체를 보내 달라.

### 2단계: 본 실행

```powershell
.\train-grain.cmd 0            # BATES, 시드 0. 이어서 1, 2 ... 로 시드 반복
.\train-grain.cmd 0 finocyl    # 슬릿형(2단계). 먼저 .\check-grain.cmd --family finocyl 로 속도부터 확인
```

설정(워커 수 14, 300k 스텝, 블러 0.02, 라이브러리 3000개)은 파일 상단에서 바꾼다. 하는 일: L1 목표 라이브러리 생성(최초 1회) → PPO 학습 → 미학습 시험 목표
(레벨당 64개)에서 정책·무작위 편집·무작위 탐색·진화 탐색·도달가능성 참고 비교 → 그래프. 소요 시간은 아직 측정하지 못했다.
(추정: 시뮬레이션 1회 0.03~0.07초 기준으로 학습 30~60분, 평가 10~20분 정도. 틀릴 수 있다.)

결과 폴더 `results/ppo-<시각>-s<시드>/` 안의 `eval-best/summary.json`, `per_target.csv`, `val_log.csv`, `config.json`과 그림 3장
(`training_curves.png`, `eval-best/improvement_traces.png`, `eval-best/examples.png`)을 보내 주면 분석하고 다음 수정안을 낸다.

시드 여러 개를 합쳐 표로 만들기. `evaluate.py`는 평가 예산, 허용오차, 블러, 설계 공간, 테스트 목표 전체의 해시(`comparability`)를 `summary.json`에 저장하고,
`aggregate.py`는 이 값이 하나라도 다른 실행은 **합치지 않고 오류로 멈춘다**(예: 평가 예산 8회와 80회의 성공률을 평균 내는 실수 방지). 같은 조건이면 표 머리에 그 조건을 적는다.
시드를 바꿔도 테스트 목표가 같으려면 `--split-seed`와 목표 라이브러리가 같아야 한다. 일부러 섞어 보려면 `--allow-mismatch`(표에 경고가 붙는다):

```powershell
.\.venv\Scripts\python.exe scripts\aggregate.py --which best results\ppo-*-s0 results\ppo-*-s1 results\ppo-*-s2 --out results\summary.md
```

### 내가 정한 목표 곡선으로 설계 얻기

학습된 정책에 목표 곡선 CSV(헤더 `time,value`, 시간·추력 단위는 아무거나) 하나를 주면, 정책이 공통 시작 설계에서 형상을 한 단계씩 고치고 매 단계 실제 openMotor 결과를 되먹임받아
최종 설계를 돌려준다(시뮬레이션 최대 41회, 사람 개입 없음). 프로젝트 루트에서 실행한다.

```powershell
.\.venv\Scripts\python.exe scripts\design_for_target.py --run-dir results\ppo-<...> --target-csv my_target.csv --which best
```

결과 `results/ppo-<...>/design-my_target/`: `design.json`(설계 변수, openMotor 그레인 사전, 공식·설정 기준 오차), `result.csv`(그 설계의 추력 곡선),
`comparison.png`. 출력 마지막 줄의 `compare_csv.py` 명령으로 공식 수치를 따로 재현할 수 있다. 학습 때 보지 못한 모양의 곡선은 분포 밖이므로,
결과는 "이 설계 공간과 이 정책이 어디까지 가까워지는가"를 보여 줄 뿐 그 곡선이 도달 가능하다는 뜻이 아니다.

### 개별 명령 (필요할 때만)

```powershell
python scripts/make_targets.py --source-root vendor/openMotor --fixture vendor/openMotor/test/data/regression/simple/motor.ric --n 3000 --workers 14 --family bates --out results/targets_bates.npz
python scripts/train_ppo.py --source-root vendor/openMotor --fixture vendor/openMotor/test/data/regression/simple/motor.ric --library results/targets_bates.npz --family bates --n-envs 14 --total-steps 300000 --blur 0.02
python scripts/evaluate.py --run-dir results/ppo-<...> --which best --n-test 64 --workers 14 --reference-budget 600
python scripts/plot_training.py --run-dir results/ppo-<...>
# 테스트 (모의 시뮬레이터 + 실제 openMotor)
$env:OPENMOTOR_ROOT = "vendor/openMotor"; pytest tests/test_grainrl_*.py -q
# 파이프라인 모양만 openMotor 없이 점검: --sim fake (이 결과는 절대 보고하지 말 것)
```

`--blur 0`은 공식 기준 그대로다. 평가는 설정과 무관하게 공식 기준(블러 없음) 결과를 항상 함께 기록한다. 연구실 서버에서 시드를 동시에 돌릴 때는 워커 수를 코어 수에 맞춰 나눠 쓴다.

## 2단계: 슬릿형(finocyl) — 선택 옵션, 실제 시뮬레이터에서는 아직 한 번도 실행하지 못함

BATES 스택은 그레인이 차례로 소진될 때 계단 모양 곡선만 만든다. 슬릿형은 핀 때문에 연소면이 연속적으로 변하므로 더 다양한 곡선(진행형·퇴행형·완만한 곡선)을 만들 것으로 기대되고, 그러면 "평범하지 않은 곡선" 목표에 더 가까워진다. 이 기대는 아직 실제 시뮬레이터로 확인하지 못했다.
`--family finocyl`(`train-grain.cmd 0 finocyl`, `check-grain.cmd --family finocyl`)로 선택한다.

- 설계 변수(기본 그레인 2개, 변수 9개): 그레인마다 코어 지름, 핀 길이, 핀 폭, 길이 + 공통 핀 개수(3~8). 핀 길이는 "남은 반경 여유"의 비율, 핀 폭은 "핀 간격"의 비율로 정해
  어떤 변수 조합도 핀이 겹치지 않고 벽 두께가 바깥지름의 5% 이상이 되도록 구조적으로 보장한다. 핀 개수는 반올림되는 이산 변수라 작은 편집 스텝이 핀 개수를 바꾸지 않을 수 있다.
- **검증한 것**: 무작위 설계 400여 개와 극단 설계가 모두 openMotor 자체의 `getGeometryErrors()`(오류·경고 모두)를 통과한다(`tests/test_grainrl_openmotor.py`). 속성 이름은 upstream의 실제 fixture(`n2950` 등)와 같다.
- **검증하지 못한 것**: 슬릿형은 FMM 방식이라 `scikit-fmm`과 C 확장이 필요한데 작성 환경에는 없어 **실제 시뮬레이션을 돌려 보지 못했다.** 유효 비율, 곡선 다양성, 계산 시간, 시뮬레이터 알림 내용은 모두 미지수다.
  고정 사례 `c`(FMM)가 0.57초였던 점으로 보면 BATES(약 0.05초)보다 훨씬 느릴 가능성이 크다. 그 경우 학습 30만 스텝은 수 시간이 걸린다.
- 먼저 `.\check-grain.cmd --family finocyl`을 실행하면 무작위 설계 20개의 유효 개수, 평균 시간, 학습 시간 대략 추정이 나온다. 이 출력을 보내 주면 규칙·스텝 수를 맞춘다.
- 속도가 문제면 `--map-dim 400`처럼 FMM 격자 해상도를 낮출 수 있다(빠르지만 거칠다. 학습·평가·목표 라이브러리에 같은 값을 써야 한다). 같은 이유로 월드 모델(대리 모델)이 의미를 가지는 구간이다.
- 라이브러리와 설계 공간이 다르면(예: BATES 라이브러리로 슬릿형 학습) 환경 생성 시 오류로 막는다.

## 설계 요약

- 설계 벡터 p∈[0,1]^8 (BATES): 그레인 4개의 코어 지름(바깥지름의 25~80%)과 길이(기준의 50~150%). 바깥지름·노즐·추진제·해석 설정은 공식 `simple` 고정 사례 값으로 고정.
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

- **기본 파이프라인(`train-grain.cmd`)은 실제 openMotor를 직접 호출하며 학습한다.** 대리모델·월드모델 경로는 별도로 구현돼 있다(`docs/LEARNED_MODELS.md`, `train-grain-learned.cmd`); 단 torch 부분은 샌드박스에서 실행 검증하지 못했다. 저장소의 `world_model_poc.py`·`benchmark_training.py`는 Pendulum-v1 전용이다.
  README에도 "실제 openMotor에 연결된 월드모델은 아니다"라고 적혀 있다. 월드모델이 도움이 되는지는 현재 코드로 입증할 수 없다. 슬릿형처럼 시뮬레이션이 느린 구간에서 추가할 후보이며, 필요하면 같은 평가 조건(예산, 테스트 목표)으로 비교한다.

- **실제 PPO 학습은 한 번도 실행하지 못했다.** 작성 환경에 torch·stable-baselines3·gymnasium이 없다. 우리 스크립트의 로직(로그 기록, 체크포인트 저장, 모델 불러오기 평가, 그래프)은 SB3 인터페이스를 흉내 낸 임시 스텁으로 끝까지 돌려 확인했지만, **실제 SB3·gymnasium과의 호환은 `check-grain.cmd`가 로컬에서 처음 확인한다.** 하이퍼파라미터(`n_steps`, `ent_coef`, 신경망 크기, 보상 규모)는 조정되지 않은 초기값이다.
- 정책이 무작위·진화 탐색을 이기는지는 미지수다. 이기지 못해도 정직한 결과로 보고하면 된다.
- 유한한 BATES 스택의 표현력은 제한적이어서 L3(임의 곡선)는 대부분 도달 불가능할 가능성이 크다. `evaluate.py --reference-budget`이 목표별 도달 가능 하한을 추정한다.
- 시뮬레이터 결과의 물리적 타당성(알림 2건 포함)은 검증하지 않았다. 슬릿형은 구현했지만 실제 시뮬레이터로 실행해 보지 못했다(위 "2단계" 참고).
- 시드 반복·함수 유형 단위 일반화 분할은 아직 없다(`--seed`, `--split-seed`로 시드 반복은 가능).

## 실행 식별(run_id)과 중복 집계
`train_ppo.py`가 실행마다 무작위 `run_id`를 `config.json`에 기록하고, `evaluate.py`가 이를 `eval-*/summary.json`에 복사한다. `aggregate.py`는 같은 폴더(경로 표기·심볼릭 링크 무관)이거나 `run_id`가 같은 경우만 중복으로 중단한다. 팀원 PC마다 같은 상대경로(`results/trial` 등)를 써도 `run_id`가 다르면 서로 다른 실행으로 집계된다. `run_id`가 없는 예전 평가 결과만 기록된 `run_dir`이 같으면 복사본으로 간주한다(그 경우 evaluate.py를 다시 실행하면 해결). 단, 이미 끝난 학습 run은 `run_id`가 없으므로 새로 학습해야 한다.
