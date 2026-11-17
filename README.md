# rock-cat — World Model 기술 검증

이 저장소는 **월드모델과 PPO의 실행 비용 및 검증 성능**을 비교하기 위한 최소 프로토타입입니다.

> **범위:** 표준 Gymnasium `Pendulum-v1` 제어 문제만 사용합니다. 실제 로켓 추진제·연소·내탄도·추력 모델 또는 그 최적화 기능은 포함하지 않습니다.

## 왜 이 실험을 하나요?

PPO와 월드모델은 동일한 계층의 기술이 아닙니다. PPO는 정책 최적화 알고리즘이고, 월드모델은 관측/행동으로부터 다음 상태를 예측하는 모델입니다. 이번 실험은 **작은 신경망 기반 동역학 모델을 학습한 뒤 그 안에서 PPO를 학습시켜**, 원래 환경에서 PPO를 직접 학습시키는 경우와 비교합니다.

이 구현은 완전한 Dreamer 또는 Ha–Schmidhuber의 VAE+MDN-RNN이 아닙니다. **원-스텝 MLP 월드모델 + PPO**의 개념 검증입니다.

## 준비 (Windows PowerShell / Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 첫 실행

```powershell
python world_model_poc.py --collect-steps 2000 --model-epochs 25 --ppo-steps 1024 --eval-episodes 5
```

작은 테스트는 **동작·시간 측정 검증용**이며, 1,024 PPO 스텝만으로 정책의 성능 개선/수렴을 보장하지 않습니다.

실행 결과는 `results/` 아래에 저장합니다.

- `transitions.npz`: 실제 환경의 관측/행동/다음 상태 및 보상 데이터
- `world_model.pt`: 학습된 예측 모델의 가중치
- `ppo_real.zip`, `ppo_world.zip`: 직접 학습 정책과 예측 환경 학습 정책
- `benchmark.json`: 실행 시간, 환경 스텝별 평균/p50/p95, 예측 오차, 실제 환경 평가 반환

## 인위적인 환경 지연 실험

```powershell
python world_model_poc.py --collect-steps 2000 --ppo-steps 1024 --synthetic-delay-ms 10 --out results/delay10
```

이 옵션은 **실제 환경의 `step()`에 인위적 지연을 추가한 실험**입니다. 원래 시뮬레이터의 속도가 느리다는 근거가 아니고, 실제 openMotor 속도를 나타내지도 않습니다. 두 경우의 wall time과 월드모델 자체의 예측 오차를 함께 보세요.

## 측정 방법

1. 표준 환경의 데이터 수집 지연 및 예측 모델 학습 시간을 기록합니다.
2. PPO를 실제 환경과 학습한 가상 환경에서 **동일한 스텝 예산**으로 학습합니다.
3. 두 정책을 모두 원래 Pendulum 환경에서 동일한 seed로 평가합니다.
4. `benchmark.json`의 전체 시간, 환경 시간, 모델 예측 오차, 평가 반환을 함께 해석합니다.

**주의:** 이 설정에서 PPO 학습 스텝 수가 같아도, 월드모델을 만들기 위해 추가로 사용한 실제 환경 데이터 수집 비용까지 합하면 평가 예산은 같지 않습니다. 별도의 동등한 예산 비교가 필요합니다. 월드모델이 잘못 예측한 영역을 정책이 악용할 수 있으므로, *가상 환경에서만 성능이 좋다는 것은 성공이 아닙니다.*

## 기본 테스트

```powershell
python -m pytest -q
```

## 다음에 확인할 것

- 데이터 수집/월드모델 학습 비용을 포함한 **총 실행시간**
- 월드모델의 미사용 상태/행동에 대한 **예측 오차**
- 실제 환경에서 평가한 정책의 **성능 및 분산**
- 한 스텝 예측 정확도와 여러 스텝 롤아웃 오차의 차이
- 여러 seed에서의 재현성

## 참고 자료

- [World Models (Ha & Schmidhuber, 2018)](https://arxiv.org/abs/1803.10122)
- [Gymnasium Pendulum](https://gymnasium.farama.org/environments/classic_control/pendulum/)
- [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)


## 전체 학습시간 검증 — 계측 실험 (권장)

기본 smoke-test가 성공한 뒤 이 실험을 수행하세요.

~~~powershell
python benchmark_training.py --collect-steps 1000 --model-epochs 10 --ppo-steps 1024 --eval-episodes 3 --repeats 2 --out results/timing
~~~

이 실험은 다음 단계를 **각각 분리하여 측정**합니다.

| 구간 | JSON 출력 항목 |
| --- | --- |
| 실제 환경에서 학습 데이터 수집 | runs[].phases.data_collection_s |
| 월드모델 학습 및 미사용 데이터 평가 | runs[].phases.world_fit_and_validation_s |
| PPO 환경 경험 수집(rollout) | runs[].ppo_real.rollout / runs[].ppo_model.rollout |
| PPO 정책 신경망 계산(update) | runs[].ppo_real.policy_update / runs[].ppo_model.policy_update |
| PPO 행동 결정(policy forward) | runs[].ppo_real.policy_forward / runs[].ppo_model.policy_forward |
| Gymnasium 환경의 step/reset 호출 | runs[].ppo_real.env / runs[].ppo_model.env |
| 양쪽 정책의 실제 환경 평가 | runs[].phases.real_environment_evaluation_s |
| 단순 JSON 직렬화, 프로세스 통신 | transfer_microbenchmark |

결과는 results/timing/timing_report.json에 기록됩니다.
rollout 시간에는 환경 호출과 정책 추론 등이 **이미 포함**됩니다. 개별 측정 구간을 다시 모두 합하면 이중 계산됩니다.

### 계산이 느린 환경을 가정하는 실험 (실측 아님)

~~~powershell
python benchmark_training.py --collect-steps 1000 --model-epochs 10 --ppo-steps 1024 --eval-episodes 3 --repeats 2 --synthetic-delay-ms 10 --out results/delay10
~~~

이 방식은 실제 환경에 10ms의 인위적인 지연을 넣습니다. **openMotor 성능을 측정한 값이 아닙니다.**
추가 지연이 없을 때와 비교해 시뮬레이터가 느려지면 학습 전체 비용이 어떻게 달라질지 판단하기 위한 용도입니다.

### 독립적으로 준비된 실제 시뮬레이터의 고정 입력 실행 시간

이미 로컬에서 정상 실행되는 **고정된 검증용 입력**에 대해 프로그램 호출 시간이 얼마나 걸리는지 확인할 때
다음 일반 목적의 벤치마커를 사용할 수 있습니다.

~~~powershell
# 명령형 프로그램의 반복 호출: 매번 새 프로세스로 시작하므로 초기화 비용 포함
python benchmark_external.py command --repeats 10 --timeout 120 --out results/external_command.json -- python -c "print('hello')"

# 미리 준비된 0-인자 Python 함수: 한 번 임포트한 뒤 호출을 반복 (아래는 안전한 예시)
python benchmark_external.py callable --function time:time_ns --warmup 3 --repeats 100 --out results/external_callable.json
~~~

실제 연동이 가능한 **검증된 고정 시뮬레이터 호출**을 이미 보유하고 있다면, 위 프로그램의
command 또는 callable에 연결할 수 있습니다. 이 저장소는 실제 추진기관 설계,
형상 생성/변경, 추진 해석용 학습 에이전트를 구현하지 않습니다.

차이점:
- command: 외부 프로그램의 **프로세스 시작 + 계산 + 결과 반환**이 모두 포함
- callable: Python **임포트 시간 별도**, 이미 임포트한 함수만 반복 호출
- transport_benchmark.py: **더미 데이터**의 Python 함수·JSON·상주 서브프로세스 왕복시간만 측정

세 결과를 조합하면 어디에 비용이 집중되는지 파악하는 데 도움이 되지만,
서로 다른 코드 경로의 시간 차이를 곧바로 실제 시뮬레이터의 순수 통신 비용이라고 해석하면 안 됩니다.

### GitHub에서 자동 검증

[GitHub Actions](https://github.com/Gyashu5622/rock-cat/actions)에서 rock-cat-timing-reports 아티팩트를 확인할 수 있습니다.
자동 테스트는 GitHub의 Linux CPU 환경에서 실행됩니다. **Windows PC의 실측치가 아니며**
CPU 모델·라이브러리 버전·시뮬레이터 설정에 따라 실행 시간이 달라집니다.

### 실험 결과의 의미와 한계

- **기술적 성공:** PPO + Gymnasium + 월드모델 훈련이 오류 없이 끝나고 단계별 시간을 기록함.
- **아직 미검증:** 실제 openMotor 호출 시간, 최종 물리 모델과 데이터 연결, 학습 수렴·일반화.
- **월드모델이 낫다는 근거:** 데이터 수집과 예측 모델 구축 비용까지 합친 동일 실험 예산의 정확도/시간 비교가 필요.
- **반복성:** 예비 시험은 2회, 본격 실험은 여러 seed와 훨씬 더 많은 PPO 스텝이 필요.


### 기간 내 학습 가능성의 대략적 시나리오

벤치마크 JSON에 기록된 단계를 바탕으로, **가정한 시뮬레이터 1회 호출 시간**별로
단순 선형 외삽 결과를 만들 수 있습니다.

~~~powershell
python estimate_capacity.py --report results/timing/timing_report.json --sim-ms 1 10 100 --steps 10000 100000 --data-steps 1000 --out results/capacity.json
~~~

이는 **실험 설계용 계산**이지 실제 학습 수렴 시간이나 openMotor 측정값이 아닙니다.
학습에서 새로운 데이터를 반복 수집하거나 월드모델을 재학습해야 하는 비용,
예측 오류, 시뮬레이션 실패 등은 포함하지 않으므로 실제 결과는 달라질 수 있습니다.

