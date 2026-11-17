# rock-cat — World Model 기술 검증

이 저장소는 **월드모델과 PPO의 실행 비용 및 검증 성능**을 비교하기 위한 최소 프로토타입입니다.

> **범위:** 표준 Gymnasium \`Pendulum-v1\` 제어 문제만 사용합니다. 실제 로켓 추진제·연소·내탄도·추력 모델 또는 그 최적화 기능은 포함하지 않습니다.

## 왜 이 실험을 하나요?

PPO와 월드모델은 동일한 계층의 기술이 아닙니다. PPO는 정책 최적화 알고리즘이고, 월드모델은 관측/행동으로부터 다음 상태를 예측하는 모델입니다. 이번 실험은 **작은 신경망 기반 동역학 모델을 학습한 뒤 그 안에서 PPO를 학습시켜**, 원래 환경에서 PPO를 직접 학습시키는 경우와 비교합니다.

이 구현은 완전한 Dreamer 또는 Ha–Schmidhuber의 VAE+MDN-RNN이 아닙니다. **원-스텝 MLP 월드모델 + PPO**의 개념 검증입니다.

## 준비 (Windows PowerShell / Python 3.11)

\`\`\`powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
\`\`\`

## 첫 실행

\`\`\`powershell
python world_model_poc.py --collect-steps 2000 --model-epochs 25 --ppo-steps 1024 --eval-episodes 5
\`\`\`

작은 테스트는 **동작·시간 측정 검증용**이며, 1,024 PPO 스텝만으로 정책의 성능 개선/수렴을 보장하지 않습니다.

실행 결과는 \`results/\` 아래에 저장합니다.

- \`transitions.npz\`: 실제 환경의 관측/행동/다음 상태 및 보상 데이터
- \`world_model.pt\`: 학습된 예측 모델의 가중치
- \`ppo_real.zip\`, \`ppo_world.zip\`: 직접 학습 정책과 예측 환경 학습 정책
- \`benchmark.json\`: 실행 시간, 환경 스텝별 평균/p50/p95, 예측 오차, 실제 환경 평가 반환

## 인위적인 환경 지연 실험

\`\`\`powershell
python world_model_poc.py --collect-steps 2000 --ppo-steps 1024 --synthetic-delay-ms 10 --out results/delay10
\`\`\`

이 옵션은 **실제 환경의 \`step()\`에 인위적 지연을 추가한 실험**입니다. 원래 시뮬레이터의 속도가 느리다는 근거가 아니고, 실제 openMotor 속도를 나타내지도 않습니다. 두 경우의 wall time과 월드모델 자체의 예측 오차를 함께 보세요.

## 측정 방법

1. 표준 환경의 데이터 수집 지연 및 예측 모델 학습 시간을 기록합니다.
2. PPO를 실제 환경과 학습한 가상 환경에서 **동일한 스텝 예산**으로 학습합니다.
3. 두 정책을 모두 원래 Pendulum 환경에서 동일한 seed로 평가합니다.
4. \`benchmark.json\`의 전체 시간, 환경 시간, 모델 예측 오차, 평가 반환을 함께 해석합니다.

**주의:** 이 설정에서 PPO 학습 스텝 수가 같아도, 월드모델을 만들기 위해 추가로 사용한 실제 환경 데이터 수집 비용까지 합하면 평가 예산은 같지 않습니다. 별도의 동등한 예산 비교가 필요합니다. 월드모델이 잘못 예측한 영역을 정책이 악용할 수 있으므로, *가상 환경에서만 성능이 좋다는 것은 성공이 아닙니다.*

## 기본 테스트

\`\`\`powershell
pytest -q
\`\`\`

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
