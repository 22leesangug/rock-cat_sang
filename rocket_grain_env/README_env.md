# RocketGrainEnv — Gymnasium 환경 (담당: 상욱)

## 설치
```bash
pip install gymnasium numpy stable-baselines3
python check_env.py
```

## 구조
```
rocket_env/
  geometry.py          Slot 그레인 변수(N, Ri, w, f), 범위, 유효성 검사   ← 범위 값 팀 합의 필요
  simulator.py         simulate(grain) -> (time, thrust) 인터페이스          ← 호진
  rocket_grain_env.py  Gymnasium 환경 (reset/step, 클리핑, 비정상 종료)      ← 상욱
check_env.py           env_checker + 무작위 1,000스텝 + 속도 측정 + PPO 스모크 테스트
```

## 팀원별 사용법

**호진 (시뮬레이터)** — `simulator.py`의 `openmotor_simulate`를 채운다.
약속은 두 가지뿐이다: `(time, thrust)` numpy 배열을 돌려줄 것, 실패하면 `SimulationError`를 던질 것.
```python
env = RocketGrainEnv(simulate=openmotor_simulate)
```

**상현 (보상·알고리즘)** — 보상 함수를 따로 만들어 주입한다. 환경 코드는 건드리지 않아도 된다.
```python
def my_reward(prev_err, err, info):
    if info["invalid"]:
        return -5.0
    return (prev_err - err) * 20 + (2.0 if info["success"] else 0.0)

from stable_baselines3 import PPO
env = RocketGrainEnv(reward_fn=my_reward, fix_n=6)
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100_000)
```

## 설계 요약
| 항목 | 내용 |
| --- | --- |
| 에피소드 | 목표 추력 곡선 1개, 최대 20스텝 동안 형상을 조금씩 수정 (다중 스텝 탐색) |
| 행동 | `MultiDiscrete([3,3,3,3])` — N, Ri, w, f 각각 줄이기/유지/늘리기 (연속 변수는 범위의 5%씩) |
| 관측 | 목표 곡선 32점, 현재 곡선 32점, 정규화된 형상 4개, 현재 오차, 남은 스텝 비율 (70차원) |
| 오차 | 공통 시간 격자에서 RMS 오차 ÷ 목표 최대 추력 |
| 종료 | 오차 < 3% (성공), 비정상 형상·해석 실패 (음의 보상), 20스텝 초과 (truncated) |
| 비정상 처리 | 범위 클리핑 → 기하 제약 검사 → 시뮬레이터 예외 흡수. 환경은 죽지 않는다 |
| 비교 실험 | `env.sim_calls` 속성에 누적 해석 횟수 기록 (누적값이라 결정성 검사를 깨므로 info에는 넣지 않음) (무작위 탐색·베이지안 최적화와 같은 예산 비교용) |

옵션: `fix_n=6`(N 고정), `max_steps`, `step_frac`, `success_tol`, `target_profiles=[(t, F), ...]`(목표 목록 지정).
평가 때는 `env.reset(options={"target": (t, F), "initial_grain": SlotGrain(...)})`로 목표와 초기 형상을 고정할 수 있다.

## 수요일 이후 정할 것
- 케이스 반경 R0와 변수 범위 (`geometry.py`의 임시값)
- 단일 스텝 구조로 갈 경우: `max_steps=1` + 행동을 절대값 Box로 바꾸는 변형 필요
- 기하 제약 3가지가 논문·openMotor 정의와 맞는지 확인
