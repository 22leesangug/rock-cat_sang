# RocketGrainEnv — Gymnasium 환경 (담당: 상욱)

## 설치
가짜 시뮬레이터(mock)만 쓸 때:
```bash
pip install gymnasium numpy stable-baselines3
python check_env.py
```

실제 해석까지 쓸 때 (저장소 루트에서 실행):
```bash
git clone https://github.com/reilleya/openMotor.git vendor/openMotor
git -C vendor/openMotor checkout dcc7fd6
pip install -r rocket_grain_env/requirements-sim.txt
```
- openMotor의 Cython 확장(`mathlib/_find_perimeter_cy`)이 쓰는 Python 버전에 맞게 빌드돼 있어야 한다.
  Windows에서 검증한 조합은 Python 3.10 + numpy 1.26.4다 (scikit-fmm 휠이 NumPy 2와 맞지 않는다).
- openMotor를 다른 곳에 두었다면 환경 변수 `OPENMOTOR_ROOT`로 경로를 알려 준다 (`--sim srm` 전용).

## 한 번에 돌리기
```bash
cd rocket_grain_env
python check_env.py --sim srm --map-dim 250                 # 환경 점검 + 해석 시간·실패율
python train_ppo.py --sim srm --map-dim 250 --n-envs 6 --timesteps 20000   # 학습 + 평가
```
`train_ppo.py`는 학습 뒤 같은 평가 에피소드에서 PPO와 무작위 정책을 비교하고,
`results/<이름>/`에 모델·로그·`summary.json`을 남긴다.

| 옵션 | 뜻 |
| --- | --- |
| `--sim mock \| openmotor \| srm` | 가짜 / motorlib 직접 호출 / [srm_sim](https://github.com/bocchi428/srm_sim) 경유 |
| `--map-dim 250~2000` | FMM 격자 해상도. 낮을수록 빠르다 (750 → 250이면 Slot 형상 50개 평균 876 ms → 140 ms, 약 6배). 목표 곡선도 같은 값으로 만들어진다 |
| `--grain-model finocyl \| slot` | `finocyl` = openMotor Finocyl 근사(슬롯 끝이 직각), `slot` = 논문 단면 그대로(끝이 반원, `srm` 전용) |
| `--n-envs` | 병렬 환경 수. 실제 해석은 CPU 코어 수 이하로 |

## 구조
```
rocket_env/
  geometry.py          Slot 그레인 변수(N, Ri, w, f), 범위, 유효성 검사
  simulator.py         simulate(grain) -> (time, thrust) 구현 3종 + make_simulator
  rocket_grain_env.py  Gymnasium 환경 (reset/step, 클리핑, 비정상 종료)
check_env.py           env_checker + 무작위 1,000스텝 + 속도 측정 + PPO 스모크 테스트
train_ppo.py           PPO 학습 + 무작위 정책 대비 평가
requirements-sim.txt   실제 해석용 의존성 (srm_sim, scikit-fmm 등)
```

같은 저장소의 `grainrl/`(팀 파이프라인)과는 독립이다. `grainrl`은 openMotor Finocyl 값을
직접 설계 변수로 쓰고, 여기는 논문 Slot 변수(N, Ri, w, f)를 쓴다.

## 팀원별 사용법

**호진 (시뮬레이터)** — `simulator.py`에 구현이 들어 있다. 새 시뮬레이터를 끼울 때의
약속은 두 가지뿐이다: `(time, thrust)` numpy 배열을 돌려줄 것, 실패하면 `SimulationError`를 던질 것.
```python
from rocket_env import RocketGrainEnv, make_simulator
env = RocketGrainEnv(simulate=make_simulator("srm", map_dim=250, grain_model="slot"))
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
