"""환경 점검 스크립트.

실행:
    python check_env.py                 # 가짜 시뮬레이터(mock)로 전체 점검
    python check_env.py --sim openmotor # 실제 openMotor로 점검 (1회 해석 시간·실패율 측정)
    python check_env.py --sim srm --map-dim 250 --grain-model slot   # srm_sim 경유

mock 모드
1. Gymnasium 공식 env_checker 통과 여부
2. 무작위 행동 1,000 스텝 동안 환경이 죽지 않는지 (교수님 권고 2)
3. 1회 해석 평균 시간 (시뮬레이터 교체 후 다시 재기)
4. (stable-baselines3가 설치돼 있으면) PPO가 실제로 돌아가는지 짧게 실행

openmotor / srm 모드
1. env_checker 통과 여부 (해석 몇 번만 호출하므로 실제 시뮬레이터로 돌려도 짧다)
5. 무작위 유효 Slot 형상 50개를 1회씩 해석해 시간(평균, p50, p95, 최대)과 실패율 출력
   - 시간은 성공한 해석만 집계. 실패는 예외·NaN·빈 결과 모두 포함.
   - 2~4번 점검은 1,000스텝 × 실제 해석이 너무 길어 생략한다.
"""
import argparse
import sys
import time

import numpy as np
from gymnasium.utils.env_checker import check_env

from rocket_env import RocketGrainEnv, make_simulator, sample_valid_grain
from rocket_env.simulator import GRAIN_MODELS

N_TIMING_SHAPES = 50


def check_mock(env: RocketGrainEnv) -> None:
    # 2. 무작위 행동 내구성 테스트
    obs, info = env.reset(seed=0)
    episodes = invalid = success = 0
    for _ in range(1000):
        obs, r, terminated, truncated, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs), "관측값이 observation_space를 벗어남"
        invalid += info["invalid"]
        success += info["success"]
        if terminated or truncated:
            episodes += 1
            obs, info = env.reset()
    print(f"[2] 1,000 스텝 완료 — 에피소드 {episodes}개, 비정상 형상 종료 {invalid}회, 목표 달성 {success}회")

    # 3. 해석 속도
    start, calls0 = time.perf_counter(), env.sim_calls
    env.reset(seed=1)
    for _ in range(200):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()
    elapsed = time.perf_counter() - start
    calls = env.sim_calls - calls0
    print(f"[3] 해석 1회 평균 {elapsed / calls * 1000:.2f} ms ({calls}회)")

    # 4. PPO 스모크 테스트
    try:
        from stable_baselines3 import PPO
    except ImportError:
        print("[4] stable-baselines3 미설치 — 건너뜀 (pip install stable-baselines3)")
    else:
        model = PPO("MlpPolicy", RocketGrainEnv(), n_steps=256, batch_size=64, verbose=0)
        model.learn(total_timesteps=2048)
        print("[4] PPO 2,048 스텝 학습 실행 확인")


def time_simulator(simulate, n: int = N_TIMING_SHAPES, seed: int = 0) -> dict:
    """무작위 유효 형상 n개를 1회씩 해석하고 시간·실패율을 모은다."""
    rng = np.random.default_rng(seed)
    times, failures = [], 0
    for _ in range(n):
        grain = sample_valid_grain(rng)
        start = time.perf_counter()
        try:
            t, F = simulate(grain)
            ok = len(t) > 1 and np.all(np.isfinite(t)) and np.all(np.isfinite(F))
        except Exception:
            ok = False
        elapsed = time.perf_counter() - start
        if ok:
            times.append(elapsed)
        else:
            failures += 1
    ms = np.asarray(times) * 1000
    return {
        "n": n,
        "failures": failures,
        "failure_rate": failures / n,
        "mean_ms": float(ms.mean()) if len(ms) else float("nan"),
        "p50_ms": float(np.percentile(ms, 50)) if len(ms) else float("nan"),
        "p95_ms": float(np.percentile(ms, 95)) if len(ms) else float("nan"),
        "max_ms": float(ms.max()) if len(ms) else float("nan"),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔(cp949)에서 한글·기호 출력 보장
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim", choices=["mock", "openmotor", "srm"], default="mock",
                        help="시뮬레이터 선택 (기본: mock). srm = srm_sim 경유")
    parser.add_argument("--map-dim", type=int, default=None, help="FMM 격자 해상도 250~2000 (실제 해석 전용)")
    parser.add_argument("--grain-model", choices=GRAIN_MODELS, default="finocyl",
                        help='"slot"은 논문 단면 그대로 (sim=srm 전용)')
    args = parser.parse_args()

    simulate = make_simulator(args.sim, args.map_dim, args.grain_model)
    env = RocketGrainEnv(simulate=simulate)

    # 1. 공식 체크
    check_env(env, skip_render_check=True)
    print(f"[1] env_checker 통과 (sim={args.sim})")

    if args.sim == "mock":
        check_mock(env)
        return

    stats = time_simulator(simulate)
    print(f"[5] 무작위 유효 형상 {stats['n']}개 1회 해석 (성공한 해석 기준 시간)")
    print(f"    평균 {stats['mean_ms']:.1f} ms | p50 {stats['p50_ms']:.1f} ms | "
          f"p95 {stats['p95_ms']:.1f} ms | 최대 {stats['max_ms']:.1f} ms")
    print(f"    실패 {stats['failures']}/{stats['n']}회 (실패율 {stats['failure_rate']:.1%})")


if __name__ == "__main__":
    main()
