"""PPO 학습 + 평가 스크립트 (Slot 그레인 환경).

실행 예:
    python train_ppo.py                                   # mock 시뮬레이터로 빠른 동작 확인
    python train_ppo.py --sim srm --map-dim 250 --n-envs 4 --timesteps 20000
    python train_ppo.py --sim srm --grain-model slot --map-dim 250 --fix-n 6

하는 일
1. 시뮬레이터(mock | openmotor | srm)를 골라 환경을 n_envs개 병렬로 만든다.
2. PPO를 timesteps만큼 학습하고 모델을 저장한다.
3. 같은 평가 에피소드(같은 seed → 같은 목표 곡선·초기 형상)에서
   학습된 정책과 무작위 정책을 비교해 표와 JSON으로 남긴다.

결과는 results/<run-name>/ 에 저장된다 (model.zip, monitor 로그, summary.json).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rocket_env import RocketGrainEnv, make_simulator
from rocket_env.simulator import GRAIN_MODELS

HERE = Path(__file__).resolve().parent


def make_env(sim: str, map_dim, grain_model: str, fix_n, max_steps: int, monitor_file=None):
    """SubprocVecEnv용 팩토리. 시뮬레이터는 각 워커 프로세스 안에서 처음 쓸 때 로드된다."""
    def _init():
        env = RocketGrainEnv(simulate=make_simulator(sim, map_dim, grain_model), fix_n=fix_n, max_steps=max_steps)
        return Monitor(env, filename=monitor_file)
    return _init


def evaluate(env: RocketGrainEnv, policy, seeds) -> dict:
    """에피소드별 초기 오차·최저 오차·성공 여부를 모은다. policy(obs) -> action."""
    initial, best, success, invalid, steps = [], [], [], [], []
    for seed in seeds:
        obs, info = env.reset(seed=int(seed))
        initial.append(info["error"])
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
        best.append(info["best_error"])
        success.append(bool(info["success"]))
        invalid.append(bool(info["invalid"]))
        steps.append(info["steps"])
    initial, best = np.asarray(initial), np.asarray(best)
    return {
        "episodes": len(seeds),
        "mean_initial_error": float(initial.mean()),
        "mean_best_error": float(best.mean()),
        "mean_error_reduction": float(np.mean(1.0 - best / np.maximum(initial, 1e-12))),
        "success_rate": float(np.mean(success)),
        "invalid_rate": float(np.mean(invalid)),
        "mean_steps": float(np.mean(steps)),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sim", choices=["mock", "openmotor", "srm"], default="mock")
    p.add_argument("--map-dim", type=int, default=None, help="FMM 격자 해상도 250~2000 (기본: 기준 모터 값 750)")
    p.add_argument("--grain-model", choices=GRAIN_MODELS, default="finocyl",
                   help='"slot"은 논문 단면 그대로 (sim=srm 전용)')
    p.add_argument("--timesteps", type=int, default=20_000)
    p.add_argument("--n-envs", type=int, default=1, help="병렬 환경 수 (실제 해석이면 CPU 코어 수 이하 권장)")
    p.add_argument("--n-steps", type=int, default=256, help="환경 하나당 롤아웃 길이")
    p.add_argument("--fix-n", type=int, default=None, help="슬롯 개수 고정")
    p.add_argument("--max-steps", type=int, default=20, help="에피소드 최대 스텝")
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None, help="결과 폴더 이름 (기본: 설정+시각)")
    args = p.parse_args()

    name = args.name or f"{args.sim}-{args.grain_model}-md{args.map_dim or 'ref'}-{time.strftime('%Y%m%d-%H%M%S')}"
    out = HERE / "results" / name
    out.mkdir(parents=True, exist_ok=True)

    fns = [make_env(args.sim, args.map_dim, args.grain_model, args.fix_n, args.max_steps, str(out / f"env{i}"))
           for i in range(args.n_envs)]
    vec = SubprocVecEnv(fns) if args.n_envs > 1 else DummyVecEnv(fns)

    model = PPO("MlpPolicy", vec, n_steps=args.n_steps, batch_size=min(64, args.n_steps * args.n_envs),
                seed=args.seed, verbose=0)
    print(f"[학습] sim={args.sim} grain_model={args.grain_model} map_dim={args.map_dim or '기준값'} "
          f"n_envs={args.n_envs} timesteps={args.timesteps}")
    start = time.perf_counter()
    model.learn(total_timesteps=args.timesteps)
    train_s = time.perf_counter() - start
    steps_done = int(model.num_timesteps)
    vec.close()
    model.save(out / "model")
    print(f"[학습] {steps_done} 스텝, {train_s:.0f} s ({steps_done / train_s:.1f} 스텝/s)")

    # 평가: 같은 seed 목록으로 학습 정책과 무작위 정책 비교 (학습 seed와 겹치지 않는 범위)
    eval_env = RocketGrainEnv(simulate=make_simulator(args.sim, args.map_dim, args.grain_model),
                              fix_n=args.fix_n, max_steps=args.max_steps)
    seeds = np.arange(100_000, 100_000 + args.eval_episodes)
    rng = np.random.default_rng(args.seed)
    trained = evaluate(eval_env, lambda obs: model.predict(obs, deterministic=True)[0], seeds)
    random = evaluate(eval_env, lambda obs: rng.integers(0, 3, size=4), seeds)

    print(f"[평가] 에피소드 {args.eval_episodes}개 (같은 목표·초기 형상)")
    print(f"{'':10s} {'초기 오차':>9s} {'최저 오차':>9s} {'오차 감소':>9s} {'성공률':>7s} {'비정상':>7s} {'스텝':>6s}")
    for label, r in (("PPO", trained), ("무작위", random)):
        print(f"{label:10s} {r['mean_initial_error']:9.3f} {r['mean_best_error']:9.3f} "
              f"{r['mean_error_reduction']:9.1%} {r['success_rate']:7.1%} {r['invalid_rate']:7.1%} "
              f"{r['mean_steps']:6.1f}")

    summary = {"args": vars(args), "train_seconds": train_s, "timesteps": steps_done,
               "eval": {"ppo": trained, "random": random}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[저장] {out}")


if __name__ == "__main__":
    main()
