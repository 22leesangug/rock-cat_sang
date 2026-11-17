"""Reproducible end-to-end timing experiment for a NON-PROPULSION toy environment.

Runs real PPO and one-step learned-model PPO on Gymnasium Pendulum-v1.
Separates data collection, world-model fitting, PPO rollout, PPO update,
environment step, policy forward, evaluation, and serialization/IPC overhead.
A synthetic delay is optional and MUST NOT be reported as openMotor timing.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import gymnasium as gym
import stable_baselines3
from stable_baselines3 import PPO

from world_model_poc import (
    StepTimer, LearnedPendulumEnv, make_real_env, collect_transitions,
    train_dynamics, evaluate_on_real,
)
from transport_benchmark import measure_transport


def describe(samples, unit="ms"):
    values = np.asarray(samples, dtype=np.float64)
    if len(values) == 0:
        return {"count": 0}
    scale = 1000.0 if unit == "ms" else 1.0
    return {
        "count": int(len(values)),
        "mean_" + unit: float(values.mean() * scale),
        "p50_" + unit: float(np.percentile(values, 50) * scale),
        "p95_" + unit: float(np.percentile(values, 95) * scale),
        "max_" + unit: float(values.max() * scale),
        "sum_s": float(values.sum()),
    }


class TimedPPO(PPO):
    """Record rollout and training-update wall times separately."""

    def __init__(self, *args, **kwargs):
        self.rollout_times = []
        self.update_times = []
        super().__init__(*args, **kwargs)

    def collect_rollouts(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            return super().collect_rollouts(*args, **kwargs)
        finally:
            self.rollout_times.append(time.perf_counter() - start)

    def train(self):
        start = time.perf_counter()
        try:
            return super().train()
        finally:
            self.update_times.append(time.perf_counter() - start)


def train_timed(env: StepTimer, steps: int, seed: int):
    init_start = time.perf_counter()
    model = TimedPPO(
        "MlpPolicy", env, seed=seed, device="cpu", verbose=0,
        n_steps=128, batch_size=64, n_epochs=2,
        policy_kwargs={"net_arch": [32, 32]},
    )
    init_s = time.perf_counter() - init_start
    forward_times = []
    original_forward = model.policy.forward

    def measured_forward(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return original_forward(*args, **kwargs)
        finally:
            forward_times.append(time.perf_counter() - t0)

    model.policy.forward = measured_forward
    start = time.perf_counter()
    model.learn(total_timesteps=steps)
    wall_s = time.perf_counter() - start
    step = env.stats()
    rollout = sum(model.rollout_times)
    update = sum(model.update_times)
    forward = sum(forward_times)
    env_s = step.get("step_total_s", 0.0) + step.get("reset_total_s", 0.0)
    info = {
        "model_setup_s": init_s,
        "train_wall_s": wall_s,
        "actual_steps": int(model.num_timesteps),
        "rollout": describe(model.rollout_times, "ms"),
        "policy_update": describe(model.update_times, "ms"),
        "policy_forward": describe(forward_times, "ms"),
        "env": step,
        "rollout_non_env_approx_s": max(0.0, rollout - env_s),
        "rollout_non_policy_non_env_approx_s": max(
            0.0, rollout - env_s - forward
        ),
        "learn_overhead_approx_s": max(0.0, wall_s - rollout - update),
    }
    return model, info


def run_once(args, seed, index):
    phase = {}
    total_start = time.perf_counter()

    t0 = time.perf_counter()
    x, y, collect_stats = collect_transitions(
        args.collect_steps, seed=seed, delay_ms=args.synthetic_delay_ms
    )
    phase["data_collection_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    wm, world_stats = train_dynamics(
        x, y, seed=seed, epochs=args.model_epochs
    )
    phase["world_fit_and_validation_s"] = time.perf_counter() - t0

    env = StepTimer(make_real_env(args.synthetic_delay_ms))
    baseline, baseline_stats = train_timed(env, args.ppo_steps, seed=seed)
    env.close()

    surrogate_env = StepTimer(LearnedPendulumEnv(wm))
    learned, learned_stats = train_timed(
        surrogate_env, args.ppo_steps, seed=seed
    )
    surrogate_env.close()

    t0 = time.perf_counter()
    baseline_eval = evaluate_on_real(baseline, seed, args.eval_episodes)
    world_eval = evaluate_on_real(learned, seed, args.eval_episodes)
    phase["real_environment_evaluation_s"] = time.perf_counter() - t0

    return {
        "seed": seed,
        "repetition": index,
        "phases": phase,
        "data_collection": collect_stats,
        "world_model": world_stats,
        "ppo_real": baseline_stats,
        "ppo_model": learned_stats,
        "real_eval": baseline_eval,
        "model_eval": world_eval,
        "total_wall_s": time.perf_counter() - total_start,
        "cost_accounting": {
            "real_ppo_environment_steps": baseline_stats["actual_steps"],
            "model_based_real_data_collection_steps": args.collect_steps,
            "model_based_virtual_ppo_steps": learned_stats["actual_steps"],
            "model_based_real_evaluation_steps_approx": 200 * args.eval_episodes,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect-steps", type=int, default=1000)
    parser.add_argument("--model-epochs", type=int, default=10)
    parser.add_argument("--ppo-steps", type=int, default=1024)
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--synthetic-delay-ms", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--ipc-roundtrips", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("results/timing"))
    args = parser.parse_args()
    if not all([args.collect_steps >= 20, args.model_epochs >= 1,
                args.ppo_steps >= 128, args.eval_episodes >= 1,
                args.repeats >= 1, args.ipc_roundtrips >= 1,
                args.synthetic_delay_ms >= 0]):
        parser.error("Invalid counts/delay: see --help")

    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    print("[transport] measuring no-op Python/JSON/child-process overhead", flush=True)
    transfer = measure_transport(args.ipc_roundtrips)
    runs = []
    for i in range(args.repeats):
        print(f"[run {i+1}/{args.repeats}] seed={args.seed+i}", flush=True)
        runs.append(run_once(args, args.seed + i, i + 1))
    report = {
        "scope": "Pendulum-v1 toy experiment; NOT actual openMotor data.",
        "assumed_delay_ms": args.synthetic_delay_ms,
        "platform": {
            "python": platform.python_version(), "system": platform.platform(),
            "processor": platform.processor(), "torch": torch.__version__,
            "gymnasium": gym.__version__, "sb3": stable_baselines3.__version__,
        },
        "config": {**vars(args), "out": str(args.out)},
        "transfer_microbenchmark": transfer,
        "runs": runs,
        "summary": {
            "end_to_end_s": describe([r["total_wall_s"] for r in runs], "s"),
            "direct_ppo_train_s": describe(
                [r["ppo_real"]["train_wall_s"] for r in runs], "s"
            ),
            "surrogate_total_train_s": describe([
                r["phases"]["data_collection_s"]
                + r["phases"]["world_fit_and_validation_s"]
                + r["ppo_model"]["train_wall_s"]
                for r in runs
            ], "s"),
        },
    }
    dest = args.out / "timing_report.json"
    dest.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Saved: {dest}")


if __name__ == "__main__":
    main()
