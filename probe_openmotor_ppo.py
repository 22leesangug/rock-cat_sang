"""Measure an actual openMotor call inside a Gymnasium/PPO training loop.

IMPORTANT: This is a timing probe, NOT a rocket design agent. Action is ignored.
Every step repeats the exact same upstream regression fixture. The reward is a
constant success flag; learning/convergence or optimization cannot be inferred.

Example:
  python probe_openmotor_ppo.py --source-root vendor/openMotor \
    --fixture vendor/openMotor/test/data/regression/simple/motor.ric \
    --steps 128 --output results/openmotor_ppo_probe.json
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from benchmark_openmotor_fixed import get_engine, load_upstream_fixture, simulate_fixed, summary
from benchmark_training import train_timed
from world_model_poc import StepTimer


class FixedFixtureMotorEnv(gym.Env):
    """A simulation-throughput test with deliberately NO control of motor settings."""

    metadata = {"render_modes": []}

    def __init__(self, motor_cls, data, episode_steps=8):
        super().__init__()
        self.motor_cls = motor_cls
        self.data = data
        self.episode_steps = episode_steps
        self.episode_t = 0
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(3,), dtype=np.float32
        )
        self.calls = 0
        self.phase_samples = {
            "input_copy_s": [],
            "object_build_s": [],
            "simulation_s": [],
            "result_extract_s": [],
            "total_s": [],
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode_t = 0
        return np.zeros(3, dtype=np.float32), {}

    def step(self, action):
        # Action is intentionally unused: this is strictly timing instrumentation.
        result, stages = simulate_fixed(self.motor_cls, self.data)
        for key, val in stages.items():
            self.phase_samples[key].append(val)
        self.calls += 1
        self.episode_t += 1
        num_samples = len(result["channels"]["time"])
        obs = np.array(
            [1.0, float(result["success"]), min(1.0, num_samples / 10000.0)],
            dtype=np.float32,
        )
        terminated = False
        truncated = self.episode_t >= self.episode_steps
        reward = 1.0 if result["success"] else 0.0
        return obs, reward, terminated, truncated, {"fixed_input": True}

    def measured_phases(self):
        return {
            key.removesuffix("_s"): summary(values)
            for key, values in self.phase_samples.items()
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("results/openmotor_ppo_probe.json")
    )
    args = parser.parse_args()
    if args.steps < 128:
        parser.error("--steps must be >=128 (one PPO rollout)")
    if not args.fixture.resolve().is_relative_to(args.source_root.resolve()):
        parser.error("--fixture must be within the local openMotor checkout")

    torch.set_num_threads(1)
    start = time.perf_counter()
    motor_cls, import_s = get_engine(args.source_root)
    data = load_upstream_fixture(args.fixture)
    native_env = FixedFixtureMotorEnv(motor_cls, data)
    wrapped_env = StepTimer(native_env)
    model, training = train_timed(wrapped_env, steps=args.steps, seed=args.seed)
    elapsed = time.perf_counter() - start
    out = {
        "scope": (
            "Actual openMotor fixed-fixture simulation in each PPO step; "
            "agent action does not affect physics; NOT training success."
        ),
        "source": str(args.source_root),
        "fixture": str(args.fixture),
        "platform": platform.platform(),
        "steps_requested": args.steps,
        "simulation_calls": native_env.calls,
        "import_s": import_s,
        "gym_ppo_training": training,
        "openmotor_phases": native_env.measured_phases(),
        "total_wall_s": elapsed,
    }
    wrapped_env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
