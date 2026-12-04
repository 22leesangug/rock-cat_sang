"""Timing instrumentation for Gymnasium environments and PPO."""
import time

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO


class StepTimer(gym.Wrapper):
    """Separately collect durations spent in env.step and env.reset."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.step_samples: list[float] = []
        self.reset_samples: list[float] = []

    def step(self, action):
        start = time.perf_counter()
        result = self.env.step(action)
        self.step_samples.append(time.perf_counter() - start)
        return result

    def reset(self, **kwargs):
        start = time.perf_counter()
        result = self.env.reset(**kwargs)
        self.reset_samples.append(time.perf_counter() - start)
        return result

    def stats(self) -> dict:
        arr = np.asarray(self.step_samples, dtype=np.float64)
        if len(arr) == 0:
            return {"steps": 0}
        return {
            "steps": int(len(arr)),
            "step_mean_ms": float(1000 * np.mean(arr)),
            "step_p50_ms": float(1000 * np.percentile(arr, 50)),
            "step_p95_ms": float(1000 * np.percentile(arr, 95)),
            "step_max_ms": float(1000 * np.max(arr)),
            "step_total_s": float(np.sum(arr)),
            "reset_total_s": float(np.sum(self.reset_samples)),
        }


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
