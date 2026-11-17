"""World-model proof of concept using Gymnasium Pendulum (not a rocket model).

Pipeline:
  random environment transitions -> learned one-step dynamics/reward model
  -> PPO in learned environment -> evaluation in the original environment.

Run: python world_model_poc.py --collect-steps 2000 --ppo-steps 1024
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from torch import nn


OBS_DIM = 3
ACT_DIM = 1
MAX_EPISODE_STEPS = 200


def make_real_env(delay_ms: float = 0.0) -> gym.Env:
    env = gym.make("Pendulum-v1")
    if delay_ms > 0:
        env = ArtificialDelay(env, delay_ms)
    return env


class ArtificialDelay(gym.Wrapper):
    """Optional simulated latency; NOT a measurement of a real simulator."""

    def __init__(self, env: gym.Env, delay_ms: float):
        super().__init__(env)
        self.delay_ms = delay_ms

    def step(self, action):
        time.sleep(self.delay_ms / 1000.0)
        return self.env.step(action)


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


def collect_transitions(steps: int, seed: int, delay_ms: float = 0.0):
    """Create a train/test data set using *only* standard Pendulum."""
    rng = np.random.default_rng(seed)
    env = StepTimer(make_real_env(delay_ms))
    x = np.empty((steps, OBS_DIM + ACT_DIM), dtype=np.float32)
    y = np.empty((steps, OBS_DIM + 1), dtype=np.float32)
    obs, _ = env.reset(seed=seed)
    start = time.perf_counter()
    for i in range(steps):
        action = np.asarray([rng.uniform(-2.0, 2.0)], dtype=np.float32)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        x[i] = np.concatenate([obs, action])
        y[i] = np.concatenate([next_obs - obs, [reward]])
        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()
    total_s = time.perf_counter() - start
    stats = env.stats()
    stats["collection_wall_s"] = total_s
    env.close()
    return x, y, stats


class DynamicsModel(nn.Module):
    """Predict (next_observation - observation, reward) from (observation, action)."""

    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM + ACT_DIM, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, OBS_DIM + 1),
        )
        self.register_buffer("x_mean", torch.zeros(OBS_DIM + ACT_DIM))
        self.register_buffer("x_std", torch.ones(OBS_DIM + ACT_DIM))
        self.register_buffer("y_mean", torch.zeros(OBS_DIM + 1))
        self.register_buffer("y_std", torch.ones(OBS_DIM + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = (x - self.x_mean) / self.x_std
        return self.net(norm_x) * self.y_std + self.y_mean


def train_dynamics(
    x: np.ndarray, y: np.ndarray, seed: int, epochs: int = 30
):
    if len(x) < 20:
        raise ValueError("At least 20 transitions are required")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    order = rng.permutation(len(x))
    cut = max(1, int(len(x) * 0.8))
    train_idx, test_idx = order[:cut], order[cut:]
    if len(test_idx) == 0:
        raise ValueError("No test transitions")
    x_train, y_train = x[train_idx], y[train_idx]
    model = DynamicsModel()
    model.x_mean.copy_(torch.from_numpy(np.mean(x_train, axis=0)))
    model.x_std.copy_(torch.from_numpy(np.std(x_train, axis=0)).clamp_min(1e-5))
    model.y_mean.copy_(torch.from_numpy(np.mean(y_train, axis=0)))
    model.y_std.copy_(torch.from_numpy(np.std(y_train, axis=0)).clamp_min(1e-5))
    xt, yt = torch.from_numpy(x_train), torch.from_numpy(y_train)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    start = time.perf_counter()
    model.train()
    for _ in range(epochs):
        indices = rng.permutation(len(x_train))
        for j in range(0, len(indices), 256):
            ii = indices[j : j + 256]
            pred = model(xt[ii])
            norm_loss = torch.mean(((pred - yt[ii]) / model.y_std) ** 2)
            optimiser.zero_grad()
            norm_loss.backward()
            optimiser.step()
    training_s = time.perf_counter() - start
    model.eval()
    with torch.no_grad():
        prediction = model(torch.from_numpy(x[test_idx])).cpu().numpy()
    mae = np.mean(np.abs(prediction - y[test_idx]), axis=0)
    mse = np.mean((prediction - y[test_idx]) ** 2, axis=0)
    result = {
        "training_wall_s": training_s,
        "test_count": int(len(test_idx)),
        "delta_observation_mae": [float(v) for v in mae[:OBS_DIM]],
        "reward_mae": float(mae[-1]),
        "reward_mse": float(mse[-1]),
    }
    return model, result


class LearnedPendulumEnv(gym.Env):
    """Simplified learned model: no physical simulator called during step()."""

    metadata = {"render_modes": []}

    def __init__(self, model: DynamicsModel, max_steps: int = MAX_EPISODE_STEPS):
        super().__init__()
        self.model = model.eval()
        self.max_steps = max_steps
        self.observation_space = gym.spaces.Box(
            low=np.array([-1.0, -1.0, -8.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 8.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Box(
            low=np.array([-2.0], dtype=np.float32),
            high=np.array([2.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.state = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self.t = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        theta = self.np_random.uniform(-math.pi, math.pi)
        omega = self.np_random.uniform(-1.0, 1.0)
        self.state = np.array(
            [math.cos(theta), math.sin(theta), omega], dtype=np.float32
        )
        self.t = 0
        return self.state.copy(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32).reshape(1), -2.0, 2.0)
        x = torch.from_numpy(np.concatenate([self.state, action]))
        with torch.no_grad():
            output = self.model(x).numpy()
        next_state = self.state + output[:OBS_DIM]
        next_state[2] = np.clip(next_state[2], -8.0, 8.0)
        norm = float(np.linalg.norm(next_state[:2]))
        if not np.isfinite(norm) or norm < 1e-7:
            next_state[:2] = [1.0, 0.0]
        else:
            next_state[:2] /= norm
        next_state = np.nan_to_num(next_state, nan=0, posinf=8, neginf=-8)
        reward = float(np.clip(np.nan_to_num(output[-1], nan=-16), -16.0, 0.0))
        self.state = next_state.astype(np.float32)
        self.t += 1
        return self.state.copy(), reward, False, self.t >= self.max_steps, {}


def train_ppo(env: StepTimer, timesteps: int, seed: int):
    model = PPO(
        "MlpPolicy",
        env,
        seed=seed,
        device="cpu",
        verbose=0,
        n_steps=128,
        batch_size=64,
        n_epochs=2,
        policy_kwargs={"net_arch": [32, 32]},
    )
    start = time.perf_counter()
    model.learn(total_timesteps=timesteps)
    elapsed = time.perf_counter() - start
    stats = env.stats()
    stats["ppo_train_wall_s"] = elapsed
    stats["non_env_wall_s_approx"] = max(
        0.0, elapsed - stats.get("step_total_s", 0) - stats.get("reset_total_s", 0)
    )
    return model, stats


def evaluate_on_real(model: PPO, seed: int, episodes: int):
    env = make_real_env()
    returns = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i + 10000)
        total = 0.0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            if terminated or truncated:
                break
        returns.append(float(total))
    env.close()
    return {
        "mean_episode_return": float(np.mean(returns)),
        "std_episode_return": float(np.std(returns)),
        "returns": returns,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect-steps", type=int, default=2000)
    parser.add_argument("--model-epochs", type=int, default=25)
    parser.add_argument("--ppo-steps", type=int, default=1024)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--synthetic-delay-ms", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.collect_steps < 20 or args.ppo_steps < 128 or args.eval_episodes < 1:
        parser.error("collect-steps>=20, ppo-steps>=128, eval-episodes>=1 required")
    if args.synthetic_delay_ms < 0:
        parser.error("synthetic-delay-ms must be nonnegative")

    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    total_start = time.perf_counter()

    print("[1/4] Collecting real Pendulum transitions")
    x, y, collect_stats = collect_transitions(
        args.collect_steps, args.seed, args.synthetic_delay_ms
    )
    np.savez_compressed(args.out / "transitions.npz", x=x, y=y)

    print("[2/4] Training and validating one-step world model")
    world_model, world_stats = train_dynamics(
        x, y, args.seed, epochs=args.model_epochs
    )
    torch.save(world_model.state_dict(), args.out / "world_model.pt")

    print("[3/4] Training PPO on real Pendulum")
    real_env = StepTimer(make_real_env(args.synthetic_delay_ms))
    baseline, baseline_stats = train_ppo(real_env, args.ppo_steps, args.seed)
    baseline.save(str(args.out / "ppo_real"))
    real_env.close()

    print("[4/4] Training PPO inside learned world, then evaluating both on real Pendulum")
    dreamed_env = StepTimer(LearnedPendulumEnv(world_model))
    dreamed, dreamed_stats = train_ppo(dreamed_env, args.ppo_steps, args.seed)
    dreamed.save(str(args.out / "ppo_world"))
    dreamed_env.close()

    result = {
        "note": "Toy Pendulum only; does not predict or optimize rocket physics.",
        "arguments": vars(args) | {"out": str(args.out)},
        "collect": collect_stats,
        "world_model": world_stats,
        "ppo_real_training": baseline_stats,
        "ppo_world_training": dreamed_stats,
        "ppo_real_eval_on_real": evaluate_on_real(
            baseline, args.seed, args.eval_episodes
        ),
        "ppo_world_eval_on_real": evaluate_on_real(
            dreamed, args.seed, args.eval_episodes
        ),
        "total_wall_s": time.perf_counter() - total_start,
    }
    (args.out / "benchmark.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Saved benchmark to: {args.out / 'benchmark.json'}")


if __name__ == "__main__":
    main()
