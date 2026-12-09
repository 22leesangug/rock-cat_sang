"""Run a policy (or random actions) for one episode on a given target."""
from __future__ import annotations

import numpy as np


def run_episode(env, target, policy=None, rng=None, deterministic: bool = True) -> dict:
    """policy: object with .predict(obs, deterministic=...) (stable-baselines3), or None for random."""
    rng = rng or np.random.default_rng(0)
    obs, _ = env.reset(options={"target": target})
    done, info = False, {}
    while not done:
        if policy is None:
            action = (int(rng.integers(env.action_space.n)) if hasattr(env.action_space, "n")
                      else rng.uniform(-1.0, 1.0, env.action_space.shape))
        else:
            action, _ = policy.predict(obs, deterministic=deterministic)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return info["episode_summary"]


def validation_score(model, env, targets_by_level: dict) -> dict:
    """Mean final errors of the deterministic policy on fixed validation targets."""
    rows = [run_episode(env, t, model) for ts in targets_by_level.values() for t in ts]
    return {
        "max_error": float(np.mean([r["final_max_error"] for r in rows])),
        "mae": float(np.mean([r["final_mae"] for r in rows])),
        "pass_rate": float(np.mean([r["final_passed"] for r in rows])),
        "n": len(rows),
        "rows": rows,
    }
