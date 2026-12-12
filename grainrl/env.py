"""Gymnasium environment: edit a grain design step by step to match a target thrust curve.

Episode: a target is chosen and kept to the end. The design starts at a common initial
point (the centre of the design space). Each step changes ONE design variable by +/- step
(or does nothing); at most `max_edits` edits. The initial design counts as candidate 0.

Reward: improvement of the running best max_error and the running best MAE, each divided by
its value at the initial design, averaged (weights 1 - mae_weight and mae_weight, default 0.5 each). Nothing is paid for recovering an old record and
nothing is subtracted when a metric gets worse. Invalid designs are rejected (design stays
where it was, reward 0) and counted.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .curves import resample, normalize
from .evaluation import Candidate, Evaluator, rank_key
from .grain_rules import BatesSpace
from .targets import Target, TargetSampler


@dataclass
class EnvConfig:
    max_edits: int = 40
    steps: tuple = (0.1, 0.025)
    obs_points: int = 64
    stop_on_success: bool = True
    success_bonus: float = 0.0
    multi_step: float = 0.0      # 0: one variable per edit; > 0: every edit moves ALL variables, each by up to this fraction
    multi_step_end: float = 0.0  # > 0 (with multi_step): the limit shrinks linearly from multi_step (first edit) to this (last edit)
    mae_weight: float = 0.5      # share of the reward paid for MAE improvement (the rest: max error)
    split: str = "train"

    def to_dict(self):
        return asdict(self)


class GrainEditEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, evaluator: Evaluator, space: BatesSpace, sampler: TargetSampler | None,
                 cfg: EnvConfig | None = None, fixed_target: Target | None = None):
        super().__init__()
        self.ev, self.space, self.sampler = evaluator, space, sampler
        self.cfg = cfg or EnvConfig()
        self.fixed_target = fixed_target
        self.P = space.n_params
        if self.cfg.multi_step > 0:
            self.action_space = spaces.Box(-1.0, 1.0, shape=(self.P,), dtype=np.float32)
        else:
            self.action_space = spaces.Discrete(space.n_actions(self.cfg.steps))
        n_obs = 2 * self.cfg.obs_points + self.P + 7
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n_obs,), dtype=np.float32)
        self.rng = np.random.default_rng()
        self.target: Target | None = None

    # ------------------------------------------------------------ helpers
    def _obs(self) -> np.ndarray:
        n = self.cfg.obs_points
        tgt = resample(self.target.x, self.target.y, n)
        cur = resample(self.cur.x, self.cur.y, n) if self.cur.valid else np.zeros(n)
        extra = [self.best_max, self.best_mae, self.cur.max_error, self.cur.mae,
                 1.0 - self.steps / self.cfg.max_edits, float(self.last_invalid), float(self.cur.passed)]
        return np.concatenate([tgt, cur, self.p, extra]).astype(np.float32)

    # Hooks: learned environments (grainrl.learned.envs) replace the simulator calls here.
    def _evaluate_initial(self) -> Candidate:
        return self.ev.evaluate(self.target, self.p)

    def _evaluate_edit(self, cand_p: np.ndarray, action) -> Candidate:
        return self.ev.evaluate(self.target, cand_p)

    def _best_cand(self) -> tuple[int, Candidate]:
        i = min(range(len(self.cands)), key=lambda k: rank_key(self.cands[k], k))
        return i, self.cands[i]

    # ------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.fixed_target is not None:
            self.target = self.fixed_target
        elif options and "target" in options:
            self.target = options["target"]
        else:
            self.target = self.sampler.sample(self.rng, self.cfg.split)
        self.p = self.space.center()
        self.steps = 0
        self.n_invalid = 0
        self.last_invalid = False
        self.cur = self._evaluate_initial()
        if not self.cur.valid:
            raise RuntimeError(f"initial design invalid: {self.cur.reason}")
        self.cands = [self.cur]
        self.cand_params = [self.p.copy()]
        self.tried_params = [self.p.copy()]       # the design each edit asked for, also when it was rejected
        self.init_max, self.init_mae = self.cur.max_error, self.cur.mae
        self.best_max, self.best_mae = self.cur.max_error, self.cur.mae
        self.trace = [self._best_cand()[1].max_error]
        self.first_pass = 0 if self.cur.passed else None
        self.initial_passed = self.cur.passed
        return self._obs(), {}

    def step(self, action):
        if self.cfg.multi_step > 0:
            limit = self.cfg.multi_step
            if self.cfg.multi_step_end > 0:
                frac = self.steps / max(self.cfg.max_edits - 1, 1)
                limit += (self.cfg.multi_step_end - limit) * frac
            delta = np.clip(np.asarray(action, dtype=float).reshape(self.P), -1.0, 1.0) * limit
            cand_p = np.clip(self.p + delta, 0.0, 1.0)
        else:
            action = int(action)
            cand_p = self.space.apply_action(self.p, action, self.cfg.steps)
        self.steps += 1
        cand = self._evaluate_edit(cand_p, action)
        reward = 0.0
        if cand.valid:
            self.p, self.cur, self.last_invalid = cand_p, cand, False
            d_max = max(0.0, self.best_max - cand.max_error)
            d_mae = max(0.0, self.best_mae - cand.mae)
            w = self.cfg.mae_weight
            reward = ((1.0 - w) * d_max / max(self.init_max, self.ev.max_tol)
                      + w * d_mae / max(self.init_mae, self.ev.mae_tol))
            self.best_max = min(self.best_max, cand.max_error)
            self.best_mae = min(self.best_mae, cand.mae)
            if cand.passed and self.first_pass is None:
                self.first_pass = self.steps
                reward += self.cfg.success_bonus
        else:
            self.last_invalid = True
            self.n_invalid += 1
        self.cands.append(cand)
        self.cand_params.append(cand_p if cand.valid else self.p.copy())
        self.tried_params.append(np.array(cand_p, dtype=float))
        self.trace.append(self._best_cand()[1].max_error)
        terminated = bool(self.cfg.stop_on_success and self.cur.passed)
        truncated = (not terminated) and self.steps >= self.cfg.max_edits
        info = {}
        if terminated or truncated:
            info["episode_summary"] = self.summary()
        return self._obs(), float(reward), terminated, truncated, info

    def summary(self) -> dict:
        i, best = self._best_cand()
        out = self._summary_numbers(i, best)
        # For the episode logs: the target and the thrust curve of the returned design, so the
        # design and its simulated result can be looked at after training (scripts/show_episodes.py).
        out["target_y"] = [round(float(v), 4) for v in resample(self.target.x, self.target.y, 101)]
        res = self.ev.cached(self.cand_params[i]) if hasattr(self.ev, "cached") else None
        if res is not None and res.valid:
            out["best_thrust"] = {"t": [round(float(v), 4) for v in res.t], "f": [round(float(v), 2) for v in res.f]}
        # The whole episode, edit by edit (entry 0 = start design): what was tried, whether it was a valid
        # design, and its errors. `edit_curves` holds each tried design's normalised thrust curve.
        out["edits"] = [{"params": [round(float(v), 4) for v in q], "valid": bool(c.valid),
                         "max_error": round(float(c.max_error), 5) if c.valid else None,
                         "mae": round(float(c.mae), 5) if c.valid else None}
                        for q, c in zip(self.tried_params, self.cands)]
        curves = []
        for q, c in zip(self.tried_params, self.cands):
            res = self.ev.cached(q) if (c.valid and hasattr(self.ev, "cached")) else None
            if res is not None and res.valid:
                x, y = normalize(res.t, res.f)
                curves.append([round(float(v), 4) for v in resample(x, y, 101)])
            else:
                curves.append(None)
        out["edit_curves"] = curves
        return out

    def _summary_numbers(self, i: int, best: Candidate) -> dict:
        return {
            "target_id": self.target.tid, "level": self.target.level, "steps": self.steps,
            "initial_max_error": self.init_max, "initial_mae": self.init_mae,
            "initial_passed": bool(self.initial_passed),
            "final_max_error": best.max_error, "final_mae": best.mae, "final_passed": bool(best.passed),
            "official_max_error": best.raw_max_error, "official_mae": best.raw_mae,
            "official_passed": bool(best.raw_passed),
            "best_candidate_index": i, "best_params": [float(v) for v in self.cand_params[i]], "first_pass_step": self.first_pass,
            "best_max_error_seen": self.best_max, "best_mae_seen": self.best_mae,
            "n_invalid": self.n_invalid, "trace_best_max_error": [float(v) for v in self.trace],
        }
