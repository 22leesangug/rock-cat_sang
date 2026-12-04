"""Environments that use a learned model instead of the simulator.

SurrogateEvaluator   drop-in for Evaluator: curve = surrogate(design)
WorldModelEnv        GrainEditEnv whose curve after each edit comes from the world model, starting from the
                     recorded curve of the common start design; prediction errors compound over the episode
Both reject designs that break the design-space rules (as the real pipeline does) but cannot know about
simulator failures. If a real evaluator is attached, every finished episode re-evaluates its best design with
the real simulator and records the model-vs-real gap in the episode summary (`real_check_*`).
The policy is always validated and finally evaluated on the real simulator, never on these environments.
"""
from __future__ import annotations

import numpy as np

from ..env import EnvConfig, GrainEditEnv
from ..evaluation import Candidate, score_curve
from ..curves import MAE_TOL, MAX_ERROR_TOL
from .models import is_worldmodel, load_model


def _rules_ok(space, p) -> bool:
    return not space.violations(p)


class SurrogateEvaluator:
    """Same interface as Evaluator.evaluate; `real_runs` stays 0 because no simulator is called."""

    def __init__(self, surrogate, space, max_tol=MAX_ERROR_TOL, mae_tol=MAE_TOL, blur: float = 0.0):
        self.model, self.space, self.max_tol, self.mae_tol, self.blur = surrogate, space, max_tol, mae_tol, blur
        self.requests = 0
        self.real_runs = 0
        self.grid = surrogate.grid

    def evaluate(self, target, p) -> Candidate:
        self.requests += 1
        why = self.space.violations(p)
        if why:
            return Candidate(False, reason="pre-rule: " + why[0])
        c = self.model.predict(np.asarray(p, dtype=float)[None])[0]
        return score_curve(target, self.grid, c, self.max_tol, self.mae_tol, self.blur)


class SurrogateEnv(GrainEditEnv):
    """GrainEditEnv scored by the surrogate (the base class already goes through `self.ev.evaluate`)."""

    def __init__(self, *a, real_ev=None, **k):
        super().__init__(*a, **k)
        self.real_ev = real_ev

    def summary(self) -> dict:
        s = super().summary()
        return add_real_check(s, self.real_ev, self.target, self.cand_params, s["best_candidate_index"])


def add_real_check(s: dict, real_ev, target, cand_params, idx) -> dict:
    if real_ev is None:
        return s
    c = real_ev.evaluate(target, cand_params[idx])
    s["real_check_valid"] = bool(c.valid)
    s["real_check_max_error"] = float(c.raw_max_error) if c.valid else float("nan")
    s["real_check_mae"] = float(c.raw_mae) if c.valid else float("nan")
    s["real_check_passed"] = bool(c.raw_passed) if c.valid else False
    s["model_official_max_error"] = s["official_max_error"]
    s["model_official_mae"] = s["official_mae"]
    return s


class WorldModelEnv(GrainEditEnv):
    def __init__(self, wm, start_curve, *a, real_ev=None, **k):
        super().__init__(*a, **k)
        self.wm, self.start_curve, self.real_ev = wm, np.asarray(start_curve, dtype=float), real_ev
        self.grid = wm.grid
        self.curve = self.start_curve.copy()      # model state: predicted, unblurred, normalised

    def _score(self, curve) -> Candidate:
        ev = self.ev
        return score_curve(self.target, self.grid, curve, ev.max_tol, ev.mae_tol, ev.blur)

    def _evaluate_initial(self) -> Candidate:
        self.curve = self.start_curve.copy()
        self.ev.requests += 1
        return self._score(self.curve)

    def _evaluate_edit(self, cand_p, action) -> Candidate:
        self.ev.requests += 1
        why = self.space.violations(cand_p)
        if why:
            return Candidate(False, reason="pre-rule: " + why[0])
        if int(action) == 0 or np.array_equal(cand_p, self.p):
            self._pending = self.curve                      # nothing changed: same curve, no model error added
        else:
            self._pending = self.wm.predict_next(cand_p[None], self.curve[None], np.array([int(action)]))[0]
        return self._score(self._pending)

    def step(self, action):
        out = super().step(action)
        # super().step accepted the edit iff the last candidate was valid
        if not self.last_invalid:
            self.curve = self._pending
        return out

    def summary(self) -> dict:
        s = super().summary()
        return add_real_check(s, self.real_ev, self.target, self.cand_params, s["best_candidate_index"])


class _ModelEvaluator:
    """Carries the tolerances/blur/counters the base env reads from `self.ev` for the world model env."""

    def __init__(self, max_tol, mae_tol, blur):
        self.max_tol, self.mae_tol, self.blur = max_tol, mae_tol, blur
        self.requests = 0
        self.real_runs = 0


def load_checked(path, space, kind: str, cfg: dict):
    """Load a model and refuse one trained for another design space or edit set."""
    model = load_model(path)
    prov = model.provenance
    if (kind == "worldmodel") != is_worldmodel(model):
        raise ValueError(f"{path} is a {prov['kind']}, expected a {kind}")
    problems = []
    if model.D != space.n_params:
        problems.append(f"model has {model.D} design variables, this run {space.n_params}")
    if prov.get("family", space.family) != space.family:
        problems.append(f"model family {prov.get('family')} vs {space.family}")
    if prov.get("rules_version", space.rules_version) != space.rules_version:
        problems.append(f"rules version {prov.get('rules_version')} vs {space.rules_version}")
    if kind == "worldmodel":
        steps = tuple(cfg.get("env", {}).get("steps", (0.1, 0.025)))
        if model.n_actions != space.n_actions(steps):
            problems.append(f"model has {model.n_actions} actions, this run {space.n_actions(steps)}")
        if tuple(prov.get("steps", steps)) != steps:
            problems.append(f"model trained with edit steps {prov.get('steps')} vs {steps}")
    if problems:
        raise ValueError(f"model {path} does not fit this run: " + "; ".join(problems))
    return model


def make_learned_env(cfg: dict, rank: int = 0, split: str = "train"):
    """Training environment backed by the model named in cfg['model_path'] (cfg['train_env'])."""
    from ..factory import build_evaluator, build_sampler, build_space
    kind = cfg["train_env"]
    space = build_space(cfg)
    sampler = build_sampler(cfg, space)
    ecfg = EnvConfig(**{**cfg.get("env", {}), "split": split})
    model = load_checked(cfg["model_path"], space, kind, cfg)
    real_ev = None
    if cfg.get("real_check", True):
        real_ev, _ = build_evaluator(cfg)
    blur = float(cfg.get("blur", 0.0))
    if kind == "surrogate":
        env = SurrogateEnv(SurrogateEvaluator(model, space, blur=blur), space, sampler, ecfg, real_ev=real_ev)
    else:
        start = model.provenance.get("center_curve")
        if start is None:
            raise ValueError(f"{cfg['model_path']}/meta.json has no center_curve (retrain the world model)")
        env = WorldModelEnv(model, start, _ModelEvaluator(MAX_ERROR_TOL, MAE_TOL, blur), space, sampler, ecfg,
                            real_ev=real_ev)
    env.reset(seed=int(cfg.get("seed", 0)) * 1000 + rank)
    return env
