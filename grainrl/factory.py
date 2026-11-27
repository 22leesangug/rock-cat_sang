"""Build simulator / evaluator / environment from plain, picklable settings (needed for
subprocess workers on Windows, which start fresh interpreters)."""
from __future__ import annotations

from .evaluation import Evaluator, FakeSim
from .grain_rules import BatesSpace


def build_space(cfg: dict) -> BatesSpace:
    return BatesSpace(n_grains=int(cfg.get("n_grains", 4)))


def build_sim(cfg: dict, space: BatesSpace):
    if cfg.get("sim", "openmotor") == "fake":
        return FakeSim(space)
    from .om_sim import OpenMotorSim
    return OpenMotorSim(cfg["source_root"], cfg["fixture"], space)


def build_evaluator(cfg: dict) -> tuple[Evaluator, BatesSpace]:
    space = build_space(cfg)
    return Evaluator(build_sim(cfg, space), blur=float(cfg.get("blur", 0.0))), space


def make_env(cfg: dict, rank: int = 0, split: str = "train", fixed_target=None, seed_offset: int = 0):
    from .env import EnvConfig, GrainEditEnv
    from .targets import TargetSampler
    ev, space = build_evaluator(cfg)
    sampler = TargetSampler(cfg["library"], tuple(cfg.get("level_weights", (0.5, 0.3, 0.2))),
                            seed=int(cfg.get("split_seed", 0)))
    ecfg = EnvConfig(**{**cfg.get("env", {}), "split": split})
    env = GrainEditEnv(ev, space, sampler, ecfg, fixed_target=fixed_target)
    env.reset(seed=int(cfg.get("seed", 0)) * 1000 + rank + seed_offset)
    return env
