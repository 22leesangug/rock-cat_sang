"""Build simulator / evaluator / environment from plain, picklable settings (needed for
subprocess workers on Windows, which start fresh interpreters)."""
from __future__ import annotations

from .evaluation import Evaluator, FakeSim
from .grain_rules import BatesSpace, SpaceBase, make_space


def build_space(cfg: dict) -> SpaceBase:
    return make_space(cfg.get("family", "bates"), cfg.get("n_grains"))


def build_sim(cfg: dict, space: SpaceBase):
    if cfg.get("sim", "openmotor") == "fake":
        if not isinstance(space, BatesSpace):
            raise ValueError("the analytic fake simulator exists only for the BATES family")
        return FakeSim(space)
    from .om_sim import OpenMotorSim
    return OpenMotorSim(cfg["source_root"], cfg["fixture"], space, map_dim=cfg.get("map_dim"))


def build_evaluator(cfg: dict) -> tuple[Evaluator, BatesSpace]:
    space = build_space(cfg)
    return Evaluator(build_sim(cfg, space), blur=float(cfg.get("blur", 0.0))), space


def build_sampler(cfg: dict, space):
    """Target sampler for the run's library, with the guard against a library built for another design space."""
    from .targets import TargetSampler
    sampler = TargetSampler(cfg["library"], tuple(cfg.get("level_weights", (0.5, 0.3, 0.2))),
                            seed=int(cfg.get("split_seed", 0)))
    lib_family = str(sampler.meta.get("space", {}).get("family", space.family)).lower().split()[0]  # "BATES stack" (old) -> "bates"
    if sampler.params.shape[1] != space.n_params or lib_family != space.family:
        raise ValueError(f"target library {cfg['library']} was built for another design space "
                         f"({lib_family}, {sampler.params.shape[1]} variables); "
                         f"this run uses {space.family} with {space.n_params}")
    return sampler


def make_env(cfg: dict, rank: int = 0, split: str = "train", fixed_target=None, seed_offset: int = 0):
    from .env import EnvConfig, GrainEditEnv
    ev, space = build_evaluator(cfg)
    sampler = build_sampler(cfg, space)
    ecfg = EnvConfig(**{**cfg.get("env", {}), "split": split})
    env = GrainEditEnv(ev, space, sampler, ecfg, fixed_target=fixed_target)
    env.reset(seed=int(cfg.get("seed", 0)) * 1000 + rank + seed_offset)
    return env
