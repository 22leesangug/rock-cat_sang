"""Train a PPO policy that edits a BATES-stack design toward target thrust curves.

    python scripts/train_ppo.py --source-root vendor/openMotor ^
        --fixture vendor/openMotor/test/data/regression/simple/motor.ric ^
        --library results/targets_l1.npz --n-envs 12 --total-steps 300000

Every real openMotor call happens inside the environment workers. Results go to a new
directory results/ppo-<timestamp>-s<seed>/ (config.json, train_log.csv, val_log.csv,
best.zip = best validation checkpoint, last.zip = final model).
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grainrl import GENERATOR_VERSION  # noqa: E402
from grainrl.factory import build_space, make_env  # noqa: E402
from grainrl.rollout import validation_score  # noqa: E402
from grainrl.targets import LEVELS  # noqa: E402


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=Path(__file__).resolve().parents[1]).strip()
    except Exception:
        return "unknown"


def make_train_env(cfg: dict, rank: int):
    """Training environment with SB3's Monitor (adds ep_rew_mean to the console log)."""
    from stable_baselines3.common.monitor import Monitor
    if cfg.get("train_env", "real") != "real":
        from grainrl.learned.envs import make_learned_env
        return Monitor(make_learned_env(cfg, rank, "train"))
    return Monitor(make_env(cfg, rank, "train"))


EPISODE_KEYS = ("target_id", "level", "steps", "initial_max_error", "final_max_error", "final_mae", "final_passed",
                "n_invalid", "best_candidate_index", "best_params", "best_thrust", "target_y", "edits")


def episode_record(summary: dict, timesteps: int, curves: bool = False) -> dict:
    """What is kept per episode in episodes.jsonl / val_episodes.jsonl (see scripts/show_episodes.py).

    `edits` is the episode edit by edit (tried design, valid or not, errors). The thrust curve of every
    edit (`edit_curves`) is kept only for validation episodes, to keep the training log small."""
    keys = EPISODE_KEYS + (("edit_curves",) if curves else ())
    return {"timesteps": int(timesteps), **{k: summary[k] for k in keys if k in summary}}


def build_config(a) -> dict:
    return {
        "source_root": a.source_root, "fixture": a.fixture, "library": a.library, "sim": a.sim,
        "train_env": a.train_env, "model_path": a.model, "family": a.family, "n_grains": a.n_grains, "map_dim": a.map_dim, "blur": a.blur, "seed": a.seed, "split_seed": a.split_seed,
        "level_weights": [float(w) for w in a.level_weights.split(",")], "ent_coef": a.ent_coef,
        "env": {"max_edits": a.max_edits, "steps": [float(s) for s in a.steps.split(",")],
                "stop_on_success": True, "multi_step": a.multi_step, "multi_step_end": a.multi_step_end, "success_bonus": a.success_bonus, "mae_weight": a.mae_weight},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-root", default="")
    ap.add_argument("--fixture", default="")
    ap.add_argument("--library", required=True)
    ap.add_argument("--sim", choices=["openmotor", "fake"], default="openmotor")
    ap.add_argument("--family", choices=["bates", "bates_var", "finocyl", "mixed"], default="bates")
    ap.add_argument("--n-grains", type=int, default=None, help="default: 4 (bates) / 6 slots (bates_var) / 2 (finocyl)")
    ap.add_argument("--map-dim", type=int, default=None, help="override openMotor mapDim (FMM grains only)")
    ap.add_argument("--train-env", choices=["real", "surrogate", "worldmodel"], default="real",
                    help="where the policy practises; validation and evaluation are always on the real simulator")
    ap.add_argument("--model", default=None, help="trained surrogate / world-model folder (for --train-env != real)")
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--total-steps", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0, help="fixes the train/val/test target split")
    ap.add_argument("--max-edits", type=int, default=40)
    ap.add_argument("--steps", default="0.1,0.025", help="edit sizes (fraction of the variable range)")
    ap.add_argument("--blur", type=float, default=0.0, help="Gaussian blur (progress units); 0 = official metric")
    ap.add_argument("--level-weights", default="0.5,0.3,0.2", help="L1,L2,L3 sampling weights in training")
    ap.add_argument("--multi-step", type=float, default=0.0,
                    help="> 0: each edit moves all variables, each by up to this fraction of its range (--steps is then unused)")
    ap.add_argument("--multi-step-end", type=float, default=0.0,
                    help="> 0: the --multi-step limit shrinks linearly to this value by the last edit")
    ap.add_argument("--ent-coef", type=float, default=0.01, help="PPO entropy coefficient (exploration)")
    ap.add_argument("--success-bonus", type=float, default=0.0)
    ap.add_argument("--mae-weight", type=float, default=0.5,
                    help="share of the reward paid for MAE improvement; the rest is paid for max-error improvement")
    ap.add_argument("--eval-every", type=int, default=20_000)
    ap.add_argument("--n-val", type=int, default=16, help="validation targets per level")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv

    cfg = build_config(a)
    if a.train_env != "real" and not a.model:
        raise SystemExit("--train-env surrogate|worldmodel needs --model <folder>")
    run_dir = Path(a.out_dir) / f"ppo-{time.strftime('%Y%m%d-%H%M%S')}-s{a.seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(json.dumps(
        {"run_id": uuid.uuid4().hex, "config": cfg, "git_commit": git_commit(), "generator_version": GENERATOR_VERSION,
         "rules_version": build_space(cfg).rules_version, "args": vars(a)}, indent=2), encoding="utf-8")

    val_env = make_env(cfg, rank=999, split="val")
    # validate only on the levels the policy is trained on (a level with weight 0 is switched off)
    val_targets = {lv: val_env.sampler.fixed_set("val", lv, a.n_val)
                   for lv, w in zip(LEVELS, cfg["level_weights"]) if w > 0}

    class Log(BaseCallback):
        def __init__(self):
            super().__init__()
            self.best = np.inf
            self.next_eval = a.eval_every
            self.train_f = (run_dir / "train_log.csv").open("w", newline="", encoding="utf-8")
            self.val_f = (run_dir / "val_log.csv").open("w", newline="", encoding="utf-8")
            # one JSON line per finished episode: the design the agent returned and its simulated thrust curve
            self.ep_f = (run_dir / "episodes.jsonl").open("w", encoding="utf-8")
            self.vep_f = (run_dir / "val_episodes.jsonl").open("w", encoding="utf-8")
            self.tw = csv.writer(self.train_f)
            self.vw = csv.writer(self.val_f)
            self.tw.writerow(["timesteps", "level", "initial_max_error", "final_max_error", "final_mae",
                              "final_passed", "n_invalid", "real_check_max_error", "real_check_mae"])
            self.vw.writerow(["timesteps", "max_error", "mae", "pass_rate", "score"])

        def _on_step(self) -> bool:
            for info in self.locals.get("infos", []):
                s = info.get("episode_summary")
                if s:
                    self.tw.writerow([self.num_timesteps, s["level"], s["initial_max_error"],
                                      s["final_max_error"], s["final_mae"], int(s["final_passed"]), s["n_invalid"],
                                      s.get("real_check_max_error", float("nan")), s.get("real_check_mae", float("nan"))])
                    self.ep_f.write(json.dumps(episode_record(s, self.num_timesteps)) + "\n")
            if self.num_timesteps >= self.next_eval:
                self.next_eval += a.eval_every
                self.validate()
            return True

        def validate(self):
            v = validation_score(self.model, val_env, val_targets)
            score = v["max_error"] + v["mae"]
            self.vw.writerow([self.num_timesteps, v["max_error"], v["mae"], v["pass_rate"], score])
            for row in v["rows"]:
                self.vep_f.write(json.dumps(episode_record(row, self.num_timesteps, curves=True)) + "\n")
            for f in (self.val_f, self.train_f, self.ep_f, self.vep_f):
                f.flush()
            print(f"[val @ {self.num_timesteps}] max_error {v['max_error']:.3f} mae {v['mae']:.3f} "
                  f"pass {v['pass_rate']:.2f}  ({(time.time() - t_start) / 60:.1f} min elapsed)", flush=True)
            if score < self.best:
                self.best = score
                self.model.save(run_dir / "best")

        def _on_training_end(self):
            self.validate()
            for f in (self.train_f, self.val_f, self.ep_f, self.vep_f):
                f.close()

    t_start = time.time()
    makers = [functools.partial(make_train_env, cfg, rank) for rank in range(a.n_envs)]
    if a.train_env == "real":
        vec = SubprocVecEnv(makers)
    else:                                   # learned environments are cheap: one process, models loaded once each
        from stable_baselines3.common.vec_env import DummyVecEnv
        vec = DummyVecEnv(makers)
    model = PPO("MlpPolicy", vec, n_steps=128, batch_size=256, n_epochs=6, gamma=0.99, ent_coef=a.ent_coef,
                learning_rate=3e-4, seed=a.seed, device=a.device, verbose=1,
                policy_kwargs={"net_arch": [256, 256], **({"log_std_init": -0.7} if a.multi_step > 0 else {})})
    model.learn(total_timesteps=a.total_steps, callback=Log())
    model.save(run_dir / "last")
    vec.close()
    (run_dir / "done.json").write_text(json.dumps(
        {"train_minutes": (time.time() - t_start) / 60, "total_steps": int(model.num_timesteps),
         "requested_steps": a.total_steps}), encoding="utf-8")
    print("saved to", run_dir)


if __name__ == "__main__":
    main()
