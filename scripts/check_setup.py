"""One-command readiness check for the grain RL pipeline (about 2-4 minutes).

    python scripts/check_setup.py --source-root vendor/openMotor [--family finocyl]

Stages (each prints PASS / FAIL / WARN, the run stops at the first FAIL):
  1 packages        versions of numpy, scipy, torch, gymnasium, stable-baselines3, matplotlib
  2 openMotor       one real simulation of the centre design (time, burn time, alerts), then 20 random
                    designs: how many are valid, mean time, and a rough training-time estimate
  3 targets         builds a small throw-away L1 library with the real simulator
  4 env contract    gymnasium's check_env on the real environment + one full episode
  5 mini training   PPO with 2 worker processes for ~512 steps (exercises SubprocVecEnv)
  6 evaluation      scripts/evaluate.py on 2 targets per level (policy + baselines + plots)

Nothing from this check is a result: it uses tiny budgets and a throw-away library.
"""
from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAILED = False


def report(status: str, name: str, detail: str = "") -> None:
    print(f"[{status:4}] {name}" + (f" - {detail}" if detail else ""), flush=True)


def fail(name: str, detail: str) -> None:
    global FAILED
    FAILED = True
    report("FAIL", name, detail)


def stage_packages() -> bool:
    ok = True
    need = {"numpy": None, "scipy": None, "yaml": None, "matplotlib": None,
            "gymnasium": None, "stable_baselines3": None, "torch": None}
    for mod in need:
        try:
            m = importlib.import_module(mod)
            need[mod] = getattr(m, "__version__", "?")
        except Exception as exc:                                    # noqa: BLE001
            fail("package " + mod, f"import failed ({type(exc).__name__}: {exc})")
            ok = False
    if not ok:
        return False
    report("PASS", "packages", ", ".join(f"{k} {v}" for k, v in need.items()) + f", python {sys.version.split()[0]}")
    if int(need["numpy"].split(".")[0]) >= 2:
        report("WARN", "numpy>=2", "the README pins numpy 1.24.3 for the openMotor build; "
                                   "a rebuilt extension is needed if imports of openMotor fail")
    try:
        import torch
        report("PASS", "torch device", "CUDA available" if torch.cuda.is_available() else "CPU only (fine: the policy is a small MLP)")
    except Exception:                                               # noqa: BLE001
        pass
    return True


def stage_openmotor(a):
    import numpy as np
    from grainrl.grain_rules import make_space
    from grainrl.om_sim import OpenMotorSim
    space = make_space(a.family, a.n_grains)
    try:
        sim = OpenMotorSim(Path(a.source_root), Path(a.fixture), space, map_dim=a.map_dim)
    except Exception as exc:                                        # noqa: BLE001
        fail("openMotor import", f"{type(exc).__name__}: {exc}. Build it first (README: setup.py build_ext --inplace).")
        return None
    sim.run(space.center())                                         # warm-up
    times = []
    for _ in range(5):
        r = sim.run(space.center())
        times.append(r.seconds)
    if not r.valid:
        fail("openMotor run", r.reason)
        return None
    report("PASS", "openMotor", f"{a.family}: {1000 * sum(times) / len(times):.0f} ms per simulation (centre design), "
                                f"burn {r.t[-1]:.2f} s, {len(r.t)} samples, {r.n_alerts} simulator alerts")
    rng = np.random.default_rng(0)
    runs = [sim.run(space.sample(rng)) for _ in range(20)]
    n_ok = sum(x.valid for x in runs)
    reasons = sorted({x.reason for x in runs if not x.valid})
    mean_s = sum(x.seconds for x in runs) / len(runs)
    detail = f"{n_ok}/20 random designs valid, mean {1000 * mean_s:.0f} ms" + (f"; reasons: {reasons}" if reasons else "")
    if n_ok < 16:
        report("WARN", "design validity", detail + " - too many invalid designs; send this line back")
    else:
        report("PASS", "design validity", detail)
    est_h = 300_000 * mean_s / max(1, 14) / 3600
    report("INFO", "time estimate", f"300k PPO steps on 14 workers would take roughly {est_h:.1f} h of simulation "
                                    f"(ignores cache hits and PPO updates; validation adds more)")
    return sim


def family_args(a) -> list[str]:
    out = ["--family", a.family]
    if a.n_grains:
        out += ["--n-grains", str(a.n_grains)]
    if a.map_dim:
        out += ["--map-dim", str(a.map_dim)]
    return out


def stage_targets(a, tmp: Path) -> Path:
    lib = tmp / "targets_check.npz"
    cmd = [sys.executable, str(ROOT / "scripts" / "make_targets.py"), "--source-root", a.source_root,
           "--fixture", a.fixture, "--n", "150", "--workers", "2", "--out", str(lib), *family_args(a)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0 or not lib.exists():
        fail("targets", (p.stderr or p.stdout)[-600:])
        return lib
    report("PASS", "targets", p.stdout.strip().splitlines()[-1])
    return lib


def stage_env(a, lib: Path) -> bool:
    import numpy as np
    from gymnasium.utils.env_checker import check_env
    from grainrl.factory import make_env
    cfg = {"source_root": a.source_root, "fixture": a.fixture, "library": str(lib), "family": a.family,
           "n_grains": a.n_grains, "map_dim": a.map_dim, "seed": 0, "env": {"max_edits": 10}}
    try:
        env = make_env(cfg, rank=0, split="train")
        check_env(env, skip_render_check=True)
        rng = np.random.default_rng(0)
        env.reset(seed=1)
        done, info = False, {}
        while not done:
            _, _, te, tr, info = env.step(int(rng.integers(env.action_space.n)))
            done = te or tr
    except Exception as exc:                                        # noqa: BLE001
        fail("env contract", f"{type(exc).__name__}: {exc}")
        return False
    s = info["episode_summary"]
    report("PASS", "env contract", f"check_env ok; random episode: max error {s['initial_max_error']:.2f} -> "
                                   f"{s['final_max_error']:.2f}, {s['n_invalid']} invalid candidates")
    return True


def run_script(name: str, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "scripts" / name), *args], capture_output=True, text=True)


def stage_training(a, lib: Path, tmp: Path):
    t0 = time.time()
    p = run_script("train_ppo.py", ["--source-root", a.source_root, "--fixture", a.fixture, "--library", str(lib),
                                    "--n-envs", "2", "--total-steps", "512", "--eval-every", "256",
                                    "--n-val", "2", "--max-edits", "10", "--out-dir", str(tmp),
                                    *family_args(a)])
    runs = sorted(tmp.glob("ppo-*"))
    if p.returncode != 0 or not runs or not (runs[-1] / "best.zip").exists():
        fail("mini training", (p.stderr or p.stdout)[-900:])
        return None
    report("PASS", "mini training", f"{time.time() - t0:.0f} s, files: " + ", ".join(sorted(f.name for f in runs[-1].iterdir())))
    return runs[-1]


def stage_eval(run: Path) -> bool:
    t0 = time.time()
    p = run_script("evaluate.py", ["--run-dir", str(run), "--which", "best", "--n-test", "2", "--workers", "2",
                                   "--n-examples", "2", "--reference-budget", "30"])
    out = run / "eval-best"
    needed = ["summary.json", "per_target.csv", "improvement_traces.png", "examples.png"]
    if p.returncode != 0 or any(not (out / f).exists() for f in needed):
        fail("evaluation", (p.stderr or p.stdout)[-900:])
        return False
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    methods = sorted({m for lv in summary["levels"].values() for m in lv})
    report("PASS", "evaluation", f"{time.time() - t0:.0f} s, methods: {', '.join(methods)}")
    return True


def stage_learned(a, lib: Path, tmp: Path) -> bool:
    """Tiny end-to-end pass through the learned-model pipeline (torch training included). Not results."""
    t0 = time.time()
    data, sdir, wdir = tmp / "data.npz", tmp / "surr", tmp / "wm"
    steps = [
        ("collect data", "collect_data.py", ["--source-root", a.source_root, "--fixture", a.fixture, "--n-designs", "300",
                                             "--n-trajectories", "20", "--walk-length", "10", "--workers", "2",
                                             "--library", str(lib), "--out", str(data), *family_args(a)]),
        ("train surrogate (torch)", "train_surrogate.py", ["--data", str(data), "--out", str(sdir), "--epochs", "3"]),
        ("train world model (torch)", "train_worldmodel.py", ["--data", str(data), "--out", str(wdir), "--epochs", "3",
                                                              "--surrogate", str(sdir)]),
    ]
    for name, script, args in steps:
        p = run_script(script, args)
        if p.returncode != 0:
            fail("learned: " + name, (p.stderr or p.stdout)[-900:])
            return False
    for kind, model in (("surrogate", sdir), ("worldmodel", wdir)):
        sub = tmp / f"ppo-{kind}"
        p = run_script("train_ppo.py", ["--source-root", a.source_root, "--fixture", a.fixture, "--library", str(lib),
                                        "--n-envs", "2", "--total-steps", "512", "--eval-every", "256", "--n-val", "2",
                                        "--max-edits", "10", "--out-dir", str(sub), "--train-env", kind,
                                        "--model", str(model), *family_args(a)])
        runs = sorted(sub.glob("ppo-*")) if sub.exists() else []
        if p.returncode != 0 or not runs or not (runs[-1] / "best.zip").exists():
            fail(f"learned: PPO in {kind} env", (p.stderr or p.stdout)[-900:])
            return False
        last = runs[-1]
    p = run_script("evaluate.py", ["--run-dir", str(last), "--which", "best", "--n-test", "2", "--workers", "2",
                                   "--n-examples", "2", "--surrogate", str(sdir)])
    if p.returncode != 0:
        fail("learned: evaluation with screening baseline", (p.stderr or p.stdout)[-900:])
        return False
    report("PASS", "learned models", f"{time.time() - t0:.0f} s: data, surrogate, world model, PPO in both, screening baseline")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-root", default="vendor/openMotor")
    ap.add_argument("--fixture", default=None, help="default: <source-root>/test/data/regression/simple/motor.ric")
    ap.add_argument("--family", choices=["bates", "bates_var", "finocyl", "mixed"], default="bates")
    ap.add_argument("--n-grains", type=int, default=None)
    ap.add_argument("--map-dim", type=int, default=None, help="override openMotor mapDim (FMM grains only)")
    ap.add_argument("--with-learned", action="store_true", help="also run the surrogate / world-model pipeline (needs torch)")
    a = ap.parse_args()
    a.fixture = a.fixture or str(Path(a.source_root) / "test/data/regression/simple/motor.ric")
    if not Path(a.fixture).is_file():
        fail("fixture", f"not found: {a.fixture}")
        return 1

    if not stage_packages():
        return 1
    if stage_openmotor(a) is None:
        return 1
    with tempfile.TemporaryDirectory(prefix="grain-check-") as td:
        tmp = Path(td)
        lib = stage_targets(a, tmp)
        if FAILED or not stage_env(a, lib):
            return 1
        run = stage_training(a, lib, tmp)
        if run is None or not stage_eval(run):
            return 1
        if a.with_learned and not stage_learned(a, lib, tmp):
            return 1
    print("\nAll checks passed. These tiny runs are NOT results; start the real run with train-grain.cmd.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
