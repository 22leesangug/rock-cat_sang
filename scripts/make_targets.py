"""Build the L1 target library: random valid designs simulated with the real openMotor.

    python scripts/make_targets.py --source-root vendor/openMotor \
        --fixture vendor/openMotor/test/data/regression/simple/motor.ric \
        --n 3000 --workers 12 --out results/targets_l1.npz
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grainrl.curves import normalize  # noqa: E402
from grainrl.factory import build_evaluator  # noqa: E402
from grainrl.targets import save_library  # noqa: E402

_EV = None
_SPACE = None


def _init(cfg):
    global _EV, _SPACE
    _EV, _SPACE = build_evaluator(cfg)


def _work(p):
    res = _EV.simulate(p)
    if not res.valid:
        return None
    x, y = normalize(res.t, res.f)
    return x, y


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-root", default="")
    ap.add_argument("--fixture", default="")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) // 2))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--family", choices=["bates", "bates_var", "finocyl", "mixed"], default="bates")
    ap.add_argument("--n-grains", type=int, default=None, help="default: 4 (bates) / 6 slots (bates_var) / 2 (finocyl)")
    ap.add_argument("--map-dim", type=int, default=None, help="override openMotor mapDim (FMM grains only)")
    ap.add_argument("--sim", choices=["openmotor", "fake"], default="openmotor")
    ap.add_argument("--out", default="results/targets_l1.npz")
    a = ap.parse_args()
    cfg = {"source_root": a.source_root, "fixture": a.fixture, "family": a.family, "n_grains": a.n_grains,
           "sim": a.sim, "map_dim": a.map_dim}
    _, space = build_evaluator(cfg)
    rng = np.random.default_rng(a.seed)
    designs = rng.random((a.n, space.n_params))
    t0 = time.time()
    with mp.Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        curves = pool.map(_work, list(designs), chunksize=8)
    ok = [i for i, c in enumerate(curves) if c is not None]
    if len(ok) < 100:
        sys.exit(f"only {len(ok)} valid designs out of {a.n}; check the setup")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_library(a.out, [curves[i] for i in ok], designs[ok], {"n_requested": a.n, "n_valid": len(ok), "seed": a.seed,
                               "space": space.describe(), "rules_version": space.rules_version, "sim": a.sim,
                               "map_dim": a.map_dim})
    print(f"{len(ok)}/{a.n} valid designs -> {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
