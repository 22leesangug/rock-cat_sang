"""Collect training data for the surrogate and the world model with the REAL openMotor simulator.

    python scripts/collect_data.py --source-root vendor/openMotor --fixture <motor.ric> \
        --family bates --n-designs 20000 --n-trajectories 600 --out results/data_bates.npz

  * n-designs random valid designs (surrogate data), uniformly over the design space
  * n-trajectories random edit walks of --walk-length edits (world-model data); 70% start at the common
    start design (like every episode), 30% at a random design
Curves are stored normalised on a K-point grid. Designs that fail in the simulator are kept with ok=False.
The target library's own designs are removed from the data so that test targets stay unseen.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grainrl.factory import build_evaluator  # noqa: E402
from grainrl.learned.data import DEFAULT_K, GrainDataset, random_walk, simulate_designs  # noqa: E402

_EV = _SPACE = None


def _init(cfg):
    global _EV, _SPACE
    _EV, _SPACE = build_evaluator(cfg)


def _designs_job(args):
    P, K = args
    return simulate_designs(_EV, P, K)


def _walk_job(args):
    seed, length, steps, from_center, K = args
    rng = np.random.default_rng(seed)
    start = _SPACE.center() if from_center else _SPACE.sample(rng)
    P, A = random_walk(_SPACE, rng, length, steps, start)
    C, ok = simulate_designs(_EV, P, K)
    return P, C, ok, A


def key(p):
    return tuple(np.round(p, 9))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-root", default="")
    ap.add_argument("--fixture", default="")
    ap.add_argument("--family", choices=["bates", "bates_var", "finocyl", "mixed"], default="bates")
    ap.add_argument("--n-grains", type=int, default=None)
    ap.add_argument("--map-dim", type=int, default=None)
    ap.add_argument("--sim", choices=["openmotor", "fake"], default="openmotor")
    ap.add_argument("--n-designs", type=int, default=20000)
    ap.add_argument("--n-trajectories", type=int, default=600)
    ap.add_argument("--walk-length", type=int, default=40)
    ap.add_argument("--steps", default="0.1,0.025")
    ap.add_argument("--K", type=int, default=DEFAULT_K)
    ap.add_argument("--library", default=None, help="target library whose designs are excluded from the data")
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) // 2))
    ap.add_argument("--seed", type=int, default=1, help="differs from make_targets.py (seed 0) so the data is not the library again")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    cfg = {"source_root": a.source_root, "fixture": a.fixture, "family": a.family, "n_grains": a.n_grains,
           "sim": a.sim, "map_dim": a.map_dim}
    _, space = build_evaluator(cfg)
    steps = tuple(float(s) for s in a.steps.split(","))
    rng = np.random.default_rng(a.seed)
    P = np.array([space.sample(rng) for _ in range(a.n_designs)])
    walk_args = [(int(rng.integers(0, 2**31)), a.walk_length, steps, bool(i < int(0.7 * a.n_trajectories)), a.K)
                 for i in range(a.n_trajectories)]
    t0 = time.time()
    chunks = [(P[i:i + 200], a.K) for i in range(0, len(P), 200)]
    with mp.Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        res = pool.map(_designs_job, chunks)
        print(f"designs simulated ({time.time() - t0:.0f}s)", flush=True)
        walks = pool.map(_walk_job, walk_args, chunksize=2)
    C = np.concatenate([r[0] for r in res])
    ok = np.concatenate([r[1] for r in res])
    TP, TC = np.array([w[0] for w in walks]), np.array([w[1] for w in walks])
    Tok, TA = np.array([w[2] for w in walks]), np.array([w[3] for w in walks])

    removed = 0
    if a.library:
        from grainrl.targets import TargetSampler
        lib = {key(p) for p in TargetSampler(a.library).params}
        keep = np.array([key(p) not in lib for p in P])
        removed = int((~keep).sum())
        P, C, ok = P[keep], C[keep], ok[keep]
        # trajectories are kept whole; a walk that touches a library design is dropped
        tkeep = np.array([not any(key(p) in lib for p in tp) for tp in TP])
        removed += int((~tkeep).sum())
        TP, TC, Tok, TA = TP[tkeep], TC[tkeep], Tok[tkeep], TA[tkeep]

    center_curve = simulate_designs(_ev_for(cfg), space.center()[None], a.K)[0][0]
    meta = {"family": space.family, "n_grains": space.n_grains, "n_params": space.n_params,
            "rules_version": space.rules_version, "steps": list(steps), "seed": a.seed,
            "walk_length": a.walk_length, "library_overlaps_removed": removed,
            "n_failed_designs": int((~ok).sum()), "n_failed_trajectory_points": int((~Tok).sum()),
            "collect_minutes": (time.time() - t0) / 60, "simulator": a.sim}
    ds = GrainDataset(a.K, P, C, ok, TP, TC, Tok, TA, center_curve, meta)
    ds.save(a.out)
    print(f"saved {a.out}: {len(P)} designs ({int((~ok).sum())} failed), {len(TP)} trajectories "
          f"x {a.walk_length} edits, {removed} overlaps with the target library removed, "
          f"{meta['collect_minutes']:.1f} min, sha256 {ds.digest()[:12]}")
    return 0


def _ev_for(cfg):
    return build_evaluator(cfg)[0]


if __name__ == "__main__":
    raise SystemExit(main())
