"""Data for the learned models: random designs and random edit trajectories, simulated with the real openMotor.

Curves are stored normalised (progress -> [0, 1], height / own maximum) on a common grid of K points,
because that is the form in which every metric is computed. Designs that fail in the simulator are kept
with ok = False and are never used for training; the learned models therefore do not predict simulator
failures (for the BATES family none occurred in 440 random designs; finocyl is untested).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..curves import compare_normalized, normalize

DEFAULT_K = 128
SPLIT_FRACTIONS = (0.8, 0.1, 0.1)       # train / val / test


def make_grid(K: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, K)


def result_to_grid(res, K: int):
    """Normalised thrust curve of a SimResult on the K-point grid, or None for a failed simulation."""
    if not res.valid:
        return None
    x, y = normalize(res.t, res.f)
    c = np.interp(make_grid(K), x, y)
    m = c.max()
    return c / m if m > 0 else None


def random_walk(space, rng: np.random.Generator, length: int, steps, start) -> tuple[np.ndarray, np.ndarray]:
    """Designs visited by uniformly random edits (the policy's move set) and the actions taken.

    Edits that break the design rules are redrawn, as the environment would reject them; so every
    transition in the data is one the environment can actually take."""
    p = np.array(start, dtype=float)
    designs, actions = [p.copy()], []
    for _ in range(length):
        for _try in range(50):
            a = int(rng.integers(0, space.n_actions(steps)))
            q = space.apply_action(p, a, steps)
            if not space.violations(q):
                break
        else:
            a, q = 0, p
        p = q
        designs.append(p.copy())
        actions.append(a)
    return np.array(designs), np.array(actions, dtype=np.int64)


def simulate_designs(evaluator, designs: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Real simulation of every design; returns curves [n, K] and an ok mask."""
    curves = np.zeros((len(designs), K))
    ok = np.zeros(len(designs), dtype=bool)
    for i, p in enumerate(designs):
        c = result_to_grid(evaluator.simulate(p), K)
        if c is not None:
            curves[i], ok[i] = c, True
    return curves, ok


@dataclass
class GrainDataset:
    K: int
    P: np.ndarray                 # [N, D] designs
    C: np.ndarray                 # [N, K] normalised curves
    ok: np.ndarray                # [N]
    TP: np.ndarray                # [M, L+1, D] trajectory designs
    TC: np.ndarray                # [M, L+1, K]
    Tok: np.ndarray               # [M, L+1]
    TA: np.ndarray                # [M, L] actions
    center_curve: np.ndarray      # [K] curve of the common start design
    meta: dict = field(default_factory=dict)

    @property
    def grid(self) -> np.ndarray:
        return make_grid(self.K)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, K=self.K, P=self.P, C=self.C, ok=self.ok, TP=self.TP, TC=self.TC,
                            Tok=self.Tok, TA=self.TA, center_curve=self.center_curve, meta=json.dumps(self.meta))

    @staticmethod
    def load(path) -> "GrainDataset":
        z = np.load(path, allow_pickle=False)
        return GrainDataset(int(z["K"]), z["P"], z["C"], z["ok"], z["TP"], z["TC"], z["Tok"], z["TA"],
                            z["center_curve"], json.loads(str(z["meta"])))

    def digest(self) -> str:
        h = hashlib.sha256()
        for a in (self.P, self.C, self.TP, self.TC, self.TA):
            h.update(np.ascontiguousarray(a, dtype=np.float64 if a.dtype.kind == "f" else a.dtype).tobytes())
        return h.hexdigest()

    def splits(self, seed: int = 0) -> dict:
        """Index sets by design / by trajectory (a trajectory is never split between train and test)."""
        out = {}
        for name, n in (("designs", len(self.P)), ("trajectories", len(self.TP))):
            perm = np.random.default_rng([seed, 0 if name == "designs" else 1]).permutation(n)
            n_tr, n_va = int(SPLIT_FRACTIONS[0] * n), int(SPLIT_FRACTIONS[1] * n)
            out[name] = {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}
        return out

    def design_arrays(self, idx):
        idx = np.asarray(idx)
        idx = idx[self.ok[idx]]
        return self.P[idx], self.C[idx]

    def transitions(self, traj_idx):
        """(design after edit, curve before, curve after, action) for every edit whose two ends simulated fine."""
        t = np.asarray(traj_idx)
        both = self.Tok[t][:, :-1] & self.Tok[t][:, 1:]
        m_idx, step = np.nonzero(both)
        tt = t[m_idx]
        return (self.TP[tt, step + 1], self.TC[tt, step], self.TC[tt, step + 1], self.TA[tt, step])


def curve_fidelity(pred: np.ndarray, true: np.ndarray, grid: np.ndarray, max_tol: float = 0.05,
                   mae_tol: float = 0.02) -> dict:
    """How close predicted curves are to simulated ones in the metrics that decide success."""
    n = len(pred)
    if n == 0:
        return {"n": 0}
    me, ma, ok = np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool)
    for i in range(n):
        m = compare_normalized(grid, true[i], grid, pred[i], max_tol, mae_tol)
        me[i], ma[i], ok[i] = m["max_error"], m["mae"], m["passed"]
    return {"n": n, "max_error_mean": float(me.mean()), "max_error_median": float(np.median(me)),
            "max_error_p90": float(np.quantile(me, 0.9)), "mae_mean": float(ma.mean()),
            "frac_max_error_le_0.05": float((me <= 0.05).mean()), "frac_max_error_le_0.10": float((me <= 0.10).mean()),
            "frac_official_pass": float(ok.mean())}


def worldmodel_rollout_error(wm, ds: GrainDataset, traj_idx, horizons=(1, 5, 10, 40), max_traj: int = 300,
                             surrogate=None) -> dict:
    """Open-loop error of the world model after h edits, starting from the true curve of the start design.

    Errors compound with h; this is the quantity that decides whether training inside the model is trustworthy.
    If a surrogate is given, its error at the same designs is reported for comparison (it does not compound).
    """
    t = np.asarray(traj_idx)[:max_traj]
    t = t[ds.Tok[t].all(axis=1)]
    if len(t) == 0:
        return {}
    L = ds.TA.shape[1]
    c = ds.TC[t, 0].copy()
    out = {}
    for h in range(1, min(L, max(horizons)) + 1):
        c = wm.predict_next(ds.TP[t, h], c, ds.TA[t, h - 1])
        if h in horizons:
            out[f"h{h}"] = {"worldmodel": curve_fidelity(c, ds.TC[t, h], ds.grid)}
            if surrogate is not None:
                out[f"h{h}"]["surrogate"] = curve_fidelity(surrogate.predict(ds.TP[t, h]), ds.TC[t, h], ds.grid)
    return out
