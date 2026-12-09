"""Target thrust-curve sources, grouped by how reachable they are.

L1  curves produced by the simulator itself (reachable by construction)
L2  two L1 curves of the same split spliced together (often close, not guaranteed)
L3  synthetic piecewise curves from scripts/generate_curve.py (frequently unreachable);
    random_target() is the earlier L3 generator, kept for reference

All targets are normalised curves (progress in [0, 1], height max = 1).
Generator version is recorded in grainrl.GENERATOR_VERSION.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import GENERATOR_VERSION

LIB_POINTS = 401   # resolution used only when splicing L2 curves
LEVELS = ("L1", "L2", "L3")


@dataclass
class Target:
    x: np.ndarray
    y: np.ndarray
    level: str
    tid: str
    params: np.ndarray | None = None   # only L1: the design that produced it
    meta: dict = field(default_factory=dict)
    _smooth: dict = field(default_factory=dict, repr=False)

    def curve(self, sigma: float = 0.0):
        """(x, y) at the requested blur; cached because a target is compared many times."""
        if sigma <= 0:
            return self.x, self.y
        if sigma not in self._smooth:
            from .curves import smooth
            self._smooth[sigma] = smooth(self.x, self.y, sigma)
        return self._smooth[sigma]


# ---------------------------------------------------------------- L3 generator
def _shape(kind: str, u: np.ndarray) -> np.ndarray:
    if kind == "linear":
        return u
    if kind == "quad":
        return u ** 2
    if kind == "log":
        return np.log1p(9.0 * u) / np.log(10.0)
    if kind == "cos":
        return 0.5 * (1.0 - np.cos(np.pi * u))
    raise ValueError(kind)


def random_target(rng: np.random.Generator, p_flat_line: float = 0.1,
                  n_points: int = 301, tid: str = "L3") -> Target:
    """Piecewise random curve: 3-6 segments, each >= 0.06 of progress."""
    base = np.linspace(0.0, 1.0, n_points)
    if rng.random() < p_flat_line:
        return Target(base, np.ones(n_points), "L3", tid + "-flat", meta={"flat": True})
    n = int(rng.integers(3, 7))
    min_share = 0.06
    shares = min_share + rng.dirichlet(np.ones(n)) * (1.0 - n * min_share)
    bounds = np.concatenate([[0.0], np.cumsum(shares)])
    bounds[-1] = 1.0
    kinds = rng.choice(["up", "flat", "down"], size=n, p=[0.42, 0.16, 0.42])
    shapes = rng.choice(["linear", "quad", "log", "cos"], size=n)
    heights = [rng.uniform(0.4, 1.0)]
    for k in kinds:
        delta = 0.0 if k == "flat" else (1 if k == "up" else -1) * rng.uniform(0.1, 0.5)
        heights.append(float(np.clip(heights[-1] + delta, 0.05, 1.5)))
    x = np.union1d(base, bounds)
    seg = np.clip(np.searchsorted(bounds, x, side="right") - 1, 0, n - 1)
    y = np.empty_like(x)
    for i in range(n):
        m = seg == i
        u = (x[m] - bounds[i]) / (bounds[i + 1] - bounds[i])
        y[m] = heights[i] + (heights[i + 1] - heights[i]) * _shape(str(shapes[i]), u)
    y = y / y.max()
    return Target(x, y, "L3", tid, meta={"segments": n, "kinds": [str(k) for k in kinds],
                                         "shapes": [str(s) for s in shapes]})


def synthetic_target(rng: np.random.Generator, n_points: int = 301, tid: str = "L3") -> Target:
    """L3 curve from scripts/generate_curve.py (3-6 segments incl. gaussian peaks; 10% flat line)."""
    global _GENERATE_CURVE
    if _GENERATE_CURVE is None:
        import importlib.util
        path = Path(__file__).resolve().parent.parent / "scripts" / "generate_curve.py"
        spec = importlib.util.spec_from_file_location("_generate_curve", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _GENERATE_CURVE = mod.generate_curve
    seed = int(rng.integers(1 << 31))
    x, y = _GENERATE_CURVE(seed, n_points)
    return Target(x, y, "L3", tid, meta={"generator": "generate_curve", "curve_seed": seed})


_GENERATE_CURVE = None


# -------------------------------------------------------------------- L2 splice
def splice_targets(a: Target, b: Target, rng: np.random.Generator, tid: str) -> Target:
    """Curve a squeezed into [0, u], curve b into [u, 1], joined continuously."""
    u = float(rng.uniform(0.3, 0.7))
    g = np.linspace(0.0, 1.0, LIB_POINTS)
    ya = np.interp(g, a.x, a.y)
    yb = np.interp(g, b.x, b.y)
    ratio = float(np.clip(ya[-1] / max(yb[0], 1e-6), 0.3, 3.0))   # match heights at the seam
    x = np.concatenate([g * u, u + g[1:] * (1.0 - u)])
    y = np.concatenate([ya, yb[1:] * ratio])
    y = y / y.max()
    return Target(x, y, "L2", tid, meta={"split": u, "parents": [a.tid, b.tid]})


# ------------------------------------------------------------------ L1 library
def save_library(path, curves, params, meta: dict) -> None:
    """curves: list of (x, y) normalised arrays at the simulator's native sampling (variable length)."""
    meta = dict(meta, generator_version=GENERATOR_VERSION)
    lens = np.array([len(c[0]) for c in curves])
    kmax = int(lens.max())
    x = np.zeros((len(curves), kmax))
    y = np.zeros((len(curves), kmax))
    for i, (cx, cy) in enumerate(curves):
        x[i, : lens[i]], y[i, : lens[i]] = cx, cy
        x[i, lens[i]:], y[i, lens[i]:] = cx[-1], cy[-1]
    np.savez_compressed(path, x=x, y=y, n=lens, params=params, meta=json.dumps(meta))


class TargetSampler:
    """Draw targets per split. Splits are fixed by index so no parent curve is shared."""

    def __init__(self, library_path, level_weights=(0.5, 0.3, 0.2), seed=0,
                 n_val=16, n_test=64, p_flat_line=0.1):
        z = np.load(library_path, allow_pickle=False)
        self.x = z["x"]
        self.y = z["y"]
        self.n = z["n"]
        self.params = z["params"]
        self.meta = json.loads(str(z["meta"]))
        n = len(self.y)
        if n < n_val + n_test + 8:
            raise ValueError(f"library too small ({n}) for val={n_val} test={n_test}")
        perm = np.random.default_rng(seed).permutation(n)
        self.idx = {"test": perm[:n_test], "val": perm[n_test:n_test + n_val],
                    "train": perm[n_test + n_val:]}
        self.weights = np.asarray(level_weights, dtype=float) / np.sum(level_weights)
        self.p_flat_line = p_flat_line
        self.seed = seed

    def _l1(self, i: int, split: str) -> Target:
        k = int(self.n[i])
        return Target(self.x[i, :k], self.y[i, :k], "L1", f"L1-{split}-{i}", params=self.params[i])

    def sample(self, rng: np.random.Generator, split: str = "train", level: str | None = None) -> Target:
        if level is None:
            level = str(rng.choice(LEVELS, p=self.weights))
        if level == "L1":
            return self._l1(int(rng.choice(self.idx[split])), split)
        if level == "L2":
            i, j = rng.choice(self.idx[split], size=2, replace=len(self.idx[split]) < 2)
            return splice_targets(self._l1(int(i), split), self._l1(int(j), split), rng,
                                  f"L2-{split}-{int(rng.integers(1 << 30))}")
        return synthetic_target(rng, tid=f"L3-{split}-{int(rng.integers(1 << 30))}")

    def fixed_set(self, split: str, level: str, n: int) -> list[Target]:
        """Deterministic target list for validation / test (same every call)."""
        off = {"train": 0, "val": 10_000, "test": 20_000}[split] + {"L1": 0, "L2": 100, "L3": 200}[level]
        out = []
        for k in range(n):
            rng = np.random.default_rng([self.seed, off + k])
            t = self.sample(rng, split, level)
            t.tid = f"{level}-{split}-{k}"
            out.append(t)
        return out
