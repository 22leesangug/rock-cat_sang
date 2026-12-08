"""Candidate evaluation shared by the RL environment and the baselines.

`Evaluator` wraps any simulator exposing `.run(p) -> SimResult`, caches results by design
vector (edits live on a grid, so revisits are common) and scores candidates against a
target with the official metrics from curves.py.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .curves import MAE_TOL, MAX_ERROR_TOL, compare_normalized, normalize, smooth
from .om_sim import SimResult
from .targets import Target


@dataclass
class Candidate:
    valid: bool
    max_error: float = 1.0       # invalid designs count as worst case
    mae: float = 1.0
    peak_progress: float = 0.0
    passed: bool = False
    x: np.ndarray | None = None  # normalised result curve
    y: np.ndarray | None = None
    reason: str = ""
    raw_max_error: float = 1.0   # official metric (no blur), always recorded
    raw_mae: float = 1.0
    raw_passed: bool = False


def rank_key(c: Candidate, index: int = 0) -> tuple:
    """Final-return order: passing first, then max error, then MAE, then earliest."""
    return (not c.passed, c.max_error, c.mae, index)


def score_curve(target: Target, x, y, max_tol: float, mae_tol: float, blur: float = 0.0) -> Candidate:
    """Candidate for an already normalised result curve (x in [0, 1], max(y) = 1).

    Shared by the real evaluator and the learned models, so every environment applies exactly the
    same metric. With blur > 0 the configured metric is computed on blurred curves; the official
    (unblurred) numbers are always kept in the raw_* fields.
    """
    raw = compare_normalized(target.x, target.y, x, y, max_tol, mae_tol)
    if blur > 0:
        x, y = smooth(x, y, blur)
        tx, ty = target.curve(blur)
        m = compare_normalized(tx, ty, x, y, max_tol, mae_tol)
    else:
        m = raw
    return Candidate(True, m["max_error"], m["mae"], m["peak_progress"], m["passed"], x, y,
                     raw_max_error=raw["max_error"], raw_mae=raw["mae"], raw_passed=raw["passed"])


class Evaluator:
    def __init__(self, sim, max_tol: float = MAX_ERROR_TOL, mae_tol: float = MAE_TOL,
                 cache_size: int = 20000, blur: float = 0.0):
        self.sim = sim
        self.blur = blur
        self.max_tol = max_tol
        self.mae_tol = mae_tol
        self._cache: OrderedDict[tuple, SimResult] = OrderedDict()
        self._cache_size = cache_size
        self.requests = 0       # candidate evaluations asked for
        self.real_runs = 0      # actual simulator calls (cache misses)

    def simulate(self, p) -> SimResult:
        key = tuple(np.round(np.asarray(p, dtype=float), 9))
        self.requests += 1
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        res = self.sim.run(np.asarray(p, dtype=float))
        self.real_runs += 1
        self._cache[key] = res
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return res

    def cached(self, p) -> SimResult | None:
        """Simulation result of a design that was already evaluated (None if it left the cache); no counters."""
        return self._cache.get(tuple(np.round(np.asarray(p, dtype=float), 9)))

    def evaluate(self, target: Target, p) -> Candidate:
        res = self.simulate(p)
        if not res.valid:
            return Candidate(False, reason=res.reason)
        x, y = normalize(res.t, res.f)
        return score_curve(target, x, y, self.max_tol, self.mae_tol, self.blur)


class FakeSim:
    """Analytic stand-in for tests and dry runs. NOT openMotor: never report its numbers as results."""

    def __init__(self, space):
        self.space = space

    def run(self, p) -> SimResult:
        why = self.space.violations(p)
        if why:
            return SimResult(False, "pre-rule: " + why[0])
        on = self.space.active(p)
        core = self.space._cores(p)[on]
        length = self.space._lengths(p)[on]
        web = (self.space.diameter - core) / 2.0
        t = np.linspace(0.0, 1.0, 120)
        burn = web.max() * t
        area = np.zeros_like(t)
        for c, l, w in zip(core, length, web):
            x = np.minimum(burn, w)
            alive = burn < w
            side = np.pi * (c + 2 * x) * (l - 2 * x).clip(1e-6)
            area += np.where(alive, side, 0.0)
        f = area ** 1.5
        if f.max() <= 0:
            return SimResult(False, "post-rule: degenerate thrust curve")
        keep = f > 1e-3 * f.max()
        return SimResult(True, "", t[keep] * 5.0, f[keep])
