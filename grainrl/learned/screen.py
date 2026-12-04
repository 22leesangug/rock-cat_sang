"""Surrogate screening: predict many random designs cheaply, verify only the best few with the real simulator."""
from __future__ import annotations

import numpy as np

from ..curves import compare_normalized


def predicted_score(target, grid, curves: np.ndarray, max_tol: float, mae_tol: float) -> np.ndarray:
    """max_error/tol + MAE/tol for every predicted curve, in the unblurred official metric."""
    s = np.zeros(len(curves))
    for i, c in enumerate(curves):
        m = compare_normalized(target.x, target.y, grid, c, max_tol, mae_tol)
        s[i] = m["max_error"] / max_tol + m["mae"] / mae_tol
    return s


def screen_designs(surrogate, space, target, n_candidates: int, top_k: int, rng, max_tol: float, mae_tol: float,
                   chunk: int = 4096) -> np.ndarray:
    """The top_k of n_candidates random designs by predicted score (rule-violating designs are skipped)."""
    keep, scores = [], []
    drawn = 0
    while drawn < n_candidates:
        n = min(chunk, n_candidates - drawn)
        P = np.array([space.sample(rng) for _ in range(n)])
        drawn += n
        P = P[[not space.violations(p) for p in P]]
        if len(P) == 0:
            continue
        keep.append(P)
        scores.append(predicted_score(target, surrogate.grid, surrogate.predict(P), max_tol, mae_tol))
    P, s = np.concatenate(keep), np.concatenate(scores)
    return P[np.argsort(s)[:top_k]]
