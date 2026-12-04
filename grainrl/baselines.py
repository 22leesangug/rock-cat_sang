"""Search baselines that use the same candidate-evaluation budget as the RL policy.

Budget unit: number of candidate evaluations, the initial design included (an RL episode
with max_edits=40 uses 41). Final return follows rank_key: passing first, then lower max
error, then lower MAE, then earliest.
"""
from __future__ import annotations

import numpy as np

from .evaluation import Candidate, Evaluator, rank_key
from .grain_rules import BatesSpace
from .targets import Target


def _finish(cands: list[Candidate], params: list[np.ndarray], trace_extra=None) -> dict:
    i = min(range(len(cands)), key=lambda k: rank_key(cands[k], k))
    best = cands[i]
    first_pass = next((k for k, c in enumerate(cands) if c.passed), None)
    trace, run_best = [], None
    for k, c in enumerate(cands):
        run_best = c if run_best is None or rank_key(c, k) < rank_key(run_best, 0) else run_best
        trace.append(run_best.max_error)
    return {"final_max_error": best.max_error, "final_mae": best.mae, "final_passed": bool(best.passed),
            "official_max_error": best.raw_max_error, "official_mae": best.raw_mae,
            "official_passed": bool(best.raw_passed),
            "first_pass_step": first_pass, "best_candidate_index": i,
            "best_params": [float(v) for v in params[i]], "trace_best_max_error": trace,
            "n_invalid": sum(not c.valid for c in cands)}


def random_search(ev: Evaluator, space: BatesSpace, target: Target, budget: int,
                  rng: np.random.Generator) -> dict:
    """Uniform samples of the whole design space (first one is the common initial design)."""
    ps = [space.center()] + [space.sample(rng) for _ in range(budget - 1)]
    cands = [ev.evaluate(target, p) for p in ps]
    return _finish(cands, ps)


def evolution_search(ev: Evaluator, space: BatesSpace, target: Target, budget: int,
                     rng: np.random.Generator, lam: int = 4, sigma: float = 0.15) -> dict:
    """(1+lambda) evolution strategy from the common initial design, Gaussian mutation."""
    parent_p = space.center()
    parent = ev.evaluate(target, parent_p)
    ps, cands = [parent_p], [parent]
    while len(cands) < budget:
        for _ in range(min(lam, budget - len(cands))):
            p = space.clip(parent_p + rng.normal(0.0, sigma, space.n_params))
            c = ev.evaluate(target, p)
            ps.append(p)
            cands.append(c)
            if c.valid and (not parent.valid or rank_key(c, 1) < rank_key(parent, 0)):
                parent_p, parent = p, c
    return _finish(cands, ps)


def random_edit(ev: Evaluator, space: BatesSpace, target: Target, budget: int,
                rng: np.random.Generator, steps=(0.1, 0.025)) -> dict:
    """Same move set as the RL policy (one variable +/- coarse or fine step), actions drawn uniformly."""
    p = space.center()
    ps, cands = [p.copy()], [ev.evaluate(target, p)]
    while len(cands) < budget:
        q = space.apply_action(p, int(rng.integers(0, space.n_actions(steps))), steps)
        c = ev.evaluate(target, q)
        if c.valid:
            p = q
        ps.append(q if c.valid else p.copy())
        cands.append(c)
        if c.passed:
            break
    return _finish(cands, ps)


def reference_search(ev: Evaluator, space: BatesSpace, target: Target, budget: int,
                     rng: np.random.Generator, steps=(0.1, 0.025), restarts: int = 3) -> dict:
    """Large-budget steepest-descent search (several starts) used to estimate how close a
    target can get inside this design space. A reachability reference, not a competitor."""
    def score(c: Candidate) -> float:
        return c.max_error / ev.max_tol + c.mae / ev.mae_tol

    ps, cands = [], []
    starts = [space.center()] + [space.sample(rng) for _ in range(restarts - 1)]
    per_start = max(2, budget // len(starts))
    for p0 in starts:
        p, c = p0, ev.evaluate(target, p0)
        ps.append(p)
        cands.append(c)
        used = 1
        while used < per_start:
            moves = [space.apply_action(p, a, steps) for a in range(1, space.n_actions(steps))]
            moves = moves[: max(0, per_start - used)]
            scored = []
            for q in moves:
                cq = ev.evaluate(target, q)
                ps.append(q)
                cands.append(cq)
                used += 1
                if cq.valid:
                    scored.append((score(cq), id(q), q, cq))
            if not scored:
                break
            best = min(scored, key=lambda s: s[:2])
            if c.valid and best[0] >= score(c):
                break
            p, c = best[2], best[3]
    return _finish(cands, ps)


def evaluate_designs(ev: Evaluator, target: Target, designs: list) -> dict:
    """Real-simulator evaluation of a fixed list of designs; the best one is returned (same rank order)."""
    cands = [ev.evaluate(target, p) for p in designs]
    return _finish(cands, [np.asarray(p) for p in designs])


def surrogate_screen(ev: Evaluator, space, target: Target, budget: int, rng: np.random.Generator,
                     surrogate, n_screen: int = 20000) -> dict:
    """Rank n_screen random designs by the surrogate, then verify `budget` of them with the real simulator
    (first = common start design, like every other baseline). Real-simulator budget is the same as the others."""
    from .learned.screen import screen_designs
    top = screen_designs(surrogate, space, target, n_screen, budget - 1, rng, ev.max_tol, ev.mae_tol)
    return evaluate_designs(ev, target, [space.center()] + list(top))
