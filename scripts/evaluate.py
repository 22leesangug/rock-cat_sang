"""Evaluate a trained policy and the search baselines on fixed, unseen test targets.

    python scripts/evaluate.py --run-dir results/ppo-<...> --which best --n-test 64 --workers 12
    python scripts/evaluate.py --run-dir results/ppo-<...> --which random   # no model, dry run

All methods get the same budget: max_edits + 1 candidate evaluations from the same initial
design. The official metric (no blur) is always reported next to the configured one.
Optional --reference-budget estimates how close each target can get inside the design space.
"""
from __future__ import annotations

import argparse
import atexit
import shutil
import csv
import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grainrl import GENERATOR_VERSION, baselines  # noqa: E402
from grainrl.curves import MAE_TOL, MAX_ERROR_TOL  # noqa: E402
from grainrl.factory import build_evaluator, make_env  # noqa: E402
from grainrl.rollout import run_episode  # noqa: E402
from grainrl.targets import LEVELS  # noqa: E402

METHODS = {"random_edit": baselines.random_edit, "random_search": baselines.random_search,
           "evolution": baselines.evolution_search, "reference": baselines.reference_search,
           "surrogate_screen": baselines.surrogate_screen}
_EV = _SPACE = _SURR = None


def _init(cfg, surrogate_path=None):
    global _EV, _SPACE, _SURR
    _EV, _SPACE = build_evaluator(cfg)
    if surrogate_path:
        from grainrl.learned.models import load_model
        _SURR = load_model(surrogate_path)


def _job(args):
    method, target, budget, seed, steps = args
    rng = np.random.default_rng(seed)
    kw = {"steps": steps} if method in ("random_edit", "reference") else {}
    if method == "surrogate_screen":
        kw = {"surrogate": _SURR}
    out = METHODS[method](_EV, _SPACE, target, budget, rng, **kw)
    out.update(target_id=target.tid, level=target.level, method=method)
    return out


def targets_digest(targets: dict) -> str:
    """Fingerprint of the exact test curves (ids and every sample), in a fixed order."""
    h = hashlib.sha256()
    for lv in LEVELS:
        for t in targets[lv]:
            h.update(t.tid.encode())
            h.update(np.ascontiguousarray(t.x, dtype=np.float64).tobytes())
            h.update(np.ascontiguousarray(t.y, dtype=np.float64).tobytes())
    return h.hexdigest()


def add_reference_gap(rows: list[dict]) -> None:
    """Attach the reachability reference to every non-reference row of the same target.

    gap_closed = (initial - final) / (initial - reference): 0 = no better than the start,
    1 = as good as the large-budget reference search, > 1 = better than it. Only defined where
    the reference improved on the start by more than 1e-6.
    """
    ref = {r["target_id"]: r["final_max_error"] for r in rows if r["method"] == "reference"}
    for r in rows:
        r["initial_max_error_configured"] = r["trace_best_max_error"][0]
        r["reduction_max_error"] = (1.0 - r["final_max_error"] / r["initial_max_error_configured"]
                                    if r["initial_max_error_configured"] > 0 else 0.0)
        if r["method"] != "reference" and r["target_id"] in ref:
            span = r["initial_max_error_configured"] - ref[r["target_id"]]
            r["ref_max_error"] = ref[r["target_id"]]
            r["gap_closed"] = (r["initial_max_error_configured"] - r["final_max_error"]) / span if span > 1e-6 else None


def summarize(rows: list[dict]) -> dict:
    def m(key, f=np.mean):
        v = [r[key] for r in rows if r.get(key) is not None]
        return float(f(v)) if v else None
    n = len(rows)
    return {
        "n_targets": n,
        "pass_rate_configured": sum(r["final_passed"] for r in rows) / n,
        "pass_rate_official": sum(r["official_passed"] for r in rows) / n,
        "mean_final_max_error": m("final_max_error"), "median_final_max_error": m("final_max_error", np.median),
        "mean_final_mae": m("final_mae"), "mean_official_max_error": m("official_max_error"),
        "mean_official_mae": m("official_mae"),
        "mean_invalid_candidates": m("n_invalid"),
        "mean_initial_max_error": m("initial_max_error_configured"),
        "mean_reduction_max_error": m("reduction_max_error"),
        "mean_gap_closed": m("gap_closed"),
        "n_gap_defined": sum(r.get("gap_closed") is not None for r in rows),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--which", default="best", help="best | last | random (random actions, no model)")
    ap.add_argument("--n-test", type=int, default=64, help="test targets per level")
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) // 2))
    ap.add_argument("--methods", default="random_edit,random_search,evolution")
    ap.add_argument("--reference-budget", type=int, default=0, help="0 = skip the reachability reference")
    ap.add_argument("--n-examples", type=int, default=4)
    ap.add_argument("--surrogate", default=None,
                    help="trained surrogate folder; adds the 'surrogate_screen' baseline (same real-simulator budget)")
    a = ap.parse_args()

    run = Path(a.run_dir)
    run_cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    cfg = run_cfg["config"]
    final_dir = run / f"eval-{a.which}"
    # Everything is written to a scratch folder and published only when the whole evaluation succeeded, so a
    # failed re-evaluation never leaves new scores next to old pictures (the previous complete result stays).
    out_dir = run / f".eval-{a.which}.tmp"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir()
    atexit.register(shutil.rmtree, out_dir, True)
    env = make_env(cfg, rank=777, split="test")
    steps = tuple(cfg["env"]["steps"])
    budget = cfg["env"]["max_edits"] + 1
    targets = {lv: env.sampler.fixed_set("test", lv, a.n_test) for lv in LEVELS}

    model = None
    if a.which != "random":
        from stable_baselines3 import PPO
        model = PPO.load(run / a.which, device="cpu")

    rows = []
    name = "ppo" if model is not None else "random_policy"
    for lv in LEVELS:
        for k, t in enumerate(targets[lv]):
            s = run_episode(env, t, model, np.random.default_rng(k))
            s.update(method=name)
            rows.append(s)
        print("done", name, lv, flush=True)

    methods = [m for m in a.methods.split(",") if m]
    if a.surrogate and "surrogate_screen" not in methods:
        methods.append("surrogate_screen")
    if "surrogate_screen" in methods and not a.surrogate:
        raise SystemExit("surrogate_screen needs --surrogate <folder>")
    jobs = [(m, t, budget, 1000 + k, steps) for m in methods for lv in LEVELS
            for k, t in enumerate(targets[lv])]
    if a.reference_budget > 0:
        jobs += [("reference", t, a.reference_budget, 5000 + k, steps) for lv in LEVELS
                 for k, t in enumerate(targets[lv])]
    if jobs:
        with mp.Pool(a.workers, initializer=_init, initargs=(cfg, a.surrogate)) as pool:
            rows += pool.map(_job, jobs, chunksize=2)

    add_reference_gap(rows)
    summary = {"run_id": run_cfg.get("run_id"), "run_dir": str(run), "checkpoint": a.which, "surrogate": a.surrogate, "budget_evaluations": budget,
               "blur": cfg["blur"], "tolerances": {"max_error": MAX_ERROR_TOL, "mae": MAE_TOL},
               # everything that must be identical before success rates of two runs may be averaged
               "comparability": {
                   "family": env.space.family, "n_grains": env.space.n_grains,
                   "rules_version": env.space.rules_version, "map_dim": cfg.get("map_dim"),
                   "blur": cfg["blur"], "checkpoint": a.which, "budget_evaluations": budget,
                   "tolerances": {"max_error": MAX_ERROR_TOL, "mae": MAE_TOL},
                   "n_test_per_level": a.n_test, "reference_budget": a.reference_budget,
                   "generator_version": GENERATOR_VERSION,
                   "test_targets_sha256": targets_digest(targets)},
               "test_target_ids": {lv: [t.tid for t in targets[lv]] for lv in LEVELS},
               "levels": {}}
    for lv in LEVELS:
        summary["levels"][lv] = {}
        for meth in sorted({r["method"] for r in rows}):
            sel = [r for r in rows if r["level"] == lv and r["method"] == meth]
            if sel:
                summary["levels"][lv][meth] = summarize(sel)
    ppo_rows = [r for r in rows if r["method"] == name]
    summary["policy_initial_passed"] = sum(bool(r.get("initial_passed")) for r in ppo_rows)
    summary["policy_first_passed_after_start"] = sum(
        1 for r in ppo_rows if r.get("first_pass_step") not in (None, 0))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "per_target.json").write_text(json.dumps(rows), encoding="utf-8")
    with (out_dir / "per_target.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "level", "target_id", "final_max_error", "final_mae", "official_max_error",
                    "official_mae", "final_passed", "official_passed", "first_pass_step", "n_invalid"])
        for r in rows:
            w.writerow([r["method"], r["level"], r["target_id"], r["final_max_error"], r["final_mae"],
                        r["official_max_error"], r["official_mae"], int(r["final_passed"]),
                        int(r["official_passed"]), r["first_pass_step"], r["n_invalid"]])

    plot(rows, summary, targets, env, out_dir, name, a.n_examples)
    old = run / f".eval-{a.which}.old"
    shutil.rmtree(old, ignore_errors=True)
    if final_dir.exists():
        final_dir.rename(old)
    out_dir.rename(final_dir)
    shutil.rmtree(old, ignore_errors=True)
    out_dir = final_dir
    print(json.dumps({lv: {m: {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()
                               if k in ("pass_rate_official", "mean_final_max_error", "mean_final_mae",
                                        "mean_reduction_max_error", "mean_gap_closed")}
                           for m, d in ms.items()} for lv, ms in summary["levels"].items()}, indent=1))
    print("saved to", out_dir)


def plot(rows, summary, targets, env, out_dir, name, n_examples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, lv in zip(axes, LEVELS):
        for meth in sorted({r["method"] for r in rows}):
            traces = [r["trace_best_max_error"] for r in rows if r["level"] == lv and r["method"] == meth]
            if not traces:
                continue
            L = max(len(t) for t in traces)
            arr = np.array([t + [t[-1]] * (L - len(t)) for t in traces])
            ax.plot(arr.mean(0), label=meth, lw=2 if meth == name else 1.2)
        ax.set_title(f"{lv}: best max error so far")
        ax.set_xlabel("candidate evaluations")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean max error")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "improvement_traces.png", dpi=140)
    plt.close(fig)

    n_examples = max(1, min(n_examples, *(len(targets[lv]) for lv in LEVELS)))   # never more examples than targets
    fig, axes = plt.subplots(3, n_examples, figsize=(3.6 * n_examples, 8), squeeze=False)
    for i, lv in enumerate(LEVELS):
        for j in range(n_examples):
            t = targets[lv][j]
            r = next(r for r in rows if r["method"] == name and r["target_id"] == t.tid)
            cand = env.ev.evaluate(t, np.array(r["best_params"]))
            ax = axes[i][j]
            ax.plot(t.x, t.y, "k", lw=2, label="target")
            if cand.valid:
                ax.plot(cand.x, cand.y, "C3", lw=1.5, label="policy result")
            ax.set_title(f"{t.tid}  max {r['official_max_error']:.2f}", fontsize=8)
            ax.set_ylim(0, 1.1)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "examples.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
