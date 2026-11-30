"""Plot how the policy improves during training from a run directory's CSV logs.

    python scripts/plot_training.py --run-dir results/ppo-<...>

Writes <run-dir>/training_curves.png:
  left   validation targets: mean max error and MAE of the deterministic policy per checkpoint
  middle training episodes: final max error (moving average) per level, dashed = initial error
  right  pass rate on validation targets and in training episodes (moving average)
Validation uses the metric configured for the run (see config.json "blur"); the official
metric is reported by scripts/evaluate.py.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


def read_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    out = {}
    for k in rows[0]:
        try:
            out[k] = np.array([float(r[k]) for r in rows])
        except ValueError:
            out[k] = np.array([r[k] for r in rows])
    return out


def moving_average(v: np.ndarray, window: int) -> np.ndarray:
    if len(v) == 0:
        return v
    w = max(1, min(window, len(v)))
    return np.convolve(v, np.ones(w) / w, mode="valid")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--window", type=int, default=200, help="moving-average window (episodes)")
    a = ap.parse_args(argv)
    if a.window < 1:
        ap.error("--window must be at least 1")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(a.run_dir)
    if not run.is_dir():
        print(f"run directory not found: {run}", file=sys.stderr)
        return 2
    val = read_csv(run / "val_log.csv") if (run / "val_log.csv").exists() else {}
    trn = read_csv(run / "train_log.csv") if (run / "train_log.csv").exists() else {}
    if not val and not trn:
        print(f"no training data in {run}: val_log.csv / train_log.csv are missing or have no rows "
              "(wrong folder, or the run stopped before its first log). No figure written.", file=sys.stderr)
        return 2
    if not val or not trn:
        print("warning: only one of val_log.csv / train_log.csv has data; some panels will be empty", file=sys.stderr)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

    ax = axes[0]
    if val:
        ax.plot(val["timesteps"], val["max_error"], "o-", label="max error")
        ax.plot(val["timesteps"], val["mae"], "s-", label="MAE")
    ax.set_title("validation targets (policy, final candidate)")
    ax.set_xlabel("training steps")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    if trn:
        for i, lv in enumerate(["L1", "L2", "L3"]):
            m = trn["level"] == lv
            if m.sum() < 2:
                continue
            x = trn["timesteps"][m]
            w = min(a.window, int(m.sum()))
            ax.plot(x[w - 1:], moving_average(trn["final_max_error"][m], w), color=f"C{i}", label=f"{lv} final")
            ax.plot(x[w - 1:], moving_average(trn["initial_max_error"][m], w), "--", color=f"C{i}", alpha=0.6,
                    label=f"{lv} initial")
    ax.set_title("training episodes: max error")
    ax.set_xlabel("training steps")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    ax = axes[2]
    if val:
        ax.plot(val["timesteps"], val["pass_rate"], "o-", label="validation")
    if trn and len(trn["timesteps"]) >= 2:
        w = min(a.window, len(trn["timesteps"]))
        ax.plot(trn["timesteps"][w - 1:], moving_average(trn["final_passed"], w), label="training episodes")
    ax.set_title("pass rate (configured metric)")
    ax.set_xlabel("training steps")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    out = run / "training_curves.png"
    fig.savefig(out, dpi=140)
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
