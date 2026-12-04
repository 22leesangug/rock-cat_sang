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


TRAIN_COLUMNS = ("timesteps", "level", "initial_max_error", "final_max_error", "final_passed")
VAL_COLUMNS = ("timesteps", "max_error", "mae", "pass_rate")


def read_csv(path: Path, columns) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8-sig").splitlines(keepends=True)
    reader = csv.DictReader(lines)
    if not reader.fieldnames:
        return {}
    for key in columns:
        if reader.fieldnames.count(key) != 1:
            raise ValueError(f"{path}:1: expected exactly one column named {key}")
    data = {key: [] for key in columns}
    for row in reader:
        line = reader.line_num
        location = f"{path}:{line}"
        missing = next((key for key in reader.fieldnames if row[key] is None), None)
        if missing or None in row:
            if missing and line == len(lines) and not lines[-1].endswith("\n"):
                print(f"warning: {location}: skipping incomplete final row (missing {missing})", file=sys.stderr)
                break
            raise ValueError(f"{location}: missing {missing}" if missing else f"{location}: extra CSV fields")
        for key in columns:
            raw = row[key]
            if key == "level":
                if raw not in ("L1", "L2", "L3"):
                    raise ValueError(f"{location}: level: unknown level {raw!r}")
                data[key].append(raw)
                continue
            try:
                value = float(raw)
            except ValueError:
                raise ValueError(f"{location}: {key}: expected a number, got {raw!r}") from None
            if not np.isfinite(value):
                raise ValueError(f"{location}: {key}: expected a finite number, got {raw!r}")
            if key == "pass_rate" and not 0 <= value <= 1:
                raise ValueError(f"{location}: pass_rate must be between 0 and 1")
            if key == "final_passed" and value not in (0, 1):
                raise ValueError(f"{location}: final_passed must be 0 or 1")
            data[key].append(value)
    return {k: np.asarray(v) for k, v in data.items()} if data["timesteps"] else {}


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
    try:
        val = read_csv(run / "val_log.csv", VAL_COLUMNS)
        trn = read_csv(run / "train_log.csv", TRAIN_COLUMNS)
    except (OSError, ValueError, csv.Error) as exc:
        print(exc, file=sys.stderr)
        return 2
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
    if ax.lines:
        ax.legend()

    ax = axes[1]
    if trn:
        for i, lv in enumerate(["L1", "L2", "L3"]):
            m = trn["level"] == lv
            if not m.any():
                continue
            x = trn["timesteps"][m]
            w = min(a.window, int(m.sum()))
            marker = "o" if len(x) == w else None
            ax.plot(x[w - 1:], moving_average(trn["final_max_error"][m], w), marker=marker, color=f"C{i}", label=f"{lv} final")
            ax.plot(x[w - 1:], moving_average(trn["initial_max_error"][m], w), "--", marker=marker, color=f"C{i}", alpha=0.6,
                    label=f"{lv} initial")
    ax.set_title("training episodes: max error")
    ax.set_xlabel("training steps")
    ax.grid(alpha=0.3)
    if ax.lines:
        ax.legend(fontsize=7, ncol=2)

    ax = axes[2]
    if val:
        ax.plot(val["timesteps"], val["pass_rate"], "o-", label="validation")
    if trn:
        w = min(a.window, len(trn["timesteps"]))
        ax.plot(trn["timesteps"][w - 1:], moving_average(trn["final_passed"], w), 
                marker="o" if w == len(trn["timesteps"]) else None, label="training episodes")
    ax.set_title("pass rate (configured metric)")
    ax.set_xlabel("training steps")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    if ax.lines:
        ax.legend()

    fig.tight_layout()
    out = run / "training_curves.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
