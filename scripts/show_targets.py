"""Draw target thrust curves from a target library, one picture per level (L1, L2, L3).

    python scripts/show_targets.py --library results/targets_bates.npz
    python scripts/show_targets.py --library results/targets_bates.npz --split test --n 48 --seed 1

Each small plot is one target: x = progress (0..1), y = normalised thrust (max = 1).
Pictures go to <out-dir>/targets_<split>_<level>.png.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grainrl.targets import LEVELS, TargetSampler  # noqa: E402

TITLES = {"L1": "L1 - curves produced by the simulator (reachable)",
          "L2": "L2 - two L1 curves spliced together",
          "L3": "L3 - random piecewise curves (often unreachable)"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", required=True)
    ap.add_argument("--split", choices=["train", "val", "test"], default="train")
    ap.add_argument("--n", type=int, default=32, help="targets per level")
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0, help="which random targets to draw (train split)")
    ap.add_argument("--split-seed", type=int, default=0, help="must match the training run's --split-seed")
    ap.add_argument("--out-dir", default=None, help="default: next to the library")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sampler = TargetSampler(a.library, seed=a.split_seed)
    out = Path(a.out_dir) if a.out_dir else Path(a.library).parent
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = int(np.ceil(a.n / a.cols))
    for level in LEVELS:
        if a.split == "train":
            targets = [sampler.sample(rng, "train", level) for _ in range(a.n)]
        else:                                   # the fixed validation / test sets used by the scripts
            targets = sampler.fixed_set(a.split, level, a.n)
        fig, axes = plt.subplots(rows, a.cols, figsize=(2.1 * a.cols, 1.7 * rows), sharex=True, sharey=True)
        axes = np.atleast_2d(axes)
        for ax, t in zip(axes.ravel(), targets):
            ax.plot(t.x, t.y, color="#2a5d9f", linewidth=1.6)
            ax.set_title(t.tid, fontsize=7, color="#555555", pad=2)
        for ax in axes.ravel():
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.08)
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            ax.tick_params(labelsize=6, colors="#777777", length=2)
            ax.grid(True, color="#e6e6e6", linewidth=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color("#bbbbbb")
        for ax in axes.ravel()[len(targets):]:
            ax.set_visible(False)
        fig.suptitle(f"{TITLES[level]}   [{a.split} split, {len(targets)} targets]", fontsize=11, x=0.01, ha="left")
        fig.supxlabel("progress (0 = ignition, 1 = burnout)", fontsize=9)
        fig.supylabel("normalised thrust", fontsize=9)
        fig.tight_layout(rect=(0.01, 0.01, 1, 0.97))
        path = out / f"targets_{a.split}_{level}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
