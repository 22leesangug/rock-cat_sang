"""Look at what the agent designed during training: grain shapes and their simulated thrust curves.

train_ppo.py writes one line per finished episode to
    <run>/episodes.jsonl       training episodes (targets drawn at random)
    <run>/val_episodes.jsonl   validation rounds (the same fixed targets every round, deterministic policy)
Each line holds the design the agent returned (best of the episode), its simulated thrust curve and the target.

    python scripts/show_episodes.py --run-dir results/ppo-...                 # last validation round
    python scripts/show_episodes.py --run-dir results/ppo-... --round 0       # first validation round
    python scripts/show_episodes.py --run-dir results/ppo-... --target-id L1-val-3    # one target over training
    python scripts/show_episodes.py --run-dir results/ppo-... --source train --last 16
    python scripts/show_episodes.py --run-dir results/ppo-... --source train --at 500000 --n 8

One row per episode: target vs result (normalised) | simulated thrust in N over seconds | grain cross-sections.
Pictures and a table (designs in millimetres) go to <run>/episodes_view/.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grainrl.draw import _end_view  # noqa: E402
from grainrl.factory import build_space  # noqa: E402

TARGET_COLOR, RESULT_COLOR = "#444444", "#2a5d9f"
ROWS_PER_PAGE = 8


def load(path: Path) -> list[dict]:
    if not path.is_file():
        sys.exit(f"{path} not found - this run was trained before episode logging existed")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def select(a, run: Path) -> tuple[list[dict], str]:
    if a.source == "train":
        eps = load(run / "episodes.jsonl")
        if a.at is not None:
            k = int(np.argmin([abs(e["timesteps"] - a.at) for e in eps]))
            lo = max(0, min(k - a.n // 2, len(eps) - a.n))
            return eps[lo: lo + a.n], f"train_at{a.at}"
        return eps[-a.last:], f"train_last{a.last}"
    eps = load(run / "val_episodes.jsonl")
    if a.target_id:
        rows = [e for e in eps if e["target_id"] == a.target_id]
        if not rows:
            sys.exit(f"no validation episode for target {a.target_id}; ids: {sorted({e['target_id'] for e in eps})[:8]} ...")
        return rows, f"val_{a.target_id}"
    rounds = sorted({e["timesteps"] for e in eps})
    step = rounds[a.round]
    return [e for e in eps if e["timesteps"] == step], f"val_round{rounds.index(step)}_step{step}"


def style(ax):
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.tick_params(labelsize=7, colors="#666666", length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")


def draw_page(eps: list[dict], space, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_g = space.n_grains
    fig = plt.figure(figsize=(7.2 + 1.9 * n_g, 2.3 * len(eps) + 0.6))
    gs = fig.add_gridspec(len(eps), 2 + n_g, width_ratios=[1.9, 1.9] + [1.0] * n_g)
    g = np.linspace(0.0, 1.0, 101)
    for r, e in enumerate(eps):
        ax = fig.add_subplot(gs[r, 0])
        ax.plot(g, e["target_y"], color=TARGET_COLOR, linewidth=1.6, linestyle="--", label="target")
        th = e.get("best_thrust")
        if th:
            t, f = np.asarray(th["t"]), np.asarray(th["f"])
            ax.plot((t - t[0]) / (t[-1] - t[0]), f / f.max(), color=RESULT_COLOR, linewidth=1.8, label="agent design")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.08)
        style(ax)
        ax.set_title(f"{e['target_id']} @ step {e['timesteps']}   max err {e['final_max_error']:.3f}, "
                     f"MAE {e['final_mae']:.3f}{'  PASS' if e['final_passed'] else ''}", fontsize=8, loc="left")
        if r == 0:
            ax.legend(fontsize=7, frameon=False, loc="upper right")
        if r == len(eps) - 1:
            ax.set_xlabel("progress (normalised)", fontsize=8)

        ax = fig.add_subplot(gs[r, 1])
        if th:
            ax.plot(t, f, color=RESULT_COLOR, linewidth=1.8)
            ax.set_ylim(0, f.max() * 1.08)
            ax.set_title(f"simulated thrust: peak {f.max():.0f} N, burn {t[-1] - t[0]:.2f} s", fontsize=8, loc="left")
        else:
            ax.set_title("thrust curve not logged", fontsize=8, loc="left")
        style(ax)
        if r == len(eps) - 1:
            ax.set_xlabel("time (s)", fontsize=8)
        ax.set_ylabel("N", fontsize=8)

        grains = space.decode(np.array(e["best_params"]))
        for k, grain in enumerate(grains):
            pr = grain["properties"]
            label = (f"grain {k + 1}: core {pr['coreDiameter'] * 1000:.1f}, L {pr['length'] * 1000:.0f} mm"
                     if grain["type"] in ("BATES", "Finocyl") else
                     f"grain {k + 1}: {grain['type']}, L {pr['length'] * 1000:.0f} mm")
            if grain["type"] == "Finocyl":
                label += f"\n{int(pr['numFins'])} fins {pr['finLength'] * 1000:.1f} x {pr['finWidth'] * 1000:.1f} mm"
            _end_view(fig.add_subplot(gs[r, 2 + k]), grain, label)
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_table(eps: list[dict], space, path: Path):
    """The same episodes as numbers: one row per grain, lengths in millimetres."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["timesteps", "target_id", "max_error", "mae", "passed", "edits", "peak_thrust_N", "burn_time_s",
                    "grain", "type", "core_diameter_mm", "length_mm", "num_fins", "fin_length_mm", "fin_width_mm"])
        for e in eps:
            th = e.get("best_thrust")
            peak = max(th["f"]) if th else ""
            burn = th["t"][-1] - th["t"][0] if th else ""
            for k, grain in enumerate(space.decode(np.array(e["best_params"]))):
                pr = grain["properties"]
                w.writerow([e["timesteps"], e["target_id"], e["final_max_error"], e["final_mae"], int(e["final_passed"]),
                            e["steps"], peak, burn, k + 1, grain["type"],
                            round(pr["coreDiameter"] * 1000, 3) if "coreDiameter" in pr else "",
                            round(pr["length"] * 1000, 3), pr.get("numFins", ""),
                            round(pr["finLength"] * 1000, 3) if "finLength" in pr else "",
                            round(pr["finWidth"] * 1000, 3) if "finWidth" in pr else ""])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--source", choices=["val", "train"], default="val")
    ap.add_argument("--round", type=int, default=-1, help="validation round to show (0 = first, -1 = last)")
    ap.add_argument("--target-id", default=None, help="show one validation target over all rounds, e.g. L1-val-3")
    ap.add_argument("--last", type=int, default=16, help="training episodes: the last N")
    ap.add_argument("--at", type=int, default=None, help="training episodes: around this training step")
    ap.add_argument("--n", type=int, default=8, help="number of episodes with --at")
    a = ap.parse_args()

    run = Path(a.run_dir)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))["config"]
    space = build_space(cfg)
    eps, name = select(a, run)
    out = run / "episodes_view"
    out.mkdir(exist_ok=True)
    pages = [eps[i: i + ROWS_PER_PAGE] for i in range(0, len(eps), ROWS_PER_PAGE)]
    for k, page in enumerate(pages):
        path = out / (f"{name}.png" if len(pages) == 1 else f"{name}_p{k + 1}.png")
        draw_page(page, space, path, f"{run.name}  {name}  ({space.family} x{space.n_grains})")
        print(path)
    write_table(eps, space, out / f"{name}.csv")
    print(out / f"{name}.csv")


if __name__ == "__main__":
    main()
