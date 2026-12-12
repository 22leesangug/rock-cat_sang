"""Animate how the agent's design for one fixed validation target changes over training.

Every validation round the (deterministic) policy designs a grain stack for the same fixed targets and
train_ppo.py logs the result in <run>/val_episodes.jsonl. This script turns the rounds of one target into frames:

    left top     target curve vs the simulated curve of the agent's design (normalised)
    left bottom  max error of this target over training steps, with the pass tolerance
    right        grain cross-sections and the side section of the stack

Only designs that were really simulated are shown: there is no interpolation between rounds.

    python scripts/animate_training.py --run-dir training_logs/fin4-multi/ppo-... --target-id L1-val-15
    python scripts/animate_training.py --run-dir ... --target-id L1-val-15 --format mp4

Output: <out-dir or run/episodes_view>/progress_<target-id>.gif (or .mp4, needs ffmpeg).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grainrl.curves import MAX_ERROR_TOL  # noqa: E402
from grainrl.draw import _end_view  # noqa: E402
from grainrl.factory import build_space  # noqa: E402

try:                                        # newer grainrl: port width for families without a round core
    from grainrl.draw import bore_mm as _bore_mm
except ImportError:
    def _bore_mm(g):
        return g["properties"]["coreDiameter"] * 1000.0

TARGET_COLOR, RESULT_COLOR, PASS_COLOR, PROPELLANT = "#444444", "#2a5d9f", "#2e8b57", "#d9a066"


def style(ax):
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.tick_params(labelsize=8, colors="#666666", length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")


def side_view(ax, grains):
    from matplotlib.patches import Rectangle
    D = grains[0]["properties"]["diameter"] * 1000.0
    x = 0.0
    for i, g in enumerate(grains):
        L, d = g["properties"]["length"] * 1000.0, _bore_mm(g)
        ax.add_patch(Rectangle((x, -D / 2), L, D, fc=PROPELLANT, ec="k"))
        ax.add_patch(Rectangle((x, -d / 2), L, d, fc="white", ec="k"))
        ax.text(x + L / 2, D / 2 + 3, f"{i + 1}", ha="center", fontsize=8)
        x += L + 2.0
    return x


def draw_frame(fig, eps, k, space, run_name, x_max):
    fig.clear()
    e = eps[k]
    n_g = space.n_grains
    gs = fig.add_gridspec(3, 2 + n_g, width_ratios=[1.6, 1.6] + [1.0] * n_g, height_ratios=[1.0, 1.0, 0.9])
    passed = bool(e["final_passed"])

    ax = fig.add_subplot(gs[0:2, 0:2])
    ax.plot(np.linspace(0.0, 1.0, len(e["target_y"])), e["target_y"], color=TARGET_COLOR, linewidth=2.0,
            linestyle="--", label="target")
    th = e.get("best_thrust")
    if th:
        t, f = np.asarray(th["t"]), np.asarray(th["f"])
        ax.plot((t - t[0]) / (t[-1] - t[0]), f / f.max(), color=PASS_COLOR if passed else RESULT_COLOR,
                linewidth=2.4, label="agent design (simulated)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("burn progress (normalised)", fontsize=9)
    ax.set_ylabel("thrust / peak", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower right", ncol=2, bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
    style(ax)
    ax.set_title(f"max error {e['final_max_error']:.3f}   MAE {e['final_mae']:.3f}" + ("   PASS" if passed else ""),
                 fontsize=11, loc="left", color=PASS_COLOR if passed else "#222222")

    ax = fig.add_subplot(gs[2, 0:2])
    steps = [x["timesteps"] for x in eps]
    errs = [x["final_max_error"] for x in eps]
    ax.plot(steps, errs, color="#cccccc", linewidth=1.0)
    ax.plot(steps[: k + 1], errs[: k + 1], color=RESULT_COLOR, linewidth=1.8)
    ax.plot(steps[k], errs[k], "o", color=PASS_COLOR if passed else RESULT_COLOR, markersize=7)
    ax.axhline(MAX_ERROR_TOL, color=PASS_COLOR, linewidth=1.0, linestyle=":")
    ax.text(x_max, MAX_ERROR_TOL, f" pass {MAX_ERROR_TOL}", fontsize=7, color=PASS_COLOR, va="bottom", ha="right")
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, max(errs) * 1.15)
    ax.set_xlabel("training steps", fontsize=9)
    ax.set_ylabel("max error", fontsize=9)
    style(ax)

    grains = space.decode(np.array(e["best_params"]))
    for j, grain in enumerate(grains):
        pr = grain["properties"]
        label = f"grain {j + 1}: {grain['type']}\n"
        label += (f"core {pr['coreDiameter'] * 1000:.1f} mm, " if grain["type"] in ("BATES", "Finocyl") else "")
        label += f"L {pr['length'] * 1000:.0f} mm"
        if grain["type"] == "Finocyl":
            label += f"\n{int(pr['numFins'])} fins {pr['finLength'] * 1000:.1f} x {pr['finWidth'] * 1000:.1f} mm"
        _end_view(fig.add_subplot(gs[0:2, 2 + j]), grain, label)

    ax = fig.add_subplot(gs[2, 2:])
    side_view(ax, grains)
    D = grains[0]["properties"]["diameter"] * 1000.0
    ax.set_xlim(-3, draw_frame.stack_max + 3)
    ax.set_ylim(-D / 2 - 4, D / 2 + 10)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("side section (head end left, nozzle end right; port width approximate for non-round cores)", fontsize=8)

    fig.suptitle(f"{run_name}   target {e['target_id']}   training step {e['timesteps']:,}   "
                 f"(validation round {k + 1}/{len(eps)})", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--target-id", required=True, help="a validation target, e.g. L1-val-15")
    ap.add_argument("--format", choices=["gif", "mp4"], default="gif")
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--hold", type=int, default=8, help="extra copies of the last frame")
    ap.add_argument("--out-dir", default=None, help="default: <run-dir>/episodes_view")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, PillowWriter

    run = Path(a.run_dir)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))["config"]
    space = build_space(cfg)
    lines = (run / "val_episodes.jsonl").read_text(encoding="utf-8").splitlines()
    eps = [e for e in (json.loads(s) for s in lines if s.strip()) if e["target_id"] == a.target_id]
    if not eps:
        sys.exit(f"no validation episode for target {a.target_id}")
    eps.sort(key=lambda e: e["timesteps"])
    draw_frame.stack_max = max(sum(g["properties"]["length"] * 1000.0 + 2.0
                                   for g in space.decode(np.array(e["best_params"]))) for e in eps)

    out = Path(a.out_dir) if a.out_dir else run / "episodes_view"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"progress_{a.target_id}.{a.format}"
    fig = plt.figure(figsize=(7.0 + 2.0 * space.n_grains, 6.6))
    writer = PillowWriter(fps=a.fps) if a.format == "gif" else FFMpegWriter(fps=a.fps)
    x_max = eps[-1]["timesteps"] * 1.02
    with writer.saving(fig, str(path), dpi=100):
        for k in range(len(eps)):
            draw_frame(fig, eps, k, space, run.parent.name, x_max)
            writer.grab_frame()
        for _ in range(a.hold):
            writer.grab_frame()
    plt.close(fig)
    print(path, f"({len(eps)} rounds)")


if __name__ == "__main__":
    main()
