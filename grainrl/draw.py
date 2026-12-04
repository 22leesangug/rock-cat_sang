"""Schematic pictures of a designed grain stack (matplotlib only).

Left: side section of the stack (casing top, aft end to the right), one box per grain with its bore.
Right: end view of every distinct grain cross-section. These are schematics drawn from the numbers in the
design (millimetres); the openMotor GUI (open the exported .ric) is the authoritative picture.
"""
from __future__ import annotations

import numpy as np


def _end_view(ax, g: dict, title: str):
    from matplotlib.patches import Circle, Rectangle
    pr = g["properties"]
    R, r = pr["diameter"] * 500.0, pr["coreDiameter"] * 500.0        # mm radii
    ax.add_patch(Circle((0, 0), R, fc="#d9a066", ec="k"))
    ax.add_patch(Circle((0, 0), r, fc="white", ec="k"))
    if g["type"] == "Finocyl":
        n, fl, fw = int(pr["numFins"]), pr["finLength"] * 1000.0, pr["finWidth"] * 1000.0
        for k in range(n):
            ang = 360.0 * k / n
            rect = Rectangle((r - 0.2, -fw / 2), fl + 0.2, fw, fc="white", ec="k", lw=0.8)
            from matplotlib.transforms import Affine2D
            rect.set_transform(Affine2D().rotate_deg(ang) + ax.transData)
            ax.add_patch(rect)
    ax.set_xlim(-R * 1.05, R * 1.05)
    ax.set_ylim(-R * 1.05, R * 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8)


def draw_design(grains: list[dict], path, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    n = len(grains)
    fig = plt.figure(figsize=(3.2 * max(2, n) + 4, 5))
    gs = fig.add_gridspec(2, max(2, n), height_ratios=[1, 1.1])
    ax = fig.add_subplot(gs[0, :])
    D = grains[0]["properties"]["diameter"] * 1000.0
    x = 0.0
    for i, g in enumerate(grains):
        L, d = g["properties"]["length"] * 1000.0, g["properties"]["coreDiameter"] * 1000.0
        ax.add_patch(Rectangle((x, -D / 2), L, D, fc="#d9a066", ec="k"))
        ax.add_patch(Rectangle((x, -d / 2), L, d, fc="white", ec="k"))
        ax.text(x + L / 2, D / 2 + 2, f"{i + 1}", ha="center", fontsize=8)
        x += L + 2.0
    ax.set_xlim(-3, x + 3)
    ax.set_ylim(-D / 2 - 6, D / 2 + 10)
    ax.set_aspect("equal")
    ax.set_xlabel("mm  (grain 1 = head end ... last = nozzle end)")
    ax.set_title(title or "grain stack, side section (bore = white)", fontsize=10)
    for i, g in enumerate(grains):
        _end_view(fig.add_subplot(gs[1, i]), g, f"grain {i + 1}: bore {g['properties']['coreDiameter'] * 1000:.1f} mm, "
                  f"length {g['properties']['length'] * 1000:.1f} mm" +
                  (f"\n{int(g['properties']['numFins'])} fins" if g["type"] == "Finocyl" else ""))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
