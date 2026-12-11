"""Schematic pictures of a designed grain stack (matplotlib only).

Left: side section of the stack (casing top, aft end to the right), one box per grain with its bore.
Right: end view of every distinct grain cross-section. These are schematics drawn from the numbers in the
design (millimetres); the openMotor GUI (open the exported .ric) is the authoritative picture.
"""
from __future__ import annotations

import numpy as np


def bore_mm(g: dict) -> float:
    """Width of the open port drawn in the side section (mm); an estimate for families without a round core."""
    pr, kind = g["properties"], g["type"]
    D = pr["diameter"]
    if kind == "Star Grain":
        d = 2 * pr["pointLength"]
    elif kind == "X Core":
        d = 2 * pr["slotLength"]
    elif kind in ("C Grain", "D Grain"):
        d = D / 2 - pr["slotOffset"]
    elif kind == "Conical":
        d = (pr["forwardCoreDiameter"] + pr["aftCoreDiameter"]) / 2
    else:
        d = pr["coreDiameter"]
    return float(d) * 1000.0


def core_mask(g: dict, n: int = 240) -> np.ndarray:
    """True where the port is open, on an n x n grid over [-1, 1]^2 (grain radius = 1). Same shapes as the
    openMotor core maps; Conical is drawn with its mean core diameter."""
    pr, kind = g["properties"], g["type"]
    R = pr["diameter"] / 2.0
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    rad = np.hypot(x, y)
    if kind == "Star Grain":
        m = np.zeros_like(rad, dtype=bool)
        w, ln = pr["pointWidth"] / R, pr["pointLength"] / R
        for i in range(int(pr["numPoints"])):
            th = 2 * np.pi / int(pr["numPoints"]) * i
            c0, c1 = np.cos(th), np.sin(th)
            m |= (np.abs(c0 * x + c1 * y) < w / 2 * (1 - rad / ln)) & (c1 * x - c0 * y > -0.025)
    elif kind == "X Core":
        w, ln = pr["slotWidth"] / R, pr["slotLength"] / R
        m = ((np.abs(y) < w / 2) & (np.abs(x) < ln)) | ((np.abs(x) < w / 2) & (np.abs(y) < ln))
    elif kind == "C Grain":
        m = (np.abs(y) < pr["slotWidth"] / R / 2) & (x > pr["slotOffset"] / R)
    elif kind == "D Grain":
        m = x > pr["slotOffset"] / R
    elif kind == "Moon Burner":
        m = (x - pr["coreOffset"] / R) ** 2 + y ** 2 < (pr["coreDiameter"] / R / 2) ** 2
    elif kind == "Rod and Tube":
        m = (rad < pr["coreDiameter"] / R / 2) & (rad > pr["rodDiameter"] / R / 2)
    else:
        m = rad < bore_mm(g) / 1000.0 / R / 2
    return m & (rad <= 1)


def _end_view(ax, g: dict, title: str):
    from matplotlib.patches import Circle, Rectangle
    pr = g["properties"]
    if g["type"] not in ("BATES", "Finocyl"):
        R = pr["diameter"] * 500.0
        y, x = np.mgrid[-1:1:240j, -1:1:240j]
        img = np.where(np.hypot(x, y) <= 1, np.where(core_mask(g), 1.0, 0.5), np.nan)
        from matplotlib.colors import ListedColormap
        ax.imshow(img, extent=(-R, R, -R, R), origin="lower", cmap=ListedColormap(["#d9a066", "white"]),
                  vmin=0.5, vmax=1.0, interpolation="nearest")
        ax.add_patch(Circle((0, 0), R, fc="none", ec="k"))
        ax.set_xlim(-R * 1.05, R * 1.05)
        ax.set_ylim(-R * 1.05, R * 1.05)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=8)
        return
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
        L, d = g["properties"]["length"] * 1000.0, bore_mm(g)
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
        _end_view(fig.add_subplot(gs[1, i]), g, f"grain {i + 1}: {g['type']}, bore {bore_mm(g):.1f} mm, "
                  f"length {g['properties']['length'] * 1000:.1f} mm" +
                  (f"\n{int(g['properties']['numFins'])} fins" if g["type"] == "Finocyl" else ""))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
