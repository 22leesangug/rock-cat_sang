"""Generate a dimensionless piecewise test function and export it as CSV."""
import argparse
import sys

import numpy as np


def _segment_widths(rng, count, width_mode):
    # Boundaries and midpoints fall on the coarsest grid (101 samples).
    remaining = 50 - 3 * count
    if width_mode == "balanced":
        extra = rng.multinomial(remaining, np.full(count, 1 / count))
    elif width_mode == "varied":
        # Stars and bars: every admissible allocation is equally likely.
        slots = remaining + count - 1
        bars = np.sort(rng.choice(slots, count - 1, replace=False))
        extra = np.diff(np.r_[-1, bars, slots]) - 1
    else:
        raise ValueError("width_mode must be balanced or varied")
    return 2 * (3 + extra)


def generate_curve(seed, points=None, *, width_mode="varied"):
    """Return x and y; changing the sampling density preserves the function."""
    rng = np.random.default_rng(seed)
    count = int(rng.integers(3, 7))
    widths = _segment_widths(rng, count, width_mode)
    bounds = np.r_[0, np.cumsum(widths)]
    heights = rng.uniform(0.1, 0.9, count + 1)
    shapes = rng.choice(["linear", "quadratic", "log", "cosine", "gaussian", "flat"], count)
    peaks = rng.uniform(0.05, 0.4, count)
    horizontal = rng.random() < 0.1
    if points is None:
        points = int(rng.choice([101, 201, 301]))
    if points not in (101, 201, 301):
        raise ValueError("points must be 101, 201 or 301")
    x = np.linspace(0.0, 1.0, points)
    y = np.ones(points)
    if horizontal:
        return x, y

    stride = (points - 1) // 100
    for i, shape in enumerate(shapes):
        left, right = bounds[i:i + 2] * stride
        u = np.linspace(0.0, 1.0, right - left + 1)
        start, end = heights[i:i + 2]
        if shape == "flat":
            heights[i + 1] = start  # the next segment starts at the same height
            values = np.full_like(u, start)
        elif shape == "gaussian":
            peak = max(start, end) + peaks[i]
            # Each half shares the peak and meets its own endpoint exactly.
            base = np.where(u <= 0.5, start, end)
            edge = np.exp(-4.0)
            bell = (np.exp(-4.0 * (2 * u - 1)**2) - edge) / (1.0 - edge)
            values = base + (peak - base) * bell
        else:
            if shape == "quadratic":
                u = u**2
            elif shape == "log":
                u = np.log1p(9 * u) / np.log(10)
            elif shape == "cosine":
                u = (1 - np.cos(np.pi * u)) / 2
            values = start + (end - start) * u
        y[left:right + 1] = values
    return x, y / y.max()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--points", type=int, choices=(101, 201, 301))
    parser.add_argument("--width-mode", choices=("balanced", "varied"), default="varied")
    parser.add_argument("--out", help="CSV path (default: standard output)")
    args = parser.parse_args()
    x, y = generate_curve(args.seed, args.points, width_mode=args.width_mode)
    np.savetxt(args.out or sys.stdout, np.column_stack([x, y]), delimiter=",",
               header="time,value", comments="", fmt="%.16g")
