"""Compare equal-width piecewise-linear fits of a synthetic time,value CSV."""
import argparse
import csv
import math
import sys

import numpy as np


def rank_fits(rows, rho):
    """Rank by pass status, then error with excess and complexity costs."""
    for row in rows:
        worst = max(row["max_error"] / 0.05, row["mae"] / 0.02)
        row["excess"] = 0.0 if row["passed"] else max(0.0, worst - 1)
        multiplier = 1 + rho * (row["segments"] - 3) / 3
        row["adjusted_cost"] = (row["error"] + row["excess"]) * multiplier
    ordered = sorted(rows, key=lambda row: (not row["passed"], row["adjusted_cost"],
                                             row["segments"]))
    for rank, row in enumerate(ordered, start=1):
        row["rank"] = rank


def compare_fits(x, y, rho=0.05):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 2:
        raise ValueError("time and value must contain at least two paired samples")
    if not np.isfinite(x).all() or not np.all(np.diff(x) > 0):
        raise ValueError("time must be finite and strictly increasing")
    if not np.isfinite(y).all() or y.min() < 0 or y.max() <= 0:
        raise ValueError("values must be finite, nonnegative and have a positive peak")
    if not math.isfinite(rho) or rho < 0:
        raise ValueError("rho must be finite and nonnegative")
    x = (x - x[0]) / (x[-1] - x[0])
    y = y / y.max()
    rows = []
    for k in range(3, 7):
        knots = np.linspace(0, 1, k + 1)
        heights = np.interp(knots, x, y)
        # Sampling a narrow peak can miss it entirely; a zero fit stays zero.
        if heights.max() > 0:
            heights /= heights.max()
        grid = np.union1d(x, knots)
        d = np.interp(grid, x, y) - np.interp(grid, knots, heights)
        left, right = np.abs(d[:-1]), np.abs(d[1:])
        area = (left + right) / 2
        cross = d[:-1] * d[1:] < 0
        # Split at zero crossings for the exact integral of the absolute error.
        area[cross] = (left[cross]**2 + right[cross]**2) / (2 * (left[cross] + right[cross]))
        maximum = float(np.max(np.abs(d)))
        mean = float(np.dot(np.diff(grid), area))
        error = (maximum / 0.05 + mean / 0.02) / 2
        cost = error * (1 + rho * (k - 3) / 3)
        rows.append(dict(segments=k, max_error=maximum, mae=mean, error=error, cost=cost,
                         passed=maximum <= 0.05 + 1e-9 and mean <= 0.02 + 1e-9))
    rank_fits(rows, rho)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("--rho", type=float, default=0.05)
    args = parser.parse_args()
    with open(args.csv_path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"time", "value"}.issubset(reader.fieldnames or []):
            parser.error("CSV must have time,value columns")
        samples = list(reader)
    try:
        fits = compare_fits([p["time"] for p in samples], [p["value"] for p in samples], args.rho)
    except ValueError as exc:
        parser.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=fits[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(fits)
