"""Curve normalisation and error metrics (spec: PROJECT_HANDOFF_KO.md section 3).

Both curves are mapped to progress x in [0, 1] (first sample -> 0, last -> 1) and
divided by their own maximum height. The two sample grids are merged, both curves
are linearly interpolated on the merged grid, and

* max_error     : largest vertical distance
* peak_progress : first progress value where max_error occurs
* mae           : area between the curves over progress (crossings are split exactly)
* passed        : max_error <= MAX_ERROR_TOL and mae <= MAE_TOL

MAE_TOL is a provisional team value and must be frozen before the final test.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

MAX_ERROR_TOL = 0.05
MAE_TOL = 0.02
_EPS = 1e-9  # float slack so exact-boundary cases (0.05 / 0.02) count as passed


def validate_curve(time, value, name: str = "curve") -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(time, dtype=float)
    v = np.asarray(value, dtype=float)
    if t.ndim != 1 or v.ndim != 1 or len(t) != len(v):
        raise ValueError(f"{name}: time and value must be 1-D arrays of equal length")
    if len(t) < 2:
        raise ValueError(f"{name}: at least two samples are required")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(v))):
        raise ValueError(f"{name}: values must be finite")
    if np.any(t[1:] <= t[:-1]):
        raise ValueError(f"{name}: time must be strictly increasing")
    if np.any(v < 0):
        raise ValueError(f"{name}: values must be non-negative")
    if not v.max() > 0:
        raise ValueError(f"{name}: maximum value must be positive")
    return t, v


def normalize(time, value) -> tuple[np.ndarray, np.ndarray]:
    """Progress in [0, 1] and height divided by the curve's own maximum."""
    t, v = validate_curve(time, value)
    if not math.isfinite(float(t[-1]) - float(t[0])):
        t = t * 0.5  # preserve relative times when the full span exceeds float64
    return (t - t[0]) / (t[-1] - t[0]), v / v.max()


def compare_normalized(xa, ya, xb, yb, max_tol=MAX_ERROR_TOL, mae_tol=MAE_TOL) -> dict:
    """Metrics for two curves that are already normalised."""
    if not all(math.isfinite(v) and v >= 0 for v in (max_tol, mae_tol)):
        raise ValueError("error tolerances must be finite and non-negative")
    grid = np.union1d(xa, xb)
    d = np.interp(grid, xa, ya) - np.interp(grid, xb, yb)
    ad = np.abs(d)
    max_error = float(ad.max())
    peak = float(grid[int(np.argmax(ad >= max_error - 1e-15))])

    w = np.diff(grid)
    d0, d1 = d[:-1], d[1:]
    a0, a1 = ad[:-1], ad[1:]
    cross = d0 * d1 < 0
    area = 0.5 * (a0 + a1) * w
    if np.any(cross):
        denom = np.where(cross, a0 + a1, 1.0)
        w0 = w * a0 / denom                      # width up to the crossing point
        area = np.where(cross, 0.5 * a0 * w0 + 0.5 * a1 * (w - w0), area)
    mae = float(area.sum())
    passed = bool(max_error <= max_tol + _EPS and mae <= mae_tol + _EPS)
    return {"max_error": max_error, "peak_progress": peak, "mae": mae, "passed": passed}


def compare_curves(target_time, target_value, result_time, result_value,
                   max_tol=MAX_ERROR_TOL, mae_tol=MAE_TOL) -> dict:
    xa, ya = normalize(target_time, target_value)
    xb, yb = normalize(result_time, result_value)
    return compare_normalized(xa, ya, xb, yb, max_tol, mae_tol)


def smooth(x, y, sigma: float, n: int = 1001) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian-blur a normalised curve (sigma in progress units) and renormalise its height.

    Optional evaluation mode: it makes the vertical error forgiving about where a steep edge
    sits in time. sigma = 0 returns the curve unchanged (the official metric).
    """
    if sigma <= 0:
        return x, y
    g = np.linspace(0.0, 1.0, n)
    yy = np.interp(g, x, y)
    half = int(np.ceil(4 * sigma * (n - 1)))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / (sigma * (n - 1))) ** 2)
    k /= k.sum()
    out = np.convolve(np.pad(yy, half, mode="edge"), k, mode="valid")
    return g, out / out.max()


def resample(x, y, n: int) -> np.ndarray:
    """Values of a normalised curve at n equally spaced progress points."""
    return np.interp(np.linspace(0.0, 1.0, n), x, y)


def read_csv_curve(path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None or [h.strip().lstrip("﻿") for h in header] != ["time", "value"]:
            raise ValueError(f"{path}: header must be exactly 'time,value'")
        rows = [r for r in reader if r]
    try:
        arr = np.array([[float(a), float(b)] for a, b in rows], dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{path}: non-numeric or malformed row") from exc
    if arr.size == 0:
        raise ValueError(f"{path}: no data rows")
    return validate_curve(arr[:, 0], arr[:, 1], name=str(path))


def finite_or_none(x):
    return x if isinstance(x, float) and math.isfinite(x) else None
