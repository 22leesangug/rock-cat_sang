"""Real openMotor evaluation of a design vector (post-rules live here).

Needs a local upstream checkout with its dependencies built (see README). The engine is
imported from `source_root`; nothing from openMotor is copied into this repository.
"""
from __future__ import annotations

import copy
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np



@dataclass
class SimResult:
    valid: bool
    reason: str = ""
    t: np.ndarray | None = None
    f: np.ndarray | None = None
    seconds: float = 0.0
    n_alerts: int = 0


def load_fixture_data(fixture: Path) -> dict:
    """Read only the 'data' node of an upstream .ric file (skips legacy python YAML tags)."""
    import yaml
    from yaml.nodes import MappingNode, ScalarNode

    root = yaml.compose(Path(fixture).read_text(encoding="utf-8"))
    if not isinstance(root, MappingNode):
        raise ValueError("Expected an openMotor .ric YAML mapping")
    node = next((v for k, v in root.value if isinstance(k, ScalarNode) and k.value == "data"), None)
    if not isinstance(node, MappingNode):
        raise ValueError("Expected an openMotor .ric 'data' mapping")
    data = yaml.safe_load(yaml.serialize(node))
    if not {"grains", "nozzle", "propellant", "config"}.issubset(data):
        raise ValueError("Unexpected .ric schema")
    return data


def trim_zero_ends(t: np.ndarray, f: np.ndarray, rel: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Drop leading/trailing samples with ~zero thrust (openMotor reports 0 N at t=0 and at the last sample).

    Without this, even a perfect flat target gives max_error = 1.0 at the first sample
    (the 'max error 1.0' of the fixed-case measurement), and no design could ever pass.
    """
    keep = np.flatnonzero(f > rel * f.max())
    return t[keep[0]: keep[-1] + 1], f[keep[0]: keep[-1] + 1]


class OpenMotorSim:
    """sim.run(p) -> SimResult for a design vector p of the given design space."""

    def __init__(self, source_root, fixture, space, trim_ends: bool = True, map_dim: int | None = None):
        source_root = Path(source_root).resolve()
        if not (source_root / "motorlib" / "motor.py").is_file():
            raise FileNotFoundError(f"openMotor source missing at {source_root}")
        if str(source_root) not in sys.path:
            sys.path.insert(0, str(source_root))
        from motorlib.motor import Motor  # noqa: E402
        self._Motor = Motor
        self.space = space
        self.trim_ends = trim_ends
        self.base = load_fixture_data(Path(fixture))
        if map_dim:                                   # FMM grid resolution: lower = faster, coarser (min 250)
            self.base["config"]["mapDim"] = int(map_dim)
        self.n_real_sims = 0

    def run(self, p) -> SimResult:
        why = self.space.violations(p)
        if why:
            return SimResult(False, "pre-rule: " + why[0])
        data = copy.deepcopy(self.base)
        data["grains"] = self.space.decode(p)
        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")          # nozzle solver RuntimeWarnings
                motor = self._Motor(data)
                res = motor.runSimulation()
        except Exception as exc:                       # simulator crash -> invalid design
            return SimResult(False, f"exception: {type(exc).__name__}: {str(exc)[:120]}",
                            seconds=time.perf_counter() - t0)
        sec = time.perf_counter() - t0
        self.n_real_sims += 1
        n_alerts = len(res.alerts)
        if not res.success:
            first = next((a.description for a in res.alerts), "unsuccessful")
            return SimResult(False, f"sim: {first}", seconds=sec, n_alerts=n_alerts)
        t = np.asarray(res.channels["time"].getData(), dtype=float)
        f = np.asarray(res.channels["force"].getData(), dtype=float)
        if len(t) < 10 or len(t) != len(f):
            return SimResult(False, "post-rule: too few samples", seconds=sec, n_alerts=n_alerts)
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(f))):
            return SimResult(False, "post-rule: non-finite output", seconds=sec, n_alerts=n_alerts)
        if np.any(np.diff(t) <= 0) or f.max() <= 0 or np.any(f < 0):
            return SimResult(False, "post-rule: degenerate thrust curve", seconds=sec, n_alerts=n_alerts)
        if self.trim_ends:
            t, f = trim_zero_ends(t, f)
            if len(t) < 10:
                return SimResult(False, "post-rule: too few samples after trim", seconds=sec, n_alerts=n_alerts)
        return SimResult(True, "", t, f, sec, n_alerts)
