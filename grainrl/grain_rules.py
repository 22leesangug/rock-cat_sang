"""Design space and validity rules for the stage-1 grain family (stack of BATES grains).

Design vector p in [0, 1]^(2 * n_grains): per grain a core diameter and a grain length.
Outer diameter, nozzle, propellant and solver settings are fixed (taken from the
openMotor regression fixture), so only the geometry changes. Thrust curves are compared
after normalisation, so absolute size does not enter the evaluation.

Two layers of rules:
  1. pre-rules  (this file)  - cheap geometric limits, applied before a simulation
  2. post-rules (om_sim.py)  - simulator errors / NaN / empty output after a simulation

Bump RULES_VERSION whenever a limit below changes so results stay attributable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RULES_VERSION = "bates-v1"


@dataclass(frozen=True)
class BatesSpace:
    n_grains: int = 4
    diameter: float = 0.08305816611633224        # m, fixture value
    base_length: float = 0.13970027940055882     # m, fixture value
    core_min_frac: float = 0.25                  # core / diameter; keeps port/throat >= 2 for the fixture nozzle
    core_max_frac: float = 0.80                  # leaves a web of >= 10 % of the diameter
    length_min_frac: float = 0.5                 # grain length / base_length
    length_max_frac: float = 1.5

    @property
    def n_params(self) -> int:
        return 2 * self.n_grains

    def n_actions(self, steps) -> int:
        """0 = no change, then (variable, direction, step size) combinations."""
        return 1 + 2 * self.n_params * len(steps)

    def apply_action(self, p, action: int, steps) -> np.ndarray:
        """Design after one edit; clipped to the design space and rounded onto a grid."""
        q = np.array(p, dtype=float)
        if action > 0:
            k, up = divmod(int(action) - 1, 2)
            var, s_idx = divmod(k, len(steps))
            q[var] = np.clip(q[var] + (steps[s_idx] if up == 0 else -steps[s_idx]), 0.0, 1.0)
            q = np.round(q, 9)
        return q

    def center(self) -> np.ndarray:
        return np.full(self.n_params, 0.5)

    def clip(self, p) -> np.ndarray:
        return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return rng.random(self.n_params)

    def violations(self, p) -> list[str]:
        """Pre-rules. Empty list means the design may be simulated."""
        p = np.asarray(p, dtype=float)
        out: list[str] = []
        if p.shape != (self.n_params,) or not np.all(np.isfinite(p)):
            return ["design vector has wrong shape or non-finite entries"]
        if np.any(p < 0.0) or np.any(p > 1.0):
            out.append("design variable outside [0, 1]")
            return out
        core = self._cores(p)
        if np.any(core >= self.diameter):
            out.append("core diameter must stay below grain diameter")
        if np.any((self.diameter - core) / 2.0 < 0.05 * self.diameter):
            out.append("web thinner than 5 % of the diameter")
        return out

    def _cores(self, p) -> np.ndarray:
        c = self.core_min_frac + (self.core_max_frac - self.core_min_frac) * np.asarray(p)[: self.n_grains]
        return c * self.diameter

    def _lengths(self, p) -> np.ndarray:
        f = self.length_min_frac + (self.length_max_frac - self.length_min_frac) * np.asarray(p)[self.n_grains:]
        return f * self.base_length

    def decode(self, p) -> list[dict]:
        """openMotor grain dictionaries for a design vector."""
        cores, lengths = self._cores(p), self._lengths(p)
        return [
            {"type": "BATES",
             "properties": {"coreDiameter": float(c), "diameter": self.diameter,
                            "inhibitedEnds": "Neither", "length": float(l)}}
            for c, l in zip(cores, lengths)
        ]

    def describe(self) -> dict:
        return {"rules_version": RULES_VERSION, "family": "BATES stack", "n_grains": self.n_grains,
                "diameter_m": self.diameter, "base_length_m": self.base_length,
                "core_frac": [self.core_min_frac, self.core_max_frac],
                "length_frac": [self.length_min_frac, self.length_max_frac]}
