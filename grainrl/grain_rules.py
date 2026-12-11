"""Design spaces and validity rules for the grain families.

A design is a vector p in [0, 1]^n_params. Outer diameter, nozzle, propellant and solver
settings stay fixed (taken from the openMotor regression fixture), so only the geometry
changes. Thrust curves are compared after normalisation, so absolute size does not enter
the evaluation.

Families
  bates    stack of BATES grains; per grain a core diameter and a length         (stage 1)
  bates_var  the same, but with up to n_grains grains: each slot also has an on/off
           value, so the number of grains is part of the design
  finocyl  stack of finocyl (slotted) grains; per grain core diameter, fin length,
           fin width and length, plus one shared fin count (3..8)                (stage 2)
  mixed    stack in which every grain has its own family (BATES, Finocyl, Star, Moon Burner,
           X Core, C Grain, D Grain, Rod and Tube, Conical); see MixedSpace

Two layers of rules:
  1. pre-rules  (this file)  - cheap geometric limits, applied before a simulation
  2. post-rules (om_sim.py)  - simulator errors / NaN / empty output after a simulation

Dependent limits (fin length relative to the free web, fin width relative to the fin
spacing) are built into the decoding, so every point of the unit cube is geometrically
valid by construction; `violations` still re-checks them. Bump the rules version whenever
a limit changes so results stay attributable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RULES_VERSION = "bates-v1"            # kept for older imports (BATES family)
RULES_VERSIONS = {"bates": "bates-v1", "bates_var": "bates_var-v1", "finocyl": "finocyl-v1",
                  "mixed": "mixed-v1"}
FIXTURE_DIAMETER = 0.08305816611633224        # m, openMotor 'simple' fixture
FIXTURE_LENGTH = 0.13970027940055882          # m, openMotor 'simple' fixture


class SpaceBase:
    """Shared edit mechanics for all families."""
    family = ""
    n_grains = 0
    n_params = 0

    @property
    def rules_version(self) -> str:
        return RULES_VERSIONS[self.family]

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

    def active(self, p) -> np.ndarray:
        """Which grain slots are in the motor (all of them, except for variable-count families)."""
        return np.ones(self.n_grains, dtype=bool)

    def clip(self, p) -> np.ndarray:
        return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return rng.random(self.n_params)

    def _basic_violations(self, p) -> list[str] | None:
        p = np.asarray(p, dtype=float)
        if p.shape != (self.n_params,) or not np.all(np.isfinite(p)):
            return ["design vector has wrong shape or non-finite entries"]
        if np.any(p < 0.0) or np.any(p > 1.0):
            return ["design variable outside [0, 1]"]
        return None


@dataclass(frozen=True)
class BatesSpace(SpaceBase):
    n_grains: int = 4
    diameter: float = FIXTURE_DIAMETER
    base_length: float = FIXTURE_LENGTH
    core_min_frac: float = 0.25                  # core / diameter; keeps port/throat >= 2 for the fixture nozzle
    core_max_frac: float = 0.80                  # leaves a web of >= 10 % of the diameter
    length_min_frac: float = 0.5                 # grain length / base_length
    length_max_frac: float = 1.5
    family = "bates"

    @property
    def n_params(self) -> int:
        return 2 * self.n_grains

    def violations(self, p) -> list[str]:
        """Pre-rules. Empty list means the design may be simulated."""
        early = self._basic_violations(p)
        if early:
            return early
        p = np.asarray(p, dtype=float)
        out: list[str] = []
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
        return {"rules_version": self.rules_version, "family": self.family, "n_grains": self.n_grains,
                "diameter_m": self.diameter, "base_length_m": self.base_length,
                "core_frac": [self.core_min_frac, self.core_max_frac],
                "length_frac": [self.length_min_frac, self.length_max_frac]}


@dataclass(frozen=True)
class FinocylSpace(SpaceBase):
    """Finocyl stack. Layout of p: [core x n | fin length x n | fin width x n | length x n | fin count]."""
    n_grains: int = 2
    diameter: float = FIXTURE_DIAMETER
    base_length: float = FIXTURE_LENGTH
    core_min_frac: float = 0.25                  # core / diameter (same lower bound as BATES: port/throat)
    core_max_frac: float = 0.60                  # leaves (D - core) / 2 >= 0.2 D of radial room for fins and web
    fin_len_min_frac: float = 0.10               # fin length / free radial room (D - core) / 2
    fin_len_max_frac: float = 0.75               # so at least 25 % of that room stays as web: web >= 5 % of D
    fin_wid_min_frac: float = 0.10               # fin width / min(fin spacing, 0.3 D)
    fin_wid_max_frac: float = 0.70               # < 1, so neighbouring fins never touch
    wid_cap_frac: float = 0.30
    length_min_frac: float = 0.5
    length_max_frac: float = 1.5
    fins_min: int = 3
    fins_max: int = 8
    family = "finocyl"

    @property
    def n_params(self) -> int:
        return 4 * self.n_grains + 1

    # -- decoding ---------------------------------------------------------------------------
    def num_fins(self, p) -> int:
        x = float(np.asarray(p)[-1])
        return int(self.fins_min + np.floor((self.fins_max - self.fins_min) * x + 0.5))

    def _blocks(self, p):
        p = np.asarray(p, dtype=float)
        n = self.n_grains
        return p[:n], p[n:2 * n], p[2 * n:3 * n], p[3 * n:4 * n]

    def _cores(self, p) -> np.ndarray:
        c, *_ = self._blocks(p)
        return (self.core_min_frac + (self.core_max_frac - self.core_min_frac) * c) * self.diameter

    def _fin_lengths(self, p) -> np.ndarray:
        _, f, _, _ = self._blocks(p)
        room = (self.diameter - self._cores(p)) / 2.0
        return (self.fin_len_min_frac + (self.fin_len_max_frac - self.fin_len_min_frac) * f) * room

    def _fin_widths(self, p) -> np.ndarray:
        _, _, w, _ = self._blocks(p)
        r = self._cores(p) / 2.0
        spacing = 2.0 * (r + self._fin_lengths(p)) * np.tan(np.pi / self.num_fins(p))
        cap = np.minimum(spacing, self.wid_cap_frac * self.diameter)
        return (self.fin_wid_min_frac + (self.fin_wid_max_frac - self.fin_wid_min_frac) * w) * cap

    def _lengths(self, p) -> np.ndarray:
        _, _, _, l = self._blocks(p)
        return (self.length_min_frac + (self.length_max_frac - self.length_min_frac) * l) * self.base_length

    # -- rules ------------------------------------------------------------------------------
    def violations(self, p) -> list[str]:
        early = self._basic_violations(p)
        if early:
            return early
        out: list[str] = []
        core, fin_len, fin_wid = self._cores(p), self._fin_lengths(p), self._fin_widths(p)
        web = (self.diameter - core) / 2.0 - fin_len
        if np.any(core >= self.diameter):
            out.append("core diameter must stay below grain diameter")
        if np.any(web < 0.05 * self.diameter):
            out.append("web thinner than 5 % of the diameter")
        spacing = 2.0 * (core / 2.0 + fin_len) * np.tan(np.pi / self.num_fins(p))
        if np.any(fin_wid >= spacing):
            out.append("fin tips intersect")
        if np.any(fin_wid <= 0) or np.any(fin_len <= 0):
            out.append("fin width and length must be positive")
        return out

    def decode(self, p) -> list[dict]:
        cores, fl, fw, lengths = self._cores(p), self._fin_lengths(p), self._fin_widths(p), self._lengths(p)
        n_fins = self.num_fins(p)
        return [
            {"type": "Finocyl",
             "properties": {"coreDiameter": float(c), "diameter": self.diameter, "finLength": float(a),
                            "finWidth": float(b), "inhibitedEnds": "Neither", "length": float(l),
                            "numFins": n_fins}}
            for c, a, b, l in zip(cores, fl, fw, lengths)
        ]

    def describe(self) -> dict:
        return {"rules_version": self.rules_version, "family": self.family, "n_grains": self.n_grains,
                "diameter_m": self.diameter, "base_length_m": self.base_length,
                "core_frac": [self.core_min_frac, self.core_max_frac],
                "fin_length_frac_of_free_radius": [self.fin_len_min_frac, self.fin_len_max_frac],
                "fin_width_frac_of_spacing": [self.fin_wid_min_frac, self.fin_wid_max_frac],
                "length_frac": [self.length_min_frac, self.length_max_frac],
                "fins": [self.fins_min, self.fins_max]}


@dataclass(frozen=True)
class VarBatesSpace(BatesSpace):
    """BATES stack with a variable number of grains: `n_grains` slots, each switched on or off.

    Layout of p: [core x n | length x n | on x n]. A slot is used when its `on` value is >= 0.5;
    switched-off slots are simply left out of the motor. The edit actions for core and length are
    the same as for BATES; `on` values are not stepped but flipped by one extra action per slot
    (0 <-> 1), because a small step would do nothing until it crosses 0.5.
    """
    n_grains: int = 6                            # maximum number of grains (slots)
    family = "bates_var"

    @property
    def n_params(self) -> int:
        return 3 * self.n_grains

    def _cores(self, p) -> np.ndarray:
        return super()._cores(np.asarray(p)[: 2 * self.n_grains])

    def _lengths(self, p) -> np.ndarray:
        return super()._lengths(np.asarray(p)[: 2 * self.n_grains])

    def active(self, p) -> np.ndarray:
        return np.asarray(p, dtype=float)[2 * self.n_grains:] >= 0.5

    def n_actions(self, steps) -> int:
        return 1 + 2 * (2 * self.n_grains) * len(steps) + self.n_grains

    def apply_action(self, p, action: int, steps) -> np.ndarray:
        first_toggle = 1 + 2 * (2 * self.n_grains) * len(steps)
        if int(action) < first_toggle:
            return super().apply_action(p, action, steps)
        q = np.array(p, dtype=float)
        k = 2 * self.n_grains + int(action) - first_toggle
        q[k] = 0.0 if q[k] >= 0.5 else 1.0
        return q

    def center(self) -> np.ndarray:
        """Common start design: every slot switched on, core and length mid-range."""
        p = np.full(self.n_params, 0.5)
        p[2 * self.n_grains:] = 1.0
        return p

    def violations(self, p) -> list[str]:
        out = super().violations(p)
        if not out and not self.active(p).any():
            out.append("no grain switched on")
        return out

    def decode(self, p) -> list[dict]:
        grains = super().decode(p)
        return [g for g, on in zip(grains, self.active(p)) if on]

    def describe(self) -> dict:
        return {**super().describe(), "variable_count": True, "min_grains": 1}


MIXED_FAMILIES = ("Star Grain", "Finocyl", "X Core", "Conical", "BATES", "Rod and Tube", "Moon Burner",
                  "C Grain", "D Grain")


@dataclass(frozen=True)
class MixedSpace(SpaceBase):
    """Stack in which every grain picks its own family.

    Layout of p: [family x n | length x n | a x n | b x n | c x n | count x n]. The family value is cut
    into len(MIXED_FAMILIES) equal bins (0.5 = BATES, the common start design); a, b, c are that family's
    own dimensions and `count` its number of fins / points (3..8):

      family         a                        b                         c            count
      BATES          core diameter            -                         -            -
      Finocyl        core diameter            fin length                fin width    fins
      Star Grain     point length             point base width          -            points
      Moon Burner    core diameter            core offset               -            -
      X Core         slot length              slot width                -            -
      C Grain        slot offset              slot width                -            -
      D Grain        slot offset              -                         -            -
      Rod and Tube   tube inner diameter      rod diameter              -            -
      Conical        forward core diameter    aft core diameter         -            -

    Variables a family does not use are ignored. End Burner (allowed only as the forward-most grain) and
    Custom Grain (free polygon) are left out.
    """
    n_grains: int = 4
    diameter: float = FIXTURE_DIAMETER
    base_length: float = FIXTURE_LENGTH
    length_min_frac: float = 0.5
    length_max_frac: float = 1.5
    count_min: int = 3
    count_max: int = 8
    families: tuple = MIXED_FAMILIES
    family = "mixed"

    @property
    def n_params(self) -> int:
        return 6 * self.n_grains

    def family_names(self, p) -> list[str]:
        x = np.asarray(p, dtype=float)[: self.n_grains]
        k = len(self.families)
        return [self.families[min(int(v * k), k - 1)] for v in x]

    def violations(self, p) -> list[str]:
        return self._basic_violations(p) or []

    def _grain(self, name: str, length: float, a: float, b: float, c: float, cnt: float) -> dict:
        D, R = self.diameter, self.diameter / 2.0
        n = int(self.count_min + np.floor((self.count_max - self.count_min) * cnt + 0.5))
        pr = {"diameter": D, "length": length, "inhibitedEnds": "Neither"}
        if name == "BATES":
            pr["coreDiameter"] = (0.25 + 0.55 * a) * D
        elif name == "Finocyl":                              # same limits as FinocylSpace
            core = (0.25 + 0.35 * a) * D
            fin_len = (0.10 + 0.65 * b) * (D - core) / 2.0
            spacing = 2.0 * (core / 2.0 + fin_len) * np.tan(np.pi / n)
            pr.update(coreDiameter=core, finLength=fin_len, numFins=n,
                      finWidth=(0.10 + 0.60 * c) * min(spacing, 0.30 * D))
        elif name == "Star Grain":
            pr.update(numPoints=n, pointLength=(0.40 + 0.45 * a) * R, pointWidth=(0.15 + 0.35 * b) * D)
        elif name == "Moon Burner":
            core = (0.25 + 0.30 * a) * D
            pr.update(coreDiameter=core, coreOffset=b * (R - core / 2.0 - 0.05 * D))
        elif name == "X Core":
            pr.update(slotLength=(0.35 + 0.50 * a) * R, slotWidth=(0.08 + 0.22 * b) * D)
        elif name == "C Grain":
            pr.update(slotOffset=(-0.30 + 0.60 * a) * R, slotWidth=(0.10 + 0.30 * b) * D)
        elif name == "D Grain":
            pr["slotOffset"] = (-0.20 + 0.70 * a) * R
        elif name == "Rod and Tube":
            core = (0.45 + 0.35 * a) * D
            pr.update(coreDiameter=core, rodDiameter=(0.20 + 0.60 * b) * core, supportDiameter=0.0)
        elif name == "Conical":
            fwd, aft = (0.25 + 0.55 * a) * D, (0.25 + 0.55 * b) * D
            if abs(fwd - aft) < 1e-4 * D:                    # openMotor rejects equal diameters
                aft = fwd + 1e-3 * D
            pr.update(forwardCoreDiameter=fwd, aftCoreDiameter=aft)
        else:
            raise ValueError(f"unknown grain family {name!r}")
        return {"type": name, "properties": {k: (v if isinstance(v, (str, int)) else float(v)) for k, v in pr.items()}}

    def decode(self, p) -> list[dict]:
        p = np.asarray(p, dtype=float)
        n = self.n_grains
        _, ln, a, b, c, cnt = (p[i * n:(i + 1) * n] for i in range(6))
        lengths = (self.length_min_frac + (self.length_max_frac - self.length_min_frac) * ln) * self.base_length
        return [self._grain(name, float(lengths[i]), float(a[i]), float(b[i]), float(c[i]), float(cnt[i]))
                for i, name in enumerate(self.family_names(p))]

    def describe(self) -> dict:
        return {"rules_version": self.rules_version, "family": self.family, "n_grains": self.n_grains,
                "diameter_m": self.diameter, "base_length_m": self.base_length, "families": list(self.families),
                "length_frac": [self.length_min_frac, self.length_max_frac],
                "count": [self.count_min, self.count_max]}


def make_space(family: str = "bates", n_grains: int | None = None) -> SpaceBase:
    if family == "bates":
        return BatesSpace(n_grains=4 if n_grains is None else int(n_grains))
    if family == "bates_var":
        return VarBatesSpace(n_grains=6 if n_grains is None else int(n_grains))
    if family == "finocyl":
        return FinocylSpace(n_grains=2 if n_grains is None else int(n_grains))
    if family == "mixed":
        return MixedSpace(n_grains=4 if n_grains is None else int(n_grains))
    raise ValueError(f"unknown grain family: {family!r} (use 'bates', 'bates_var', 'finocyl' or 'mixed')")
