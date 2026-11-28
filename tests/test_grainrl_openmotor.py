"""Real openMotor checks. Run with OPENMOTOR_ROOT=vendor/openMotor (built checkout)."""
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = os.environ.get("OPENMOTOR_ROOT")
pytestmark = pytest.mark.skipif(not ROOT, reason="set OPENMOTOR_ROOT to a built openMotor checkout")


def make():
    from grainrl.evaluation import Evaluator
    from grainrl.grain_rules import BatesSpace
    from grainrl.om_sim import OpenMotorSim
    space = BatesSpace()
    fixture = Path(ROOT) / "test/data/regression/simple/motor.ric"
    return Evaluator(OpenMotorSim(ROOT, fixture, space)), space


def test_designs_simulate_and_are_trimmed():
    ev, space = make()
    rng = np.random.default_rng(0)
    for p in [space.center()] + [space.sample(rng) for _ in range(5)]:
        r = ev.simulate(p)
        assert r.valid, r.reason
        assert r.f[0] > 1e-3 * r.f.max() and r.f[-1] > 1e-3 * r.f.max()   # zero end samples removed


def test_target_from_a_design_is_reproduced_exactly_by_that_design():
    from grainrl.curves import normalize
    from grainrl.targets import Target
    ev, space = make()
    p = space.sample(np.random.default_rng(1))
    r = ev.simulate(p)
    x, y = normalize(r.t, r.f)
    c = ev.evaluate(Target(x, y, "L1", "t"), p)
    assert c.passed and c.max_error < 1e-9


def test_invalid_design_is_reported_not_raised():
    ev, space = make()
    r = ev.simulate(np.full(space.n_params, 2.0))
    assert not r.valid and r.reason.startswith("pre-rule")


def test_finocyl_designs_pass_openmotors_own_geometry_checks():
    """Cross-check of our pre-rules against openMotor's getGeometryErrors (no simulation needed)."""
    import sys
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from motorlib.grains import grainTypes
    from grainrl.grain_rules import make_space
    sp = make_space("finocyl", 3)
    rng = np.random.default_rng(0)
    designs = [np.zeros(sp.n_params), np.ones(sp.n_params), sp.center()] + [sp.sample(rng) for _ in range(400)]
    for p in designs:
        for entry in sp.decode(p):
            g = grainTypes[entry["type"]]()
            g.setProperties(entry["properties"])
            problems = [a.description for a in g.getGeometryErrors()]
            assert problems == [], (problems, entry)
