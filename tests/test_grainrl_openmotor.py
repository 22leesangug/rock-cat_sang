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
