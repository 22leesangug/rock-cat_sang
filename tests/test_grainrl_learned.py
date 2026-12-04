"""Learned-model pipeline on the analytic FakeSim (BATES). Verifies the logic, not any real accuracy.
The torch classes are not exercised here (no torch in CI); check-grain.cmd --with-learned does that."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import collect_data  # noqa: E402
import train_surrogate  # noqa: E402

from grainrl.baselines import surrogate_screen  # noqa: E402
from grainrl.env import EnvConfig, GrainEditEnv  # noqa: E402
from grainrl.evaluation import Evaluator, FakeSim  # noqa: E402
from grainrl.factory import build_evaluator  # noqa: E402
from grainrl.grain_rules import BatesSpace  # noqa: E402
from grainrl.learned.data import GrainDataset, curve_fidelity, worldmodel_rollout_error  # noqa: E402
from grainrl.learned.envs import (SurrogateEnv, SurrogateEvaluator, WorldModelEnv, _ModelEvaluator,  # noqa: E402
                                  load_checked, make_learned_env)
from grainrl.learned.models import RFFRidgeSurrogate, load_model, normalise_curves, save_model  # noqa: E402
from grainrl.targets import TargetSampler, save_library  # noqa: E402
from grainrl.curves import normalize  # noqa: E402

SPACE = BatesSpace(n_grains=3)
CFG = {"sim": "fake", "family": "bates", "n_grains": 3, "source_root": "", "fixture": ""}


@pytest.fixture(scope="module")
def data_path(tmp_path_factory):
    d = tmp_path_factory.mktemp("learned")
    out = d / "data.npz"
    assert collect_data.main(["--sim", "fake", "--n-grains", "3", "--n-designs", "1200", "--n-trajectories", "40",
                              "--walk-length", "12", "--workers", "1", "--out", str(out)]) == 0
    return out


@pytest.fixture(scope="module")
def surrogate_dir(data_path, tmp_path_factory):
    out = tmp_path_factory.mktemp("surr") / "s"
    assert train_surrogate.main(["--data", str(data_path), "--out", str(out), "--kind", "ridge"]) == 0
    return out


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    path = tmp_path_factory.mktemp("lib") / "lib.npz"
    sim, rng, curves, params = FakeSim(SPACE), np.random.default_rng(5), [], []
    for _ in range(140):
        p = SPACE.sample(rng)
        r = sim.run(p)
        if r.valid:
            curves.append(normalize(r.t, r.f))
            params.append(p)
    save_library(path, curves, np.array(params), {"space": {"family": "bates"}})
    return path


def test_dataset_roundtrip_and_splits(data_path):
    ds = GrainDataset.load(data_path)
    assert ds.C.shape[1] == ds.K == 128 and ds.P.shape[1] == SPACE.n_params
    assert np.allclose(ds.C[ds.ok].max(axis=1), 1.0)
    sp = ds.splits(0)
    for part in sp.values():
        a, b, c = map(set, (part["train"], part["val"], part["test"]))
        assert not (a & b) and not (a & c) and not (b & c)
    assert ds.digest() == GrainDataset.load(data_path).digest()
    # every stored transition is one the environment can take: design after the edit obeys the rules
    p_next, c_prev, c_next, act = ds.transitions(np.arange(len(ds.TP)))
    assert len(p_next) > 100 and all(not SPACE.violations(p) for p in p_next[:200])


def test_surrogate_fits_and_roundtrips(data_path, surrogate_dir, tmp_path):
    ds = GrainDataset.load(data_path)
    m = load_model(surrogate_dir)
    meta = json.loads((surrogate_dir / "meta.json").read_text())
    assert meta["test_fidelity"]["max_error_mean"] < meta["mean_curve_fidelity"]["max_error_mean"]   # beats the mean curve
    P, C = ds.design_arrays(ds.splits(0)["designs"]["test"])
    again = save_model(m, tmp_path / "copy", {"family": "bates"}) and load_model(tmp_path / "copy")
    assert np.allclose(m.predict(P), again.predict(P))
    assert np.allclose(m.predict(P).max(axis=1), 1.0)


def test_surrogate_evaluator_matches_interface(surrogate_dir, library):
    m = load_model(surrogate_dir)
    ev = SurrogateEvaluator(m, SPACE)
    t = TargetSampler(library).fixed_set("val", "L1", 1)[0]
    c = ev.evaluate(t, SPACE.center())
    assert c.valid and 0 <= c.raw_max_error <= 1 and ev.real_runs == 0
    assert not ev.evaluate(t, np.full(SPACE.n_params, 1.5)).valid        # rule violation rejected


def test_envs_run_and_record_real_check(surrogate_dir, library, tmp_path):
    rng = np.random.default_rng(0)
    real_ev, _ = build_evaluator(CFG)
    cfg = {**CFG, "library": str(library), "train_env": "surrogate", "model_path": str(surrogate_dir),
           "env": {"max_edits": 6, "steps": [0.1, 0.025]}}
    env = make_learned_env(cfg, rank=1)
    assert isinstance(env, SurrogateEnv)
    obs, _ = env.reset(seed=1)
    done, info = False, {}
    while not done:
        obs, r, term, trunc, info = env.step(int(rng.integers(0, env.action_space.n)))
        done = term or trunc
    s = info["episode_summary"]
    assert "real_check_max_error" in s and 0 <= s["real_check_max_error"] <= 1

    # world model env with a stand-in model: the surrogate itself as "next curve given the new design"
    class Stand:
        grid = np.linspace(0, 1, 128)
        K, D, n_actions = 128, SPACE.n_params, SPACE.n_actions((0.1, 0.025))

        def predict_next(self, P, C, A):
            return load_model(surrogate_dir).predict(P)

    start = load_model(surrogate_dir).predict(SPACE.center()[None])[0]
    wenv = WorldModelEnv(Stand(), start, _ModelEvaluator(0.05, 0.02, 0.0), SPACE, TargetSampler(library),
                         EnvConfig(max_edits=8, stop_on_success=False), real_ev=real_ev)
    wenv.reset(seed=2)
    curve0 = wenv.curve.copy()
    wenv.step(0)                                       # no-op keeps the curve exactly
    assert np.array_equal(wenv.curve, curve0)
    for _ in range(7):
        _, _, term, trunc, info = wenv.step(int(rng.integers(0, wenv.action_space.n)))
    assert trunc and "real_check_mae" in info["episode_summary"]
    wenv.reset(seed=3)
    assert np.array_equal(wenv.curve, curve0)           # every episode starts from the recorded start curve


def test_model_guards(surrogate_dir):
    wrong = BatesSpace(n_grains=4)
    with pytest.raises(ValueError, match="design variables"):
        load_checked(surrogate_dir, wrong, "surrogate", {})
    with pytest.raises(ValueError, match="expected a worldmodel"):
        load_checked(surrogate_dir, SPACE, "worldmodel", {})
    assert load_checked(surrogate_dir, SPACE, "surrogate", {}).D == SPACE.n_params


def test_rollout_error_grows_with_horizon(data_path, surrogate_dir):
    ds = GrainDataset.load(data_path)

    class Drifting:                                   # deliberately accumulates error
        def predict_next(self, P, C, A):
            return normalise_curves(C * 0.98 + 0.02 * np.roll(C, 3, axis=1))

    out = worldmodel_rollout_error(Drifting(), ds, np.arange(len(ds.TP)), horizons=(1, 10), surrogate=load_model(surrogate_dir))
    assert out["h10"]["worldmodel"]["max_error_mean"] >= out["h1"]["worldmodel"]["max_error_mean"]
    assert "surrogate" in out["h10"]


def test_screening_baseline_uses_same_real_budget(surrogate_dir, library):
    ev, space = build_evaluator(CFG)
    t = TargetSampler(library).fixed_set("val", "L1", 1)[0]
    r = surrogate_screen(ev, space, t, 11, np.random.default_rng(0), load_model(surrogate_dir), n_screen=800)
    assert ev.requests == 11 and 0 <= r["official_max_error"] <= 1
    assert len(r["trace_best_max_error"]) == 11
