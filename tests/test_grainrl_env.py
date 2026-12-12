import numpy as np
import pytest

from grainrl.baselines import evolution_search, random_edit, random_search
from grainrl.evaluation import Evaluator, FakeSim
from grainrl.grain_rules import BatesSpace
from grainrl.targets import TargetSampler, random_target, save_library, splice_targets
from grainrl.curves import normalize

SPACE = BatesSpace(n_grains=3)


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    path = tmp_path_factory.mktemp("lib") / "lib.npz"
    sim, rng, curves, params = FakeSim(SPACE), np.random.default_rng(0), [], []
    for _ in range(140):
        p = SPACE.sample(rng)
        r = sim.run(p)
        if r.valid:
            curves.append(normalize(r.t, r.f))
            params.append(p)
    save_library(path, curves, np.array(params), {"sim": "fake"})
    return path


def test_rules_and_actions():
    assert SPACE.n_params == 6
    assert SPACE.violations(SPACE.center()) == []
    assert SPACE.violations(np.full(6, 1.5))
    assert SPACE.violations(np.full(5, 0.5))
    grains = SPACE.decode(SPACE.center())
    assert len(grains) == 3 and all(g["type"] == "BATES" for g in grains)
    assert grains[0]["properties"]["coreDiameter"] < grains[0]["properties"]["diameter"]
    steps = (0.1, 0.025)
    assert SPACE.n_actions(steps) == 1 + 2 * 6 * 2
    assert np.array_equal(SPACE.apply_action(SPACE.center(), 0, steps), SPACE.center())
    q = SPACE.apply_action(SPACE.center(), 1, steps)       # var 0, up, coarse step
    assert q[0] == pytest.approx(0.6) and np.all(q[1:] == 0.5)
    top = SPACE.apply_action(np.ones(6), 1, steps)          # clipped, never leaves [0, 1]
    assert top.max() <= 1.0


def test_l3_generator_properties():
    rng = np.random.default_rng(3)
    for _ in range(200):
        t = random_target(rng)
        assert t.x[0] == 0 and t.x[-1] == 1 and np.all(np.diff(t.x) > 0)
        assert t.y.max() == pytest.approx(1.0) and t.y.min() >= 0
        if "kinds" in t.meta:
            assert 3 <= t.meta["segments"] <= 6


def test_splits_do_not_overlap_and_are_deterministic(library):
    s = TargetSampler(library, n_val=10, n_test=20)
    tr, va, te = map(set, (s.idx["train"], s.idx["val"], s.idx["test"]))
    assert not (tr & va) and not (tr & te) and not (va & te)
    a = s.fixed_set("test", "L2", 4)
    b = TargetSampler(library, n_val=10, n_test=20).fixed_set("test", "L2", 4)
    assert all(np.array_equal(x.y, y.y) for x, y in zip(a, b))
    l1 = s.fixed_set("test", "L1", 2)[0]
    sp = splice_targets(l1, l1, np.random.default_rng(0), "x")
    assert sp.x[0] == 0 and sp.x[-1] == 1 and sp.y.max() == pytest.approx(1.0)


def test_environment_contract_and_reward(library):
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env
    from grainrl.env import EnvConfig, GrainEditEnv
    sampler = TargetSampler(library, n_val=10, n_test=20)
    env = GrainEditEnv(Evaluator(FakeSim(SPACE)), SPACE, sampler, EnvConfig(max_edits=12))
    check_env(env, skip_render_check=True)
    env.reset(seed=0)
    total, done, info = 0.0, False, {}
    rng = np.random.default_rng(0)
    while not done:
        obs, r, te, tr, info = env.step(int(rng.integers(env.action_space.n)))
        assert r >= 0 and np.all(np.isfinite(obs)) and env.observation_space.contains(obs)
        total += r
        done = te or tr
    s = info["episode_summary"]
    assert s["steps"] <= 12 and len(s["trace_best_max_error"]) == s["steps"] + 1
    assert all(b <= a + 1e-12 for a, b in zip(s["trace_best_max_error"], s["trace_best_max_error"][1:]))
    assert total <= 1.0 + 1e-9                    # at most "all of the initial error removed" (no bonus)
    assert s["final_max_error"] <= s["initial_max_error"] + 1e-12


def test_exact_design_passes_and_baselines_run(library):
    ev = Evaluator(FakeSim(SPACE))
    s = TargetSampler(library, n_val=10, n_test=20)
    t = s.fixed_set("test", "L1", 1)[0]
    assert ev.evaluate(t, t.params).passed
    for fn in (random_search, evolution_search, random_edit):
        out = fn(ev, SPACE, t, 25, np.random.default_rng(1))
        assert 0 <= out["final_max_error"] <= 1 and len(out["trace_best_max_error"]) <= 25


# ------------------------------------------------------------------ variable grain count
def test_variable_count_bates_space_switches_grains_on_and_off():
    from grainrl.grain_rules import VarBatesSpace, make_space
    sp = make_space("bates_var", 4)
    steps = (0.1, 0.025)
    assert isinstance(sp, VarBatesSpace) and sp.n_params == 12 and sp.rules_version == "bates_var-v1"
    assert make_space("bates_var").n_grains == 6
    c = sp.center()
    assert sp.violations(c) == [] and len(sp.decode(c)) == 4          # start: every slot on
    assert sp.n_actions(steps) == 1 + 2 * 8 * 2 + 4
    q = sp.apply_action(c, 1, steps)                                   # ordinary edit: slot 0 core, up
    assert q[0] == pytest.approx(0.6) and np.array_equal(q[1:], c[1:])
    first_toggle = 1 + 2 * 8 * 2
    off = sp.apply_action(c, first_toggle + 1, steps)                  # switch slot 1 off
    assert off[9] == 0.0 and np.array_equal(np.delete(off, 9), np.delete(c, 9))
    grains = sp.decode(off)
    assert len(grains) == 3 and list(sp.active(off)) == [True, False, True, True]
    assert np.array_equal(sp.apply_action(off, first_toggle + 1, steps), c)   # and on again
    none = c.copy()
    none[8:] = 0.0
    assert sp.violations(none) == ["no grain switched on"]
    # a switched-off slot does not influence the result; a switched-on one does
    sim = FakeSim(sp)
    changed = off.copy()
    changed[1], changed[5] = 0.9, 0.1
    assert np.array_equal(sim.run(off).f, sim.run(changed).f)
    assert not np.array_equal(sim.run(off).f, sim.run(c).f)
    # the count is read from the on values alone (>= 0.5), so any point of the unit cube decodes
    rng = np.random.default_rng(0)
    for p in (sp.sample(rng) for _ in range(500)):
        assert len(sp.decode(p)) == int((p[8:] >= 0.5).sum())


def test_variable_count_environment_runs(tmp_path):
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env
    from grainrl.factory import make_env
    from grainrl.grain_rules import make_space
    sp, rng, curves, params = make_space("bates_var", 3), np.random.default_rng(0), [], []
    sim = FakeSim(sp)
    for _ in range(140):
        p = sp.sample(rng)
        r = sim.run(p)
        if r.valid:
            curves.append(normalize(r.t, r.f))
            params.append(p)
    lib = tmp_path / "lib.npz"
    save_library(lib, curves, np.array(params), {"space": sp.describe()})
    env = make_env({"sim": "fake", "library": str(lib), "family": "bates_var", "n_grains": 3, "seed": 0,
                    "env": {"max_edits": 12}})
    check_env(env, skip_render_check=True)
    env.reset(seed=0)
    assert env.action_space.n == sp.n_actions(env.cfg.steps)
    for a in range(env.action_space.n - 3, env.action_space.n):       # switch all three slots off
        obs, r, te, tr, _ = env.step(a)
        assert np.all(np.isfinite(obs))
    assert env.n_invalid == 1 and len(sp.decode(env.p)) == 1          # the last switch-off is rejected


# ------------------------------------------------------------------ finocyl family
def test_finocyl_space_is_valid_by_construction_and_decodes():
    from grainrl.grain_rules import FinocylSpace, make_space
    sp = make_space("finocyl")
    assert isinstance(sp, FinocylSpace) and sp.n_params == 4 * 2 + 1 and sp.rules_version == "finocyl-v1"
    rng = np.random.default_rng(0)
    corners = [np.zeros(sp.n_params), np.ones(sp.n_params)]
    for p in corners + [sp.sample(rng) for _ in range(3000)]:
        assert sp.violations(p) == []
        d = sp.decode(p)
        assert len(d) == 2 and all(g["type"] == "Finocyl" for g in d)
        fins = {g["properties"]["numFins"] for g in d}
        assert len(fins) == 1 and 3 <= fins.pop() <= 8
        for g in d:
            q = g["properties"]
            assert q["finLength"] > 0 and q["finWidth"] > 0
            assert q["coreDiameter"] + 2 * q["finLength"] < q["diameter"]
    assert {sp.num_fins(np.r_[np.zeros(8), x]) for x in np.linspace(0, 1, 101)} == {3, 4, 5, 6, 7, 8}
    assert sp.violations(np.full(9, 1.2)) and sp.violations(np.full(8, 0.5))
    q = sp.apply_action(sp.center(), 1, (0.1, 0.025))
    assert q[0] == pytest.approx(0.6) and np.array_equal(q[1:], sp.center()[1:])


def test_make_space_rejects_unknown_family_and_factory_checks_library(library):
    from grainrl.factory import make_env
    from grainrl.grain_rules import make_space
    with pytest.raises(ValueError):
        make_space("moon")
    cfg = {"sim": "fake", "library": str(library), "family": "bates", "n_grains": 3, "seed": 0}
    assert make_env(cfg).space.n_params == 6                     # matches the 3-grain library
    with pytest.raises(ValueError, match="another design space"):
        make_env({**cfg, "n_grains": 4})                         # 8 variables vs 6 in the library
    with pytest.raises(ValueError, match="fake simulator"):
        make_env({**cfg, "family": "finocyl", "n_grains": 3})


def test_library_family_label_from_older_versions_is_accepted(library, tmp_path):
    """Libraries written before the family label was lower-cased ('BATES stack') must still load."""
    import json
    from grainrl.factory import make_env
    z = dict(np.load(library, allow_pickle=False))
    meta = json.loads(str(z["meta"]))
    meta["space"] = {"family": "BATES stack"}
    z["meta"] = json.dumps(meta)
    old = tmp_path / "old_lib.npz"
    np.savez_compressed(old, **z)
    cfg = {"sim": "fake", "library": str(old), "family": "bates", "n_grains": 3, "seed": 0}
    assert make_env(cfg).space.n_params == 6


def test_design_for_target_script_matches_compare_csv(library, tmp_path):
    """Custom target in odd units -> design.json + result.csv, and the reported errors equal compare_csv's."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    from grainrl.curves import compare_curves, read_csv_curve
    run = tmp_path / "run"
    run.mkdir()
    cfg = {"sim": "fake", "library": str(library), "family": "bates", "n_grains": 3, "seed": 0, "blur": 0.0,
           "env": {"max_edits": 8}}
    (run / "config.json").write_text(json.dumps({"config": cfg}))
    tgt = tmp_path / "my target.csv"
    tt = np.linspace(0, 3.7, 40)
    tgt.write_text("time,value\n" + "\n".join(f"{a},{b}" for a, b in zip(tt, 850 * (1.2 - 0.3 * tt / 3.7))))
    root = Path(__file__).resolve().parents[1]
    p = subprocess.run([sys.executable, str(root / "scripts" / "design_for_target.py"), "--run-dir", str(run),
                        "--target-csv", str(tgt), "--which", "random"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    out = run / "design-my target"
    d = json.loads((out / "design.json").read_text())
    assert d["family"] == "bates" and d["simulations_used"] <= 9 and len(d["openmotor_grains"]) == 3
    tt_, tv_ = read_csv_curve(tgt)
    rt_, rv_ = read_csv_curve(out / "result.csv")
    again = compare_curves(tt_, tv_, rt_, rv_)
    assert again["max_error"] == pytest.approx(d["official"]["max_error"])
    assert again["mae"] == pytest.approx(d["official"]["mae"])
    assert (out / "comparison.png").stat().st_size > 1000
    bad = tmp_path / "bad.csv"
    bad.write_text("t,v\n0,1\n")
    q = subprocess.run([sys.executable, str(root / "scripts" / "design_for_target.py"), "--run-dir", str(run),
                        "--target-csv", str(bad), "--which", "random"], capture_output=True, text=True)
    assert q.returncode == 2


def test_ric_export_and_drawing_roundtrip(tmp_path):
    from grainrl.draw import draw_design
    from grainrl.grain_rules import FinocylSpace
    from grainrl.ric_export import write_ric
    import yaml
    fixture = {"grains": [{"type": "BATES", "properties": {}}], "nozzle": {"throat": 0.01},
               "propellant": {"name": "x", "density": 1700, "tabs": []},
               "config": {"mapDim": 750, "igniterPressure": 1.0}}
    for space in (BatesSpace(n_grains=3), FinocylSpace(n_grains=2)):
        grains = space.decode(space.center())
        ric = write_ric(tmp_path / f"{space.family}.ric", fixture, grains)
        text = ric.read_text(encoding="utf-8")
        assert "uilib.fileIO.fileTypes" in text and "igniterPressure" not in text
        back = yaml.safe_load(yaml.serialize(next(v for k, v in yaml.compose(text).value if k.value == "data")))
        assert back["grains"] == grains and back["nozzle"] == fixture["nozzle"]
        draw_design(grains, tmp_path / f"{space.family}.png")
        assert (tmp_path / f"{space.family}.png").stat().st_size > 5000


def test_multi_step_moves_every_variable(library):
    pytest.importorskip("gymnasium")
    from grainrl.env import EnvConfig, GrainEditEnv
    env = GrainEditEnv(Evaluator(FakeSim(SPACE)), SPACE, TargetSampler(library, n_val=10, n_test=20),
                       EnvConfig(max_edits=3, multi_step=0.1))
    env.reset(seed=0)
    assert env.action_space.shape == (SPACE.n_params,)
    env.step(np.full(SPACE.n_params, 2.0))            # clipped to +1 -> +0.1 on every variable
    assert env.last_invalid or np.allclose(env.p, 0.6)


def test_multi_step_limit_shrinks(library):
    pytest.importorskip("gymnasium")
    from grainrl.env import EnvConfig, GrainEditEnv
    env = GrainEditEnv(Evaluator(FakeSim(SPACE)), SPACE, TargetSampler(library, n_val=10, n_test=20),
                       EnvConfig(max_edits=3, multi_step=0.1, multi_step_end=0.02, stop_on_success=False))
    env.reset(seed=0)
    moves = []
    for _ in range(3):
        before = env.p.copy()
        env.step(np.full(SPACE.n_params, 1.0))
        moves.append(float(np.max(env.cand_params[-1] - before)))
    assert moves == pytest.approx([0.1, 0.06, 0.02])


# ------------------------------------------------------------------ mixed families
def test_mixed_space_gives_every_grain_its_own_family():
    from grainrl.grain_rules import MIXED_FAMILIES, MixedSpace, make_space
    sp = make_space("mixed")
    assert isinstance(sp, MixedSpace) and sp.n_params == 24 and sp.rules_version == "mixed-v1"
    assert sp.family_names(sp.center()) == ["BATES"] * 4
    k = len(MIXED_FAMILIES)
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(200):
        p = rng.random(sp.n_params)
        assert sp.violations(p) == []
        grains = sp.decode(p)
        assert [g["type"] for g in grains] == sp.family_names(p)
        for g in grains:
            pr = g["properties"]
            assert 0.5 * sp.base_length <= pr["length"] <= 1.5 * sp.base_length
            assert all(v >= 0 or name == "slotOffset" for name, v in pr.items() if isinstance(v, float))
            for name in ("coreDiameter", "forwardCoreDiameter", "aftCoreDiameter"):
                assert pr.get(name, 0.0) < sp.diameter
            seen.add(g["type"])
    assert seen == set(MIXED_FAMILIES)
    p = sp.center()
    p[1] = (MIXED_FAMILIES.index("Star Grain") + 0.5) / k
    assert sp.family_names(p)[1] == "Star Grain" and sp.decode(p)[1]["properties"]["numPoints"] in range(3, 9)


def test_mixed_designs_can_be_drawn(tmp_path):
    from grainrl.draw import draw_design
    from grainrl.grain_rules import MIXED_FAMILIES, make_space
    sp = make_space("mixed", len(MIXED_FAMILIES))
    p = sp.center()
    p[: sp.n_grains] = (np.arange(len(MIXED_FAMILIES)) + 0.5) / len(MIXED_FAMILIES)
    out = tmp_path / "mixed.png"
    draw_design(sp.decode(p), out)
    assert out.stat().st_size > 0


def test_episode_summary_records_every_edit(library):
    pytest.importorskip("gymnasium")
    import json
    from grainrl.env import EnvConfig, GrainEditEnv
    env = GrainEditEnv(Evaluator(FakeSim(SPACE)), SPACE, TargetSampler(library, n_val=10, n_test=20),
                       EnvConfig(max_edits=5, multi_step=0.1, stop_on_success=False))
    env.reset(seed=0)
    start = env.p.copy()
    info = {}
    for k in range(5):
        *_, info = env.step(np.full(SPACE.n_params, 1.0 if k % 2 == 0 else -0.5))
    s = info["episode_summary"]
    assert len(s["edits"]) == 6 and len(s["edit_curves"]) == 6          # start design + 5 edits
    assert s["edits"][0]["params"] == pytest.approx(list(start)) and s["edits"][0]["valid"]
    assert s["edits"][1]["params"] == pytest.approx(list(start + 0.1))
    assert min(e["max_error"] for e in s["edits"] if e["valid"]) == pytest.approx(s["final_max_error"], abs=1e-5)
    assert all(c is None or len(c) == 101 for c in s["edit_curves"]) and s["edit_curves"][0] is not None
    json.dumps(s)                                                        # must be writable to the episode log
