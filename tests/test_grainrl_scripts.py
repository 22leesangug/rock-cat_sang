import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                          capture_output=True, text=True)


COMP = {"family": "bates", "n_grains": 4, "rules_version": "bates-v1", "map_dim": None, "blur": 0.02,
        "checkpoint": "best", "budget_evaluations": 41, "tolerances": {"max_error": 0.05, "mae": 0.02},
        "n_test_per_level": 64, "reference_budget": 600, "generator_version": "v1",
        "test_targets_sha256": "a" * 64}


def fake_run(tmp_path, name, pass_rate, comp=None, legacy=False, gap=0.5, train_env=None, run_id=True, recorded_dir=None):
    d = tmp_path / name
    (d / "eval-best").mkdir(parents=True)
    with (d / "train_log.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timesteps", "level", "initial_max_error", "final_max_error", "final_mae", "final_passed", "n_invalid"])
        for i in range(60):
            w.writerow([i * 100, ["L1", "L2", "L3"][i % 3], 0.9, 0.9 - i / 100, 0.2, int(i > 50), 0])
    with (d / "val_log.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timesteps", "max_error", "mae", "pass_rate", "score"])
        for i in range(4):
            w.writerow([i * 1000, 0.9 - i * 0.1, 0.3 - i * 0.05, 0.0, 1.0])
    stat = {"pass_rate_official": pass_rate, "mean_official_max_error": 0.4, "mean_official_mae": 0.1,
            "mean_final_max_error": 0.3, "mean_reduction_max_error": 0.5, "mean_gap_closed": gap,
            "n_targets": 64, "n_gap_defined": 64 if gap is not None else 0}
    if train_env:
        (d / "config.json").write_text(json.dumps({"config": {"train_env": train_env}}))
    summary = {"run_dir": recorded_dir or str(d), "levels": {lv: {"ppo": stat, "random_search": dict(stat, pass_rate_official=0.0)}
                          for lv in ["L1", "L2", "L3"]}}
    if run_id and not legacy:
        summary["run_id"] = run_id if isinstance(run_id, str) else f"id-{name}"
    if not legacy:
        summary["comparability"] = dict(COMP, **(comp or {}))
    (d / "eval-best" / "summary.json").write_text(json.dumps(summary))
    return d


def test_plot_training_and_aggregate(tmp_path):
    a, b = fake_run(tmp_path, "r0", 0.1), fake_run(tmp_path, "r1", 0.3)
    p = run("plot_training.py", "--run-dir", a, "--window", 10)
    assert p.returncode == 0, p.stderr
    assert (a / "training_curves.png").stat().st_size > 1000
    out = tmp_path / "t.md"
    p = run("aggregate.py", a, b, "--out", out)
    assert p.returncode == 0, p.stderr
    text = out.read_text()
    assert "0.200 [0.100 - 0.300]" in text and "random_search" in text and "### L3" in text


def test_aggregate_reports_missing_summary(tmp_path):
    p = run("aggregate.py", tmp_path / "nope")
    assert p.returncode != 0 and "evaluate.py" in (p.stderr + p.stdout)


def test_reference_gap_and_reduction():
    import importlib.util
    spec = importlib.util.spec_from_file_location("evaluate_script", ROOT / "scripts" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def row(method, final, trace0=0.8, tid="t1"):
        return {"method": method, "target_id": tid, "level": "L3", "final_max_error": final,
                "final_mae": 0.1, "official_max_error": final, "official_mae": 0.1, "final_passed": False,
                "official_passed": False, "n_invalid": 0, "trace_best_max_error": [trace0, final]}
    rows = [row("ppo", 0.4), row("random_search", 0.6), row("reference", 0.2),
            row("ppo", 0.8, tid="t2"), row("reference", 0.8, tid="t2")]      # t2: nothing to gain
    mod.add_reference_gap(rows)
    assert rows[0]["reduction_max_error"] == 0.5 and abs(rows[0]["gap_closed"] - 0.4 / 0.6) < 1e-12
    assert abs(rows[1]["gap_closed"] - 0.2 / 0.6) < 1e-12
    assert "gap_closed" not in rows[2]                                           # the reference itself
    assert rows[3]["gap_closed"] is None                                         # undefined, not a fake 0
    s = mod.summarize([rows[0], rows[3]])
    assert s["mean_reduction_max_error"] == 0.25 and s["n_gap_defined"] == 1


def test_aggregate_refuses_runs_with_different_budgets(tmp_path):
    """8 vs 80 evaluations with 0 % vs 100 % success must not silently become a 50 % average."""
    a = fake_run(tmp_path, "r8", 0.0, comp={"budget_evaluations": 8})
    b = fake_run(tmp_path, "r80", 1.0, comp={"budget_evaluations": 80})
    out = tmp_path / "t.md"
    p = run("aggregate.py", a, b, "--out", out)
    assert p.returncode != 0 and "budget_evaluations" in (p.stderr + p.stdout) and not out.exists()
    assert "0.500" not in p.stdout
    p = run("aggregate.py", a, b, "--out", out, "--allow-mismatch")
    assert p.returncode == 0 and "WARNING" in out.read_text() and "budget_evaluations" in out.read_text()


def test_aggregate_refuses_different_test_targets_or_tolerances(tmp_path):
    base = fake_run(tmp_path, "r0", 0.1)
    other_targets = fake_run(tmp_path, "r1", 0.2, comp={"test_targets_sha256": "b" * 64})
    p = run("aggregate.py", base, other_targets)
    assert p.returncode != 0 and "test_targets_sha256" in (p.stderr + p.stdout)
    looser = fake_run(tmp_path, "r2", 0.2, comp={"tolerances": {"max_error": 0.1, "mae": 0.02}})
    p = run("aggregate.py", base, looser)
    assert p.returncode != 0 and "tolerances" in (p.stderr + p.stdout)


def test_aggregate_states_conditions_when_comparable_and_rejects_legacy_summaries(tmp_path):
    a, b = fake_run(tmp_path, "r0", 0.1), fake_run(tmp_path, "r1", 0.3)
    p = run("aggregate.py", a, b)
    assert p.returncode == 0 and "Same conditions in every run: 41 candidate evaluations" in p.stdout
    old = fake_run(tmp_path, "old", 0.2, legacy=True)
    p = run("aggregate.py", a, old)
    assert p.returncode != 0 and "comparability" in (p.stderr + p.stdout)


def test_plot_training_fails_on_empty_or_missing_logs(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    p = run("plot_training.py", "--run-dir", empty)
    assert p.returncode == 2 and "no training data" in p.stderr and not (empty / "training_curves.png").exists()
    (empty / "val_log.csv").write_text("timesteps,max_error,mae,pass_rate,score\n")
    (empty / "train_log.csv").write_text("timesteps,level,initial_max_error,final_max_error,final_mae,final_passed,n_invalid\n")
    assert run("plot_training.py", "--run-dir", empty).returncode == 2        # header only = still no data
    assert run("plot_training.py", "--run-dir", tmp_path / "missing").returncode == 2


def test_targets_digest_detects_a_different_test_set():
    import importlib.util
    import numpy as np
    from grainrl.targets import random_target
    spec = importlib.util.spec_from_file_location("evaluate_script2", ROOT / "scripts" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def make(seed):
        rng = np.random.default_rng(seed)
        return {lv: [random_target(rng, tid=f"{lv}-{k}") for k in range(3)] for lv in ["L1", "L2", "L3"]}
    assert mod.targets_digest(make(1)) == mod.targets_digest(make(1))
    assert mod.targets_digest(make(1)) != mod.targets_digest(make(2))


def test_aggregate_rejects_the_same_run_under_different_spellings(tmp_path, monkeypatch):
    import os
    a = fake_run(tmp_path, "a", 0.1)
    b = fake_run(tmp_path, "b", 0.3)
    monkeypatch.chdir(tmp_path)
    for dup in ("./a", str(a), "b/../a"):
        p = run("aggregate.py", "a", dup, b)
        assert p.returncode != 0 and "same" in (p.stderr + p.stdout), dup
    link = tmp_path / "link"
    os.symlink(a, link)
    assert run("aggregate.py", a, link).returncode != 0
    import shutil
    shutil.copytree(a, tmp_path / "copy_of_a")                       # a copy carries the original run_id
    p = run("aggregate.py", a, tmp_path / "copy_of_a")
    assert p.returncode != 0 and "copy" in (p.stderr + p.stdout)
    assert run("aggregate.py", a, b).returncode == 0


def test_aggregate_shows_how_many_runs_back_each_cell(tmp_path):
    runs = [fake_run(tmp_path, "r0", 0.1, gap=0.4), fake_run(tmp_path, "r1", 0.2, gap=None),
            fake_run(tmp_path, "r2", 0.3, gap=None)]
    p = run("aggregate.py", *runs)
    assert p.returncode == 0, p.stderr
    row = next(l for l in p.stdout.splitlines() if l.startswith("| ppo |"))
    assert "0.400 [0.400 - 0.400] (1/3) [targets 64/192]" in row     # gap defined in 1 of 3 runs
    assert "0.200 [0.100 - 0.300]" in row and "(3/3)" not in row      # full columns carry no suffix
    all_missing = [fake_run(tmp_path, f"m{i}", 0.1, gap=None) for i in range(2)]
    assert "n/a (0/2)" in run("aggregate.py", *all_missing).stdout


def test_aggregate_labels_ppo_by_training_environment(tmp_path):
    a = fake_run(tmp_path, "real0", 0.1, train_env="real")
    b = fake_run(tmp_path, "sur0", 0.3, train_env="surrogate")
    out = run("aggregate.py", a, b).stdout
    assert "| ppo[real] |" in out and "| ppo[surrogate] |" in out and "| random_search | 2 |" in out
    same = run("aggregate.py", a, fake_run(tmp_path, "real1", 0.2, train_env="real")).stdout
    assert "| ppo |" in same and "ppo[" not in same


def test_same_relative_path_on_different_pcs_is_not_a_duplicate(tmp_path):
    a = fake_run(tmp_path, "pc1", 0.1, recorded_dir="results/trial", run_id="aaaa")
    b = fake_run(tmp_path, "pc2", 0.3, recorded_dir="results/trial", run_id="bbbb")
    p = run("aggregate.py", a, b)
    assert p.returncode == 0, p.stderr + p.stdout
    # an older evaluation without run_id keeps the conservative rule
    c = fake_run(tmp_path, "old1", 0.1, recorded_dir="results/trial", run_id=False)
    d = fake_run(tmp_path, "old2", 0.3, recorded_dir="results/trial", run_id=False)
    q = run("aggregate.py", c, d)
    assert q.returncode != 0 and "run_id" in (q.stderr + q.stdout)


def _fake_eval_run(tmp_path):
    import numpy as np
    from grainrl.curves import normalize
    from grainrl.evaluation import FakeSim
    from grainrl.grain_rules import BatesSpace
    from grainrl.targets import save_library
    space, sim, rng, curves, params = BatesSpace(n_grains=3), None, np.random.default_rng(0), [], []
    sim = FakeSim(space)
    for _ in range(140):
        p = space.sample(rng)
        r = sim.run(p)
        if r.valid:
            curves.append(normalize(r.t, r.f))
            params.append(p)
    lib = tmp_path / "lib.npz"
    save_library(lib, curves, np.array(params), {"space": {"family": "bates"}})
    d = tmp_path / "run"
    d.mkdir()
    cfg = {"sim": "fake", "family": "bates", "n_grains": 3, "library": str(lib), "blur": 0.0, "seed": 0,
           "split_seed": 0, "level_weights": [0.5, 0.3, 0.2], "env": {"max_edits": 5, "steps": [0.1, 0.025]}}
    (d / "config.json").write_text(json.dumps({"run_id": "x", "config": cfg}))
    return d


def test_small_evaluation_and_failed_reevaluation_keeps_previous_result(tmp_path):
    d = _fake_eval_run(tmp_path)
    p = run("evaluate.py", "--run-dir", d, "--which", "random", "--n-test", "1", "--workers", "1")  # default 4 examples, 1 target
    assert p.returncode == 0, p.stderr[-800:]
    out = d / "eval-random"
    assert (out / "examples.png").exists() and (out / "summary.json").exists()
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    bad = run("evaluate.py", "--run-dir", d, "--which", "random", "--n-test", "1", "--workers", "1",
              "--methods", "no_such_method")
    assert bad.returncode != 0
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before          # old complete result untouched
    # no scratch or backup folders left behind (the small .lock.sqlite file that guards against two
    # simultaneous evaluations is expected to stay)
    assert not [p for p in d.glob(".eval-*") if p.is_dir()]


def test_plot_training_rejects_nonpositive_window(tmp_path):
    a = fake_run(tmp_path, "w0", 0.1)
    p = run("plot_training.py", "--run-dir", a, "--window", 0)
    assert p.returncode == 2 and "window" in p.stderr
