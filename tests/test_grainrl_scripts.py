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


def fake_run(tmp_path, name, pass_rate, comp=None, legacy=False):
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
            "mean_final_max_error": 0.3}
    summary = {"levels": {lv: {"ppo": stat, "random_search": dict(stat, pass_rate_official=0.0)}
                          for lv in ["L1", "L2", "L3"]}}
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
