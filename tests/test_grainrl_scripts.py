import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                          capture_output=True, text=True)


def fake_run(tmp_path, name, pass_rate):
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
    (d / "eval-best" / "summary.json").write_text(json.dumps(
        {"levels": {lv: {"ppo": stat, "random_search": dict(stat, pass_rate_official=0.0)} for lv in ["L1", "L2", "L3"]}}))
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
