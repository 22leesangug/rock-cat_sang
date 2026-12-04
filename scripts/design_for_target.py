"""Give the trained policy ONE target thrust curve (CSV `time,value`) and get a design back.

    python scripts/design_for_target.py --run-dir results/ppo-<...> --target-csv my_target.csv --which best

What happens (fully automatic, no human in the loop):
  1. the CSV is normalised like every target (time -> [0, 1], height / own maximum)
  2. the policy edits the design step by step from the common start design; after every edit the
     real openMotor simulation is run and its curve is fed back to the policy (max_edits + 1 simulations)
  3. the best candidate is returned (passing first, then lower max error, then lower MAE)

Writes to <run-dir>/design-<csv name>/ :
  design.json            design variables, the decoded openMotor grains, official + configured errors
  result.csv             the simulated thrust curve of the best design (`time,value`, seconds / newtons)
  comparison.png         target vs result
  grains.png             schematic of the designed grain stack (side section + end views)
  design.ric             the motor as an openMotor file: File > Open in the openMotor GUI shows and simulates it
and prints the compare_csv.py command that reproduces the official numbers from the two CSV files.

The policy was trained on the target distribution of its run (L1/L2/L3). A custom curve that looks
very different from those is out of distribution; the result then says how close this design space
and this policy can get, not that the curve is reachable.
Run from the project root: the run's config.json stores the library path relative to it.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grainrl.curves import compare_curves, normalize, read_csv_curve  # noqa: E402
from grainrl.factory import make_env  # noqa: E402
from grainrl.rollout import run_episode  # noqa: E402
from grainrl.targets import Target  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--target-csv", required=True)
    ap.add_argument("--which", default="best", help="best | last | random (random edits, no model)")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)

    run = Path(a.run_dir)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))["config"]
    try:
        t, v = read_csv_curve(a.target_csv)
    except (OSError, ValueError) as exc:
        print(f"target CSV problem: {exc}", file=sys.stderr)
        return 2
    x, y = normalize(t, v)
    name = Path(a.target_csv).stem
    target = Target(x, y, "custom", f"custom-{name}")

    env = make_env(cfg, rank=555, split="test")
    model = None
    if a.which != "random":
        from stable_baselines3 import PPO
        model = PPO.load(run / a.which, device="cpu")
    summary = run_episode(env, target, model, np.random.default_rng(0))

    params = np.array(summary["best_params"])
    cand = env.ev.evaluate(target, params)
    sim = env.ev.simulate(params)
    if not cand.valid or not sim.valid:
        print("no valid design was found for this target", file=sys.stderr)
        return 1

    out = Path(a.out_dir) if a.out_dir else run / f"design-{name}"
    out.mkdir(parents=True, exist_ok=True)
    result_csv = out / "result.csv"
    with result_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "value"])
        w.writerows(zip(map(float, sim.t), map(float, sim.f)))

    official = compare_curves(t, v, sim.t, sim.f)            # exactly what compare_csv.py computes
    space = env.space
    (out / "design.json").write_text(json.dumps({
        "target_csv": str(a.target_csv), "checkpoint": a.which, "family": space.family,
        "rules_version": space.rules_version, "space": space.describe(),
        "design_variables_unit_cube": [float(p) for p in params],
        "openmotor_grains": space.decode(params),
        "official": official,
        "configured_metric": {"max_error": cand.max_error, "mae": cand.mae, "passed": bool(cand.passed),
                              "blur": cfg.get("blur", 0.0)},
        "simulations_used": summary["steps"] + 1,
        "initial_max_error": summary["initial_max_error"],
        "best_max_error_trace": summary["trace_best_max_error"],
        "note": "simulation-only result; physical validity has not been checked",
    }, indent=2), encoding="utf-8")

    from grainrl.draw import draw_design
    grains = space.decode(params)
    draw_design(grains, out / "grains.png", f"design for {name}")
    if cfg.get("fixture") and Path(cfg["fixture"]).exists():
        from grainrl.om_sim import load_fixture_data
        from grainrl.ric_export import write_ric
        write_ric(out / "design.ric", load_fixture_data(cfg["fixture"]), grains)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(x, y, "k", lw=2, label="target")
    rx, ry = normalize(sim.t, sim.f)
    ax.plot(rx, ry, "C3", lw=1.6, label="designed (openMotor)")
    ax.set_xlabel("progress")
    ax.set_ylabel("thrust / own maximum")
    ax.set_title(f"{name}: max error {official['max_error']:.3f}, MAE {official['mae']:.3f}")
    ax.set_ylim(0, 1.1)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=140)

    print(json.dumps({"official": official, "simulations_used": summary["steps"] + 1}, indent=2))
    print(f"\nsaved to {out}")
    print(f"reproduce: python compare_csv.py {a.target_csv} {result_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
