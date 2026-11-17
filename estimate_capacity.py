"""Approximate runtime scenarios from measured toy PPO/world-model timing.

This is a *capacity estimate*, not a training convergence prediction.
It never executes openMotor, changes physical parameters, or optimizes a motor.

Example:
 python estimate_capacity.py --report results/timing/timing_report.json --sim-ms 1 10 100 --steps 10000 100000
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def estimate(report: dict, sim_ms: float, target_steps: int, data_steps: int):
    runs = report["runs"]
    if not runs:
        raise ValueError("Report contains no runs")
    direct_overhead = []
    surrogate_step_cost = []
    fit_cost = []
    data_prepare_cost = []
    for r in runs:
        d = r["ppo_real"]
        m = r["ppo_model"]
        direct_n = max(d["actual_steps"], 1)
        model_n = max(m["actual_steps"], 1)
        direct_env_total = d["env"].get("step_total_s", 0) + d["env"].get("reset_total_s", 0)
        direct_overhead.append(max(0.0, d["train_wall_s"] - direct_env_total) / direct_n)
        surrogate_step_cost.append(m["train_wall_s"] / model_n)
        recorded_data_n = max(r["data_collection"]["steps"], 1)
        data_env_total = r["data_collection"].get("step_total_s", 0)
        data_prepare_cost.append(max(
            0.0, r["phases"]["data_collection_s"] - data_env_total
        ) / recorded_data_n)
        fit_cost.append(r["phases"]["world_fit_and_validation_s"])
    physical_step_cost = sim_ms / 1000.0
    direct_s = target_steps * (
        physical_step_cost + statistics.mean(direct_overhead)
    )
    model_s = (
        data_steps * (physical_step_cost + statistics.mean(data_prepare_cost))
        + statistics.mean(fit_cost)
        + target_steps * statistics.mean(surrogate_step_cost)
    )
    return {
        "assumed_simulator_step_ms": sim_ms,
        "target_learning_steps": target_steps,
        "model_real_data_steps": data_steps,
        "direct_ppo_predicted_s": direct_s,
        "model_based_predicted_s": model_s,
        "ratio_model_over_direct": model_s / direct_s if direct_s > 0 else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--sim-ms", type=float, nargs="+", default=[1.0, 10.0, 100.0])
    p.add_argument("--steps", type=int, nargs="+", default=[10000, 100000])
    p.add_argument("--data-steps", type=int, default=1000)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.data_steps <= 0 or min(args.sim_ms) < 0 or min(args.steps) <= 0:
        p.error("steps/data_steps must be positive and sim-ms >= 0")
    data = json.loads(args.report.read_text(encoding="utf-8"))
    cases = [
        estimate(data, ms, steps, args.data_steps)
        for ms in args.sim_ms for steps in args.steps
    ]
    report = {
        "warning": (
            "Illustrative linear extrapolation from short toy Pendulum runs, "
            "NOT an openMotor or convergence estimate. Assumes exactly "
            "data_steps real samples, no model retraining, no errors, "
            "no evaluation or warm-up, unchanged policy networks and "
            "no changing per-step costs. NEVER use as proof of feasibility."
        ),
        "source_file": str(args.report),
        "cases": cases,
    }
    output = json.dumps(report, indent=2, ensure_ascii=False)
    print(output)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
