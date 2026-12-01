"""Run the report tests, then check the CSV evaluator with known answers."""
import argparse
import csv
import json
import math
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def write_curve(path, points):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time", "value"))
        writer.writerows(points)


def error_band(value, limit, margin):
    if value < limit - margin:
        return "below"
    if value <= limit:
        return "near-pass"
    if value <= limit + margin:
        return "near-fail"
    return "above"


def main(checks, interval, patience):
    run = ROOT / "results" / ("curve-check-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    run.mkdir(parents=True)
    print(f"Results: {run}", flush=True)
    with (run / "pytest.txt").open("w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "-m", "pytest", "-q",
                                 "tests/test_grainrl_curves.py", "tests/test_report_inputs.py",
                                 "tests/test_report_recovery.py"], cwd=ROOT, stdout=log,
                                stderr=subprocess.STDOUT)
    print((run / "pytest.txt").read_text(encoding="utf-8"), flush=True)
    result.check_returncode()
    target = run / "target.csv"
    write_curve(target, [(0, 1), (1, 1)])
    start = time.monotonic()
    covered = set()
    last_new = 0
    reason = "case limit reached"
    with (run / "checks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "max_error", "mae", "expected_pass", "actual_pass", "check_ok",
                         "max_error_band", "mae_band", "distinct_pairs"))
        for i in range(checks):
            time.sleep(max(0, start + i * interval - time.monotonic()))
            rng = random.Random(i)
            depth, half_width = rng.uniform(.01, .09), rng.uniform(.1, .49)
            sample = run / f"sample-{i+1:03}.csv"
            write_curve(sample, [(0, 1), (.5-half_width, 1), (.5, 1-depth),
                                 (.5+half_width, 1), (1, 1)])
            raw = subprocess.check_output([sys.executable, "compare_csv.py", str(target),
                                           str(sample)], cwd=ROOT)
            measured = json.loads(raw)
            # The area of the triangular difference is its height times half its width.
            area = depth * half_width
            expected = depth <= .05 + 1e-9 and area <= .02 + 1e-9
            correct = (math.isclose(measured["max_error"], depth, abs_tol=1e-9)
                       and math.isclose(measured["mae"], area, abs_tol=1e-9)
                       and measured["passed"] == expected)
            case = i + 1
            pair = (error_band(depth, .05, .005), error_band(area, .02, .002))
            if pair not in covered:
                covered.add(pair)
                last_new = case
            writer.writerow((i+1, measured["max_error"], measured["mae"], expected,
                             measured["passed"], correct, *pair, len(covered)))
            stream.flush()
            print(f"[{i+1}/{checks}] {'OK' if correct else 'FAILED'} | "
                  f"max={measured['max_error']:.2%}, MAE={measured['mae']:.2%}, "
                  f"distinct pairs={len(covered)}", flush=True)
            if not correct:
                raise RuntimeError(f"Unexpected comparison result for {sample}")
            if case - max(60, last_new) >= patience:
                reason = f"no new error-band pair in the last {patience} cases"
                break
    print(f"Completed {case} curve checks: {reason}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checks", type=int, default=300, help="Maximum number of cases")
    parser.add_argument("--interval", type=float, default=12, help="Seconds between case starts")
    parser.add_argument("--patience", type=int, default=30, help="Cases without new coverage after case 60")
    args = parser.parse_args()
    if args.checks < 1 or args.patience < 1 or not math.isfinite(args.interval) or args.interval < 0:
        parser.error("Use positive checks and patience and a finite nonnegative interval.")
    main(args.checks, args.interval, args.patience)
