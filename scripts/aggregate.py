"""Combine several runs (e.g. different training seeds) into one table: mean [min - max] over runs.

    python scripts/aggregate.py --which best results/ppo-*-s0 results/ppo-*-s1 results/ppo-*-s2 --out results/summary.md

Reads <run>/eval-<which>/summary.json written by scripts/evaluate.py. Baselines use fixed seeds
and the same test targets in every run, so their numbers are identical across runs; only the
PPO rows are expected to vary with the training seed. Test targets are identical across runs only
if --split-seed is the same.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

COLUMNS = [("pass_rate_official", "pass rate (official)", "{:.3f}"),
           ("mean_official_max_error", "max error (official)", "{:.3f}"),
           ("mean_official_mae", "MAE (official)", "{:.3f}"),
           ("mean_final_max_error", "max error (configured)", "{:.3f}"),
           ("mean_reduction_max_error", "error reduction vs start", "{:.3f}"),
           ("mean_gap_closed", "gap to reference closed", "{:.3f}")]


def check_comparable(summaries: list[dict], names: list[str]) -> list[str]:
    """Differences in the settings that decide what a success rate means; empty = comparable."""
    comps = []
    for s, n in zip(summaries, names):
        if "comparability" not in s:
            raise SystemExit(f"{n}: summary.json has no 'comparability' block (written by an older evaluate.py); "
                             "run scripts/evaluate.py again with the current version")
        comps.append(s["comparability"])
    problems = []
    for key in sorted({k for c in comps for k in c}):
        values = [json.dumps(c.get(key), sort_keys=True) for c in comps]
        if len(set(values)) > 1:
            shown = ", ".join(f"{n}={v.strip(chr(34))[:12] + '...' if key == 'test_targets_sha256' else v}"
                              for n, v in zip(names, values))
            problems.append(f"{key}: {shown}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--which", default="best")
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-mismatch", action="store_true",
                    help="average runs even though their evaluation settings differ (a warning is printed in the table)")
    a = ap.parse_args(argv)

    summaries = []
    for r in a.runs:
        f = Path(r) / f"eval-{a.which}" / "summary.json"
        if not f.exists():
            raise SystemExit(f"missing {f}; run scripts/evaluate.py first")
        summaries.append(json.loads(f.read_text(encoding="utf-8")))

    problems = check_comparable(summaries, [Path(r).name for r in a.runs])
    if problems and not a.allow_mismatch:
        raise SystemExit("These runs are not comparable, nothing was averaged:\n  " + "\n  ".join(problems) +
                         "\nRe-run evaluate.py with identical settings (same --n-test, --reference-budget, --split-seed, "
                         "library, max_edits), or pass --allow-mismatch to see the table anyway.")
    c0 = summaries[0]["comparability"]
    lines = [f"Runs: {len(summaries)} (checkpoint: {a.which}); cells are mean [min - max] over runs.", ""]
    if problems:
        lines += ["**WARNING: runs differ in evaluation settings, so these averages mix different problems:**"] + \
                 [f"- {p}" for p in problems] + [""]
    else:
        lines += [f"Same conditions in every run: {c0['budget_evaluations']} candidate evaluations per target, "
                  f"{c0['n_test_per_level']} test targets per level (sha256 {c0['test_targets_sha256'][:12]}), "
                  f"tolerances {c0['tolerances']}, {c0['family']} x{c0['n_grains']}, blur {c0['blur']}.", ""]
    for lv in ["L1", "L2", "L3"]:
        methods = sorted({m for s in summaries for m in s["levels"].get(lv, {})})
        if not methods:
            continue
        lines += [f"### {lv}", "", "| method | n runs | " + " | ".join(c[1] for c in COLUMNS) + " |",
                  "|---|---:|" + "---:|" * len(COLUMNS)]
        for m in methods:
            rows = [s["levels"][lv][m] for s in summaries if m in s["levels"].get(lv, {})]
            cells = []
            for key, _, fmt in COLUMNS:
                v = [r[key] for r in rows if r.get(key) is not None]
                cells.append("n/a" if not v else f"{fmt.format(np.mean(v))} [{fmt.format(min(v))} - {fmt.format(max(v))}]")
            lines.append(f"| {m} | {len(rows)} | " + " | ".join(cells) + " |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
