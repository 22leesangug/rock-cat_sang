"""Combine several runs (e.g. different training seeds) into one table: mean [min - max] over runs.

    python scripts/aggregate.py --which best results/ppo-*-s0 results/ppo-*-s1 results/ppo-*-s2 --out results/summary.md

Reads <run>/eval-<which>/summary.json written by scripts/evaluate.py. Rules the script enforces:
  * the same run given twice (as `a` and `./a`, through a symlink, or as a copied folder with the same run_id)
    is an error, never averaged twice; different runs that merely share a relative path are fine
  * runs whose evaluation settings differ (budget, tolerances, blur, test targets ...) are not averaged
    unless --allow-mismatch is given (the table then carries a warning)
  * every cell shows how many runs had a defined value: no suffix = all runs, "(1/3)" = only 1 of 3
If runs were trained in different environments (real simulator / surrogate / world model, recorded as
`train_env` in config.json) the PPO rows are labelled ppo[real], ppo[surrogate], ppo[worldmodel].

Baselines use fixed seeds and the same test targets in every run, so their numbers are identical across
runs; only the PPO rows are expected to vary with the training seed. Test targets are identical across
runs only if --split-seed and the target library are the same.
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


def find_duplicates(runs: list[Path], summaries: list[dict]) -> list[str]:
    """The same training run given twice.

    Identity is the run_id issued by train_ppo.py (a random id stored in config.json and copied into every
    evaluation summary), so two different runs that happen to share a relative path on different PCs are NOT
    confused, while a copied folder is caught. The same folder under two spellings is always caught. Only for
    summaries from before run_ids existed, equal recorded run_dir values count as a copy (old behaviour)."""
    problems = []
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            if runs[i].resolve() == runs[j].resolve():
                problems.append(f"{runs[i]} and {runs[j]} are the same folder ({runs[i].resolve()})")
                continue
            idi, idj = summaries[i].get("run_id"), summaries[j].get("run_id")
            if idi and idj:
                if idi == idj:
                    problems.append(f"{runs[i]} and {runs[j]} have the same run_id ({idi[:8]}...): one is a copy of the other")
            else:
                ri, rj = summaries[i].get("run_dir"), summaries[j].get("run_dir")
                if ri and ri == rj:
                    problems.append(f"{runs[i]} and {runs[j]} were evaluated from the same run folder ({ri}) and have no "
                                    "run_id (older evaluation); if they are different runs, re-run evaluate.py")
    return problems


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


def train_env_of(run: Path) -> str:
    f = run / "config.json"
    if not f.exists():
        return "real"
    return json.loads(f.read_text(encoding="utf-8")).get("config", {}).get("train_env", "real")


def relabel(summaries: list[dict], runs: list[Path]) -> list[dict]:
    """ppo -> ppo[<train_env>] when the runs were trained in different environments."""
    envs = [train_env_of(r) for r in runs]
    if len(set(envs)) <= 1:
        return summaries
    out = []
    for s, te in zip(summaries, envs):
        levels = {lv: {(f"ppo[{te}]" if m == "ppo" else m): v for m, v in ms.items()} for lv, ms in s["levels"].items()}
        out.append({**s, "levels": levels})
    return out


def cell(rows: list[dict], key: str, fmt: str, extra: str = "") -> str:
    v = [r[key] for r in rows if r.get(key) is not None]
    n, total = len(v), len(rows)
    if not v:
        return f"n/a (0/{total})"
    text = f"{fmt.format(np.mean(v))} [{fmt.format(min(v))} - {fmt.format(max(v))}]"
    if n < total:
        text += f" ({n}/{total})"
    return text + extra


def gap_extra(rows: list[dict]) -> str:
    """How many individual targets back the gap number (it is undefined where the reference found no improvement)."""
    defined = sum(r.get("n_gap_defined", 0) for r in rows)
    total = sum(r.get("n_targets", 0) for r in rows)
    return f" [targets {defined}/{total}]" if total and defined < total else ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--which", default="best")
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-mismatch", action="store_true",
                    help="average runs even though their evaluation settings differ (a warning is printed in the table)")
    a = ap.parse_args(argv)

    runs = [Path(r) for r in a.runs]
    summaries = []
    for r in runs:
        f = r / f"eval-{a.which}" / "summary.json"
        if not f.exists():
            raise SystemExit(f"missing {f}; run scripts/evaluate.py first")
        summary = json.loads(f.read_text(encoding="utf-8"))
        for level, methods in summary["levels"].items():
            for method, metrics in methods.items():
                rate = metrics.get("pass_rate_official")
                if rate is None:
                    continue
                if type(rate) not in (int, float) or not 0 <= rate <= 1:
                    raise SystemExit(f"{f}: {level}.{method}.pass_rate_official must be between 0 and 1, got {rate!r}")
        summaries.append(summary)

    dup = find_duplicates(runs, summaries)
    if dup:
        raise SystemExit("The same run was given more than once, nothing was averaged:\n  " + "\n  ".join(dup))
    problems = check_comparable(summaries, [r.name for r in runs])
    if problems and not a.allow_mismatch:
        raise SystemExit("These runs are not comparable, nothing was averaged:\n  " + "\n  ".join(problems) +
                         "\nRe-run evaluate.py with identical settings (same --n-test, --reference-budget, --split-seed, "
                         "library, max_edits), or pass --allow-mismatch to see the table anyway.")
    summaries = relabel(summaries, runs)
    c0 = summaries[0]["comparability"]
    lines = [f"Runs: {len(summaries)} (checkpoint: {a.which}); cells are mean [min - max] over runs. "
             "A suffix (n/N) means only n of N runs had a defined value; no suffix = all runs.", ""]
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
            cells = [cell(rows, key, fmt, gap_extra(rows) if key == "mean_gap_closed" else "")
                     for key, _, fmt in COLUMNS]
            lines.append(f"| {m} | {len(rows)} | " + " | ".join(cells) + " |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
