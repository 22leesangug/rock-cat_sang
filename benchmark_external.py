"""Benchmark a fixed, read-only external program or no-argument Python callable.

Use this to time a *pre-existing, validated* simulator example without
changing physics or training an optimizer. Separates process startup (cold
command runs) from already-imported in-process callable timings.

Examples:
  python benchmark_external.py callable --function time:time_ns --repeats 100
  python benchmark_external.py command --repeats 5 -- python -c "print('ok')"

Outputs timing statistics only, not simulator results.
"""
from __future__ import annotations

import argparse
import importlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def stats(times_s):
    a = np.asarray(times_s, dtype=np.float64)
    if a.size < 1:
        raise ValueError("No timings collected")
    return {
        "count": int(a.size),
        "mean_ms": float(1000.0 * a.mean()),
        "median_ms": float(1000.0 * np.median(a)),
        "p95_ms": float(1000.0 * np.percentile(a, 95)),
        "max_ms": float(1000.0 * a.max()),
        "total_s": float(a.sum()),
    }


def bench_callable(name, warmup, repeats):
    if ":" not in name:
        raise ValueError("Callable must look like 'module:function'")
    mod_name, func_name = name.split(":", 1)
    t0 = time.perf_counter()
    module = importlib.import_module(mod_name)
    fn = module
    for part in func_name.split("."):
        fn = getattr(fn, part)
    if not callable(fn):
        raise TypeError("Requested object is not callable")
    import_s = time.perf_counter() - t0
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return {
        "mode": "in_process_callable", "function": name,
        "import_s": import_s, "warmup_calls": warmup, "timings": stats(times),
    }


def bench_command(command, repeats, timeout):
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise ValueError("Provide a command after --")
    times = []
    failed = 0
    samples = []
    for i in range(repeats):
        start = time.perf_counter()
        try:
            p = subprocess.run(
                command, capture_output=True, text=False, timeout=timeout,
                check=False,
            )
            elapsed = time.perf_counter() - start
            times.append(elapsed)
            if p.returncode != 0:
                failed += 1
            samples.append({
                "iteration": i + 1,
                "return_code": p.returncode,
                "stdout_bytes": len(p.stdout),
                "stderr_bytes": len(p.stderr),
            })
        except subprocess.TimeoutExpired:
            times.append(time.perf_counter() - start)
            failed += 1
            samples.append({"iteration": i + 1, "timeout": True})
    return {
        "mode": "cold_subprocess_command",
        "command": command,
        "timeouts_or_failures": failed,
        "timings": stats(times),
        "run_metadata": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    p_call = sub.add_parser("callable")
    p_call.add_argument("--function", required=True)
    p_call.add_argument("--warmup", type=int, default=3)
    p_call.add_argument("--repeats", type=int, default=30)
    p_call.add_argument("--out", type=Path)
    p_cmd = sub.add_parser("command")
    p_cmd.add_argument("--repeats", type=int, default=5)
    p_cmd.add_argument("--timeout", type=float, default=60)
    p_cmd.add_argument("--out", type=Path)
    p_cmd.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.repeats <= 0 or getattr(args, "warmup", 0) < 0:
        parser.error("counts must be positive, warmup >= 0")
    if args.mode == "callable":
        result = bench_callable(args.function, args.warmup, args.repeats)
    else:
        if args.timeout <= 0:
            parser.error("timeout must be positive")
        result = bench_command(args.command, args.repeats, args.timeout)
    result["platform"] = platform.platform()
    result["note"] = (
        "Measures fixed code execution only. Cold subprocess timing includes "
        "process startup; callable timing excludes one-time import."
    )
    output = json.dumps(result, ensure_ascii=False, indent=2)
    print(output)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
