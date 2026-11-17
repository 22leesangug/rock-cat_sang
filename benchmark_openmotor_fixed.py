"""Time actual, unchanged openMotor simulations using an upstream .ric fixture.

No adaptive actions, geometry editing, parameter sweeps, or motor optimization.
Two measurement paths:
  direct: same Python process, load fixture once; construct Motor/run/extract
  ipc: persistent Python worker, exchange the full *unchanged* fixture and
       all returned time/force/pressure samples on stdin/stdout.

Run against a locally cloned upstream checkout with its Cython extension built.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def summary(samples):
    values = np.asarray(samples, dtype=float) * 1000
    if not len(values):
        return {"n": 0}
    return {
        "n": len(values),
        "mean_ms": float(values.mean()),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "max_ms": float(values.max()),
    }


def load_upstream_fixture(fixture: Path):
    """Extract only the 'data' node; avoid constructing legacy Python YAML tags."""
    import yaml
    from yaml.nodes import MappingNode, ScalarNode

    raw = fixture.read_text(encoding="utf-8")
    root = yaml.compose(raw)
    if not isinstance(root, MappingNode):
        raise ValueError("Expected an openMotor .ric YAML mapping")
    data_node = next(
        (value for key, value in root.value
         if isinstance(key, ScalarNode) and key.value == "data"), None
    )
    if not isinstance(data_node, MappingNode):
        raise ValueError("Expected an openMotor .ric 'data' mapping")
    data = yaml.safe_load(yaml.serialize(data_node))
    if not isinstance(data, dict) or not {
        "grains", "nozzle", "propellant", "config"
    }.issubset(data):
        raise ValueError("Unexpected .ric motor data schema")
    return data


def get_engine(source_root: Path):
    source_root = source_root.resolve()
    if not (source_root / "motorlib" / "motor.py").is_file():
        raise FileNotFoundError(f"openMotor source missing at {source_root}")
    sys.path.insert(0, str(source_root))
    started = time.perf_counter()
    try:
        from motorlib.motor import Motor
    except ImportError as exc:
        raise RuntimeError(
            "Unable to import openMotor motorlib. Install required dependencies "
            "and build the Cython extension with 'python setup.py build_ext --inplace' "
            "inside the upstream checkout."
        ) from exc
    return Motor, time.perf_counter() - started


def simulate_fixed(motor_cls, original_data):
    """One full fresh-motor evaluation of the fixed upstream fixture."""
    t0 = time.perf_counter()
    safe_data = copy.deepcopy(original_data)
    t1 = time.perf_counter()
    motor = motor_cls(safe_data)
    t2 = time.perf_counter()
    result = motor.runSimulation()
    t3 = time.perf_counter()

    # Return channels rather than a tiny summary so IPC measures real output size.
    channels = {}
    for key in ("time", "force", "pressure"):
        channels[key] = list(result.channels[key].getData())
    payload = {
        "success": bool(result.success),
        "alert_count": len(result.alerts),
        "channels": channels,
    }
    t4 = time.perf_counter()
    timings = {
        "input_copy_s": t1 - t0,
        "object_build_s": t2 - t1,
        "simulation_s": t3 - t2,
        "result_extract_s": t4 - t3,
        "total_s": t4 - t0,
    }
    if not payload["success"]:
        raise RuntimeError("openMotor returned success=False on an unchanged fixture")
    if len(channels["time"]) == 0:
        raise RuntimeError("openMotor did not produce time samples")
    return payload, timings


def fingerprint(payload):
    """Compare identical results without saving motor performance details."""
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest(), len(raw.encode("utf-8"))


def bench_direct(motor_cls, data, warmup, repeats):
    for _ in range(warmup):
        simulate_fixed(motor_cls, data)
    timers = []
    signatures = []
    sizes = []
    for _ in range(repeats):
        result, times = simulate_fixed(motor_cls, data)
        digest, byte_count = fingerprint(result)
        timers.append(times)
        signatures.append(digest)
        sizes.append(byte_count)
    return {
        "samples": len(timers),
        "stable_output": len(set(signatures)) == 1,
        "output_json_bytes": sizes,
        "measurements_ms": {
            key.removesuffix("_s"): summary([x[key] for x in timers])
            for key in timers[0]
        },
    }


def worker(source_root, fixture):
    # Keep stdout exclusively for protocol messages, not progress logs.
    motor_cls, _ = get_engine(source_root)
    data = load_upstream_fixture(fixture)
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("command") == "stop":
                break
            if request.get("command") != "run" or request.get("motor") != data:
                raise ValueError("Only repeated unchanged upstream fixture is allowed")
            payload, timings = simulate_fixed(motor_cls, data)
            response = {"ok": True, "timings": timings, "output": payload}
            # JSON serialization is part of worker-side transfer overhead.
            print(json.dumps(response, separators=(",", ":"), allow_nan=False), flush=True)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}), flush=True)


def bench_ipc(source_root, fixture, data, warmup, repeats):
    # Include startup separately from steady-state requests.
    started = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, "-u", str(Path(__file__).resolve()),
         "--worker", "--source-root", str(source_root), "--fixture", str(fixture)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, encoding="utf-8", bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    ready_line = proc.stdout.readline()
    if not ready_line:
        raise RuntimeError(f"openMotor worker exited before handshake: {proc.poll()}")
    if not json.loads(ready_line).get("ready"):
        raise RuntimeError("openMotor worker handshake failed")
    startup_s = time.perf_counter() - started
    request_raw = json.dumps({"command": "run", "motor": data}, separators=(",", ":"))
    samples, signatures, bytes_received = [], [], []
    try:
        for i in range(warmup + repeats):
            start = time.perf_counter()
            proc.stdin.write(request_raw + "\n")
            proc.stdin.flush()
            sent = time.perf_counter()
            line = proc.stdout.readline()
            received = time.perf_counter()
            if not line:
                raise RuntimeError("Worker exited unexpectedly")
            decoded = json.loads(line)
            parsed = time.perf_counter()
            if not decoded.get("ok"):
                raise RuntimeError(f"Worker failed: {decoded.get('error')}")
            digest, _ = fingerprint(decoded["output"])
            if i < warmup:
                continue
            phases = decoded["timings"]
            worker_compute = phases["total_s"]
            samples.append({
                "request_send_s": sent - start,
                "wait_for_response_s": received - sent,
                "response_decode_s": parsed - received,
                "roundtrip_s": parsed - start,
                # Contains queueing/serialization/IO/scheduling; not just wire time.
                "roundtrip_minus_compute_s": max(0.0, parsed - start - worker_compute),
            })
            signatures.append(digest)
            bytes_received.append(len(line.encode("utf-8")))
    finally:
        if proc.poll() is None:
            proc.stdin.write('{"command":"stop"}\n')
            proc.stdin.flush()
        proc.stdin.close()
        proc.wait(timeout=20)
        proc.stdout.close()
    return {
        "samples": len(samples),
        "worker_startup_s": startup_s,
        "request_json_bytes": len(request_raw.encode("utf-8")),
        "response_json_bytes": bytes_received,
        "stable_output": len(set(signatures)) == 1,
        "measurements_ms": {
            key.removesuffix("_s"): summary([x[key] for x in samples])
            for key in samples[0]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--mode", choices=["direct", "ipc", "both"], default="both")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results/openmotor_fixed.json"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats <= 0 or args.warmup < 0:
        parser.error("--repeats must be positive; --warmup must be non-negative")
    root = args.source_root.resolve()
    fixture = args.fixture.resolve()
    if args.worker:
        worker(root, fixture)
        return
    if not fixture.is_file() or not fixture.is_relative_to(root):
        parser.error("Fixture must be a local file inside the openMotor checkout")
    data = load_upstream_fixture(fixture)
    run = {
        "purpose": "Read-only fixed upstream regression fixture performance measurement.",
        "openmotor_source": str(root),
        "fixture": str(fixture.relative_to(root)),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "mode": args.mode,
        "warmup": args.warmup,
        "repeats": args.repeats,
    }
    if args.mode in ("direct", "both"):
        motor_cls, import_time = get_engine(root)
        run["engine_import_s"] = import_time
        run["direct"] = bench_direct(motor_cls, data, args.warmup, args.repeats)
    if args.mode in ("ipc", "both"):
        run["ipc"] = bench_ipc(root, fixture, data, args.warmup, args.repeats)
    if args.mode == "both":
        run["comparison_note"] = (
            "roundtrip_minus_compute is NOT pure transport latency: it also "
            "includes serialization, process scheduling, and pipe overhead. "
            "Compare whole-step costs for the same fixed case."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(run, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
