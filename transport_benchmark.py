"""Measure transport baseline only: function, JSON, persistent subprocess pipe.

No physics or propulsion calculations. Numbers measure tiny synthetic messages,
not actual openMotor transfer time or simulator performance.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


REQUEST = {"observation": [0.5, -0.2, 0.1], "action": [0.1]}
RESPONSE = {"next_observation": [0.5, -0.2, 0.1], "reward": 0.0}


def summarize(samples):
    a = np.asarray(samples, dtype=np.float64) * 1000
    return {
        "count": int(a.size),
        "mean_ms": float(a.mean()),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "max_ms": float(a.max()),
    }


def noop(payload):
    return {"next_observation": payload["observation"], "reward": 0.0}


def worker():
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            print(json.dumps(noop(request), separators=(",", ":")), flush=True)
        except ValueError as exc:
            print(json.dumps({"error": str(exc)}), flush=True)


def measure_transport(roundtrips: int = 100, payload_floats: int = 3):
    if roundtrips < 1 or payload_floats < 1:
        raise ValueError("roundtrips and payload_floats must be positive")
    request = {"observation": [i / float(payload_floats) for i in range(payload_floats)], "action": [0.1]}
    response = noop(request)
    direct = []
    json_local = []
    ipc = []
    data = json.dumps(request, separators=(",", ":"))
    for _ in range(roundtrips):
        start = time.perf_counter()
        noop(request)
        direct.append(time.perf_counter() - start)

        start = time.perf_counter()
        json.loads(data)
        json.loads(json.dumps(response, separators=(",", ":")))
        json_local.append(time.perf_counter() - start)

    # Explicitly measure the cost of starting a child process separately.
    start = time.perf_counter()
    child = subprocess.Popen(
        [sys.executable, "-u", __file__, "--worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1,
    )
    process_start_s = time.perf_counter() - start
    assert child.stdin is not None and child.stdout is not None
    try:
        for _ in range(roundtrips):
            start = time.perf_counter()
            child.stdin.write(data + "\n")
            child.stdin.flush()
            line = child.stdout.readline()
            if not line:
                raise RuntimeError("IPC worker returned EOF before reply")
            reply = json.loads(line)
            if "error" in reply:
                raise RuntimeError(reply["error"])
            ipc.append(time.perf_counter() - start)
    finally:
        child.stdin.close()
        child.wait(timeout=10)
        child.stdout.close()
        if child.stderr is not None:
            child.stderr.close()

    return {
        "warning": "Synthetic messages only; does not measure openMotor.",
        "payload_floats": payload_floats,
        "request_bytes": len(data.encode("utf-8")),
        "response_bytes": len(json.dumps(response).encode("utf-8")),
        "in_process_function": summarize(direct),
        "json_encode_decode": summarize(json_local),
        "persistent_subprocess_roundtrip": summarize(ipc),
        "child_process_creation_s": process_start_s,
        "ipc_first_roundtrip_ms": 1000 * ipc[0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--roundtrips", type=int, default=100)
    parser.add_argument("--floats", type=int, default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker()
    else:
        output = json.dumps(measure_transport(args.roundtrips, args.floats), indent=2)
        print(output)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
