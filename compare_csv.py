"""Compare two recorded curves (CSV with header `time,value`) and print JSON.

    python compare_csv.py target.csv result.csv

Spec: PROJECT_HANDOFF_KO.md section 3 (implemented in grainrl/curves.py).
"""
from __future__ import annotations

import argparse
import json
import sys

from grainrl.curves import MAE_TOL, MAX_ERROR_TOL, compare_curves, read_csv_curve


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target")
    p.add_argument("result")
    p.add_argument("--max-error-tol", type=float, default=MAX_ERROR_TOL)
    p.add_argument("--mae-tol", type=float, default=MAE_TOL)
    args = p.parse_args(argv)
    try:
        tt, tv = read_csv_curve(args.target)
        rt, rv = read_csv_curve(args.result)
        out = compare_curves(tt, tv, rt, rv, args.max_error_tol, args.mae_tol)
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
