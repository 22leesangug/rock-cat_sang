"""Draw the grain stack of a design found by design_for_target.py (reads its design.json).

    python scripts/show_design.py results/ppo-.../design-my_target/design.json
Writes grains.png next to it. Schematic only; open design.ric in the openMotor GUI for the real view.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grainrl.draw import draw_design  # noqa: E402


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    f = Path(args[0])
    grains = json.loads(f.read_text(encoding="utf-8"))["openmotor_grains"]
    out = f.with_name("grains.png")
    draw_design(grains, out, f.parent.name)
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
