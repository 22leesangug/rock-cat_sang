"""Train the world model (design after an edit, current curve, edit -> curve after the edit).

    python scripts/train_worldmodel.py --data results/data_bates.npz --out results/worldmodel-bates \
        --surrogate results/surrogate-bates --device cuda

Reports the one-edit error on unseen trajectories and the error after h chained edits (the model feeds its
own predictions back in, so errors build up), next to the surrogate's error on the same designs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grainrl.grain_rules import make_space  # noqa: E402
from grainrl.learned.data import GrainDataset, curve_fidelity, worldmodel_rollout_error  # noqa: E402
from grainrl.learned.models import TorchWorldModel, load_model, save_model  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--surrogate", default=None, help="trained surrogate, for comparison only")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--noise", type=float, default=0.01, help="noise on the input curve while training")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0)
    a = ap.parse_args(argv)

    ds = GrainDataset.load(a.data)
    space = make_space(ds.meta["family"], ds.meta["n_grains"])
    steps = tuple(ds.meta["steps"])
    n_actions = space.n_actions(steps)
    sp = ds.splits(a.split_seed)["trajectories"]
    tr, va = ds.transitions(sp["train"]), ds.transitions(sp["val"])
    print(f"transitions: train {len(tr[0])}, val {len(va[0])}  (trajectories {len(sp['train'])}/{len(sp['val'])}/{len(sp['test'])})")
    model = TorchWorldModel(ds.P.shape[1], ds.K, n_actions, seed=a.seed)
    t0 = time.time()
    model.fit(tr[0], tr[1], tr[2], tr[3], va, a.epochs, a.batch, a.lr, a.patience, a.noise, a.device)
    minutes = (time.time() - t0) / 60

    te = ds.transitions(sp["test"])
    one = curve_fidelity(model.predict_next(te[0], te[1], te[3]), te[2], ds.grid)
    moved = te[3] != 0
    stay = curve_fidelity(te[1][moved], te[2][moved], ds.grid)   # "nothing changes" predictor
    print("one edit, world model:", json.dumps({k: round(v, 4) for k, v in one.items()}))
    print("one edit, copy-previous-curve:", json.dumps({k: round(v, 4) for k, v in stay.items()}))
    surrogate = load_model(a.surrogate) if a.surrogate else None
    roll = worldmodel_rollout_error(model, ds, sp["test"], surrogate=surrogate)
    for h, d in roll.items():
        msg = f"after {h[1:]} edits: world model max_error mean {d['worldmodel']['max_error_mean']:.3f}"
        if "surrogate" in d:
            msg += f", surrogate {d['surrogate']['max_error_mean']:.3f}"
        print(msg)
    save_model(model, a.out, {
        "family": ds.meta["family"], "n_grains": ds.meta["n_grains"], "rules_version": ds.meta["rules_version"],
        "steps": list(steps), "data_sha256": ds.digest(), "train_minutes": minutes, "split_seed": a.split_seed,
        "noise": a.noise, "center_curve": [float(v) for v in ds.center_curve],
        "one_edit_fidelity": one, "copy_previous_fidelity": stay, "rollout": roll})
    print("saved to", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
