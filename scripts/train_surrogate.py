"""Train the surrogate (design -> normalised thrust curve) on data from scripts/collect_data.py.

    python scripts/train_surrogate.py --data results/data_bates.npz --out results/surrogate-bates --device cuda

--kind torch (default) trains an MLP; --kind ridge is the numpy fallback (no torch needed).
Reports how close predicted curves are to the real simulation on designs the model never saw, in the
success metrics (max error / MAE), next to a trivial predictor (the mean curve) for scale.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grainrl.learned.data import GrainDataset, curve_fidelity  # noqa: E402
from grainrl.learned.models import RFFRidgeSurrogate, TorchSurrogate, save_model  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", choices=["torch", "ridge"], default="torch")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0)
    a = ap.parse_args(argv)

    ds = GrainDataset.load(a.data)
    sp = ds.splits(a.split_seed)["designs"]
    Ptr, Ctr = ds.design_arrays(sp["train"])
    Pva, Cva = ds.design_arrays(sp["val"])
    Pte, Cte = ds.design_arrays(sp["test"])
    print(f"designs: train {len(Ptr)}, val {len(Pva)}, test {len(Pte)}  (family {ds.meta['family']}, D={Ptr.shape[1]})")
    t0 = time.time()
    if a.kind == "torch":
        model = TorchSurrogate(Ptr.shape[1], ds.K, seed=a.seed)
        model.fit(Ptr, Ctr, Pva, Cva, a.epochs, a.batch, a.lr, a.patience, a.device)
    else:
        model = RFFRidgeSurrogate(Ptr.shape[1], ds.K, seed=a.seed).fit(Ptr, Ctr)
    minutes = (time.time() - t0) / 60

    test = curve_fidelity(model.predict(Pte), Cte, ds.grid)
    mean = np.repeat(Ctr.mean(axis=0, keepdims=True), len(Cte), axis=0)
    mean = mean / mean.max(axis=1, keepdims=True)
    trivial = curve_fidelity(mean, Cte, ds.grid)
    print("held-out designs, surrogate :", json.dumps({k: round(v, 4) for k, v in test.items()}))
    print("held-out designs, mean curve:", json.dumps({k: round(v, 4) for k, v in trivial.items()}))
    save_model(model, a.out, {
        "family": ds.meta["family"], "n_grains": ds.meta["n_grains"], "rules_version": ds.meta["rules_version"],
        "data_sha256": ds.digest(), "train_minutes": minutes, "split_seed": a.split_seed,
        "test_fidelity": test, "mean_curve_fidelity": trivial})
    print("saved to", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
