# Training logs

Logs of five PPO training runs (Finocyl x4, mapDim 250, 1,003,520 steps, seed 0),
copied from `results/` (which stays git-ignored). Model files (`best.zip`, `last.zip`) are not included.

| Folder | What changed |
| --- | --- |
| `fin4` | Baseline: L1 targets only, 40 edits, one variable per edit |
| `fin4-e80` | 80 edits |
| `fin4-mix` | L1/L2/L3 = 0.5/0.3/0.2, entropy coefficient 0.03 |
| `fin4-multi` | Same mix, every variable moves per edit (limit 15%), entropy 0 |
| `fin4-shrink` | Same as `fin4-multi`, limit shrinks from 15% to 3% over the episode |

`targets_finocyl4_md250.npz` is the L1 target library all five runs used.

## Files in each run folder

| File | Content |
| --- | --- |
| `config.json` | Full training configuration and git commit |
| `done.json` | Training time and total steps |
| `train_log.csv` | One row per training episode: timesteps, level, initial/final max error, MAE, passed, invalid edits |
| `episodes.jsonl.gz` | One JSON line per training episode: target id, best design (`best_params`, values in [0,1]), its thrust curve (`best_thrust`), errors. Gzip-compressed; read with `gzip.open(path, "rt")` |
| `val_log.csv` | One row per validation round (every 30,000 steps): mean max error, MAE, pass rate, score |
| `val_episodes.jsonl` | Same fields as `episodes.jsonl`, for the fixed validation targets at every round |
| `training_curves.png` | Plot from `scripts/plot_training.py` |
| `episodes_view/` | Designs of the last validation round (figures and a dimension table in mm) from `scripts/show_episodes.py` |
| `eval-best/` | Test evaluation of the best model: `summary.json`, `per_target.csv`, `per_target.json`, figures |

`scripts/show_episodes.py` and `scripts/plot_training.py` expect an uncompressed `episodes.jsonl`;
run `gzip -dk episodes.jsonl.gz` in the run folder first.
