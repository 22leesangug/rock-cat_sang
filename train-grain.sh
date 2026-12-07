#!/usr/bin/env bash
# Grain RL pipeline for Linux: target library -> PPO training -> evaluation -> plots.
# Same steps and settings as train-grain.cmd.
# Usage:  ./train-grain.sh [seed] [family]      e.g.  ./train-grain.sh 0     ./train-grain.sh 0 finocyl
# Settings can be overridden from the environment: PY, WORKERS, STEPS, BLUR, LIBN.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-.venv/bin/python}
OM=vendor/openMotor
FIX=$OM/test/data/regression/simple/motor.ric

SEED=${1:-0}
FAMILY=${2:-bates}
LIB=results/targets_$FAMILY.npz

WORKERS=${WORKERS:-14}
if [ "$FAMILY" = finocyl ]; then STEPS=${STEPS:-100000}; else STEPS=${STEPS:-300000}; fi
BLUR=${BLUR:-0.02}
LIBN=${LIBN:-3000}

if [ ! -f "$LIB" ]; then
  echo "[1/4] building the L1 target library with the real simulator, family $FAMILY"
  "$PY" scripts/make_targets.py --source-root $OM --fixture $FIX --family "$FAMILY" --n "$LIBN" --workers "$WORKERS" --out "$LIB"
else
  echo "[1/4] reusing $LIB"
fi

echo "[2/4] training PPO, family $FAMILY, seed $SEED"
"$PY" scripts/train_ppo.py --source-root $OM --fixture $FIX --library "$LIB" --family "$FAMILY" --n-envs "$WORKERS" --total-steps "$STEPS" --eval-every 30000 --blur "$BLUR" --seed "$SEED"

RUN=$(ls -dt results/ppo-*-s"$SEED" 2>/dev/null | head -1 || true)
if [ -z "$RUN" ]; then
  echo "no training run folder found for seed $SEED"
  exit 1
fi
echo "run folder: $RUN"

echo "[3/4] evaluating on unseen test targets (64 per level) with baselines and reachability reference"
"$PY" scripts/evaluate.py --run-dir "$RUN" --which best --n-test 64 --workers "$WORKERS" --reference-budget 600

echo "[4/4] plotting training curves"
"$PY" scripts/plot_training.py --run-dir "$RUN"

echo
echo "Done. Results: $RUN/eval-best/summary.json, per_target.csv, $RUN/val_log.csv, $RUN/config.json"
