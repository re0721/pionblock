#!/usr/bin/env bash
# Block-Pion B-K2 full sweep: Set1-5 x Seed1-3 = 15 experiments.
# Each experiment is the reference B-K2 configuration (block_method=b, num_blocks=2,
# kaiming_uniform, RMS on c=0.2, lr=0.003, bilateral exp/Taylor2, fast, sgd).
#
# Usage (local, parallel):
#   PYTHON=/path/to/python bash experiments/blockpion/run_sweep.sh
#
# The sweep launches every row of configs/bk2_sweep.tsv in the background.
# Adjust OMP_* threads to your machine; here we assume 2 threads per run.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
OUT="$ROOT/experiments/blockpion/results/bk2_sweep"
TSV="$ROOT/experiments/blockpion/configs/bk2_sweep.tsv"
mkdir -p "$OUT/logs"

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2 BLIS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2

# Process substitution (not `tail | while`) keeps `&` + `wait` in the same shell.
while IFS=$'\t' read -r job_id method num_blocks init lr set_id seed tag; do
  block=""
  [ "$method" != "none" ] && block="--coet_block_method $method --coet_num_blocks $num_blocks"
  "$PY" metaworld/train.py --algorithm coet --set "$set_id" --seed "$seed" --repeat_idx 0 \
    --experiment_id "$tag" --device cpu --learning_rate "$lr" --coet_learning_rate "$lr" \
    --coet_map exp --coet_degree 2 --coet_side both --coet_candidate sgd --coet_evaluation fast \
    --coet_init "$init" --coet_init_gain 1.0 \
    --coet_rms true --coet_rms_constant 0.2 --coet_rms_eps 1e-12 \
    --num_steps 10000000 --change_freq 1000000 \
    --rollout_num_steps 2048 --num_minibatches 32 --update_epochs 10 \
    --eval_freq 25000 --task_eval_episodes 10 \
    --output "$OUT" --save_model_freq 1000000 $block \
    > "$OUT/logs/${tag}.log" 2>&1 &
done < <(tail -n +2 "$TSV")
wait
echo "=== B-K2 sweep (15 experiments) finished ==="
