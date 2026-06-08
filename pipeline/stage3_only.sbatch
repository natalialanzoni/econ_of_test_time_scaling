#!/bin/bash
#SBATCH -J mvt_stage3
#SBATCH -p mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH -G h200:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 3:00:00
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#
# Run ONLY Stage 3 (eval_attribution_pruning) against already-computed Stage-2
# output. Use to exercise the greedy removal loop without re-sampling.
# Override via env vars, e.g.:
#   DATASET=math-500 SUFF_THRESHOLD=0.5 sbatch pipeline/stage3_only.sbatch

set -euo pipefail

module load miniforge/25.11.0-0
source activate mvt

cd "$SLURM_SUBMIT_DIR"

MODEL="${MODEL:-DeepSeek-R1-Distill-Llama-8B}"
DATASET="${DATASET:-math-500}"
STEP2_SEED="${STEP2_SEED:-42}"
SUFF_THRESHOLD="${SUFF_THRESHOLD:-0.5}"

( cd reasoning-importance && python eval_attribution_pruning.py \
    --model-name "$MODEL" \
    --dataset "$DATASET" \
    --seed "$STEP2_SEED" \
    --suff-threshold "$SUFF_THRESHOLD" )

echo "Stage 3 done."
echo "Inspect: reasoning-importance/results/$MODEL/${DATASET}_seed=${STEP2_SEED}-suff${SUFF_THRESHOLD}-atnb0.8_attribution_pruning.json"
