#!/bin/bash
#SBATCH -J mvt_diag
#SBATCH -p mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH -G h200:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#
# One-off diagnostic: classify sufficiency-eval failures into
# truncation / matching-issue / genuine-wrong, with all 5 rollouts captured.
# Override DATASET via env (default math-500).

set -euo pipefail

module load miniforge/25.11.0-0
source activate mvt
cd "$SLURM_SUBMIT_DIR"

MODEL="${MODEL:-DeepSeek-R1-Distill-Llama-8B}"
DATASET="${DATASET:-math-500}"

python pipeline/diagnose_suff_failures.py \
    --model-name "$MODEL" \
    --dataset "$DATASET"
