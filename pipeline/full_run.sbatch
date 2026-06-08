#!/bin/bash
#SBATCH -J mvt_full
#SBATCH -p mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH -G h200:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 48:00:00
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#
# Full run: 15 problems x 80 samples + curation + step 2 + report
# for one (model, dataset). Override via env vars MODEL / DATASET.
#
# Note: step 2 (identify_shortcut_steps) is the long pole. The full run for
# 15 problems x 3 curated traces = 45 entries can take many hours depending
# on trace length.

set -euo pipefail

module load miniforge/25.11.0-0
source activate mvt

cd "$SLURM_SUBMIT_DIR"

MODEL="${MODEL:-DeepSeek-R1-Distill-Llama-8B}"
DATASET="${DATASET:-aime-2024}"
N_PROBLEMS="${N_PROBLEMS:-15}"
N_SAMPLES="${N_SAMPLES:-80}"
STEP2_SEED="${STEP2_SEED:-42}"

./pipeline/run_experiment.sh "$MODEL" "$DATASET" "$N_PROBLEMS" "$N_SAMPLES" "$STEP2_SEED"
