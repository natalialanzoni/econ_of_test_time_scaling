#!/bin/bash
#SBATCH -J mvt_smoke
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
# Tiny end-to-end smoke test: a few problems x 4 samples on
# DeepSeek-R1-Distill-Llama-8B. Should finish well under 1 hour.
# Override MODEL / DATASET / N_PROBLEMS / N_SAMPLES via env vars, e.g.
#   DATASET=math-500 N_PROBLEMS=3 sbatch pipeline/smoke_test.sbatch

set -euo pipefail

module load miniforge/25.11.0-0
source activate mvt

cd "$SLURM_SUBMIT_DIR"

MODEL="${MODEL:-DeepSeek-R1-Distill-Llama-8B}"
DATASET="${DATASET:-aime-2024}"
N_PROBLEMS="${N_PROBLEMS:-2}"
N_SAMPLES="${N_SAMPLES:-4}"

./pipeline/run_experiment.sh "$MODEL" "$DATASET" "$N_PROBLEMS" "$N_SAMPLES"

echo "Smoke test complete."
echo "Inspect:"
echo "  reasoning-importance/results/$MODEL/raw_samples/$DATASET/  (expect 4 seed files)"
echo "  reasoning-importance/results/$MODEL/${DATASET}_generations_curated.json"
echo "  reasoning-importance/results/$MODEL/${DATASET}_distribution_stats.json"
echo "  reasoning-importance/results/$MODEL/${DATASET}_seed=42_processed_sentences.json"
echo "  reasoning-importance/results/$MODEL/${DATASET}_seed=42_attribution_pruning.json"
echo "  reasoning-importance/results/$MODEL/${DATASET}_analysis/"
