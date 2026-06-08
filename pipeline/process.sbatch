#!/bin/bash
#SBATCH -J mvt_process
#SBATCH -p mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH -G h200:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#
# Stages 2-5 (curate -> identify_shortcut_steps -> attribution_pruning -> report)
# for one (model, dataset). Run AFTER all sampling array tasks complete:
#   DATASET=math-500 sbatch --dependency=afterok:<array_job_id> pipeline/process.sbatch
#
# Assumes raw_samples/<dataset>/ already holds all seed files (from sample_array.sbatch).
# Override MODEL / DATASET / STEP2_SEED via env vars.

set -euo pipefail

module load miniforge/25.11.0-0
source activate mvt
cd "$SLURM_SUBMIT_DIR"

MODEL="${MODEL:-DeepSeek-R1-Distill-Llama-8B}"
DATASET="${DATASET:-math-500}"
STEP2_SEED="${STEP2_SEED:-42}"

REASONING_DIR="reasoning-importance"

echo "[process] model=$MODEL dataset=$DATASET step2_seed=$STEP2_SEED"

# Archive any prior DERIVED outputs (not raw_samples) before re-deriving, so a
# rerun never resumes from / overwrites stale results. Tag is date_jobid so it's
# clear when each archive snapshot was taken.
MODEL_DIR="$REASONING_DIR/results/$MODEL"
CURATED="$MODEL_DIR/${DATASET}_generations_curated.json"
if [ -f "$CURATED" ]; then
    TAG="$(date +%Y-%m-%d_%H%M%S)_${SLURM_JOB_ID:-manual}"
    ARCHIVE_DIR="$MODEL_DIR/${DATASET}__archive/$TAG"
    mkdir -p "$ARCHIVE_DIR"
    echo "[archive] prior derived outputs -> $ARCHIVE_DIR"
    mv "$CURATED" "$ARCHIVE_DIR/" 2>/dev/null || true
    mv "$MODEL_DIR/${DATASET}_distribution_stats.json" "$ARCHIVE_DIR/" 2>/dev/null || true
    for f in "$MODEL_DIR/${DATASET}_seed="*"_processed_sentences.json"; do
        [ -e "$f" ] && mv "$f" "$ARCHIVE_DIR/"
    done
    for f in "$MODEL_DIR/${DATASET}_seed="*"_attribution_pruning.json"; do
        [ -e "$f" ] && mv "$f" "$ARCHIVE_DIR/"
    done
    [ -d "$MODEL_DIR/${DATASET}_analysis" ] && mv "$MODEL_DIR/${DATASET}_analysis" "$ARCHIVE_DIR/"
fi

echo "[2/5] curate_traces"
python "pipeline/curate_traces.py" \
    --model-name "$MODEL" \
    --dataset "$DATASET"

echo "[3/5] identify_shortcut_steps"
( cd "$REASONING_DIR" && python identify_shortcut_steps.py \
    --model-name "$MODEL" \
    --dataset "$DATASET" \
    --seed "$STEP2_SEED" )

echo "[4/5] eval_attribution_pruning"
( cd "$REASONING_DIR" && python eval_attribution_pruning.py \
    --model-name "$MODEL" \
    --dataset "$DATASET" \
    --seed "$STEP2_SEED" )

echo "[5/5] distribution_report"
python "pipeline/distribution_report.py" \
    --model-name "$MODEL" \
    --dataset "$DATASET" \
    --step2-seed "$STEP2_SEED"

echo "[process] done."
