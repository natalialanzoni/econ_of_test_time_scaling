#!/usr/bin/env bash
# End-to-end driver for one (model, dataset). Usage:
#   ./run_experiment.sh <model-name> <dataset> [n_problems=15] [n_samples=80] [step2_seed=42]
#
# Steps:
#   1. run_sampling.py             -> raw_samples/<dataset>/seed=*.json
#   2. curate_traces.py            -> <dataset>_generations_curated.json + _distribution_stats.json
#   3. identify_shortcut_steps.py  -> <dataset>_seed=<seed>_processed_sentences.json
#   4. eval_attribution_pruning.py -> <dataset>_seed=<seed>_attribution_pruning.json
#   5. distribution_report.py      -> <dataset>_analysis/

set -euo pipefail

MODEL="${1:?model name required}"
DATASET="${2:?dataset name required}"
N_PROBLEMS="${3:-15}"
N_SAMPLES="${4:-80}"
STEP2_SEED="${5:-42}"

PIPE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(dirname "$PIPE_DIR")"
REASONING_DIR="$REPO_ROOT/reasoning-importance"
MODEL_DIR="$REASONING_DIR/results/$MODEL"

echo "[run_experiment] model=$MODEL dataset=$DATASET n_problems=$N_PROBLEMS n_samples=$N_SAMPLES"

# Archive prior canonical outputs (if any) before this rerun. raw_samples/ is
# treated as shared primary data — NOT copied into the archive — so re-running
# curate/step-2 without re-sampling stays cheap. Instead, the archive captures
# a manifest of which seed files existed at archive time, so the prior run's
# inputs are reconstructible.
CURATED="$MODEL_DIR/${DATASET}_generations_curated.json"
if [ -f "$CURATED" ]; then
    TAG="$(date +%Y-%m-%d_%H%M%S)_${SLURM_JOB_ID:-manual}"
    ARCHIVE_DIR="$MODEL_DIR/${DATASET}__archive/$TAG"
    mkdir -p "$ARCHIVE_DIR"
    echo "[archive] prior outputs found, moving to $ARCHIVE_DIR"

    RAW_DIR="$MODEL_DIR/raw_samples/$DATASET"
    {
        echo "tag: $TAG"
        echo "archived_at: $(date -Iseconds)"
        echo "model: $MODEL"
        echo "dataset: $DATASET"
        echo "slurm_job_id: ${SLURM_JOB_ID:-manual}"
        echo "raw_samples_dir: $RAW_DIR"
        if [ -d "$RAW_DIR" ]; then
            echo "raw_samples_seeds_present_at_archive:"
            for f in "$RAW_DIR"/${DATASET}_generations_seed=*.json; do
                [ -e "$f" ] || continue
                seed="$(basename "$f" .json | sed 's/.*seed=//')"
                size="$(stat -c%s "$f")"
                echo "  - seed: $seed"
                echo "    size_bytes: $size"
            done
        else
            echo "raw_samples_seeds_present_at_archive: []  # no raw_samples dir at archive time"
        fi
    } > "$ARCHIVE_DIR/manifest.yaml"

    mv "$CURATED" "$ARCHIVE_DIR/" 2>/dev/null || true
    mv "$MODEL_DIR/${DATASET}_distribution_stats.json" "$ARCHIVE_DIR/" 2>/dev/null || true
    for f in "$MODEL_DIR/${DATASET}_seed="*"_processed_sentences.json"; do
        [ -e "$f" ] && mv "$f" "$ARCHIVE_DIR/"
    done
    for f in "$MODEL_DIR/${DATASET}_seed="*"_attribution_pruning.json"; do
        [ -e "$f" ] && mv "$f" "$ARCHIVE_DIR/"
    done
    if [ -d "$MODEL_DIR/${DATASET}_analysis" ]; then
        mv "$MODEL_DIR/${DATASET}_analysis" "$ARCHIVE_DIR/"
    fi
fi

echo "[1/5] run_sampling"
python "$PIPE_DIR/run_sampling.py" \
    --model-name "$MODEL" \
    --dataset "$DATASET" \
    --n-samples "$N_SAMPLES" \
    --n-problems "$N_PROBLEMS"

echo "[2/5] curate_traces"
python "$PIPE_DIR/curate_traces.py" \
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
python "$PIPE_DIR/distribution_report.py" \
    --model-name "$MODEL" \
    --dataset "$DATASET" \
    --step2-seed "$STEP2_SEED"

echo "[run_experiment] done."
