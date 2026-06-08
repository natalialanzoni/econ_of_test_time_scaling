#!/bin/bash
#SBATCH -J mvt_sample
#SBATCH -p mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH -G h200:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o slurm-%A_%a.out
#SBATCH -e slurm-%A_%a.err
#SBATCH --array=0-15%4
#
# Stage 1 only, parallelized across seeds via a SLURM job array.
# Each array task samples a contiguous block of seeds in ONE model-load.
# 16 small chunks throttled to 4 concurrent (%4 = the QOS GPU cap): as each
# chunk finishes, the scheduler backfills a freed GPU, so all 4 stay busy
# until the end instead of waiting on one long straggler chunk.
# Sampling is resumable (per-seed files are skipped if present), so a task
# hitting the walltime or being requeued simply continues on resubmit.
#
# Launch (capture the array job id for the dependent processing job):
#   aid=$(DATASET=math-500 sbatch --parsable pipeline/sample_array.sbatch)
#   DATASET=math-500 sbatch --dependency=afterok:$aid pipeline/process.sbatch
#
# Override MODEL / DATASET / N_PROBLEMS / N_SAMPLES via env vars. To change the
# chunk count, override --array (e.g. sbatch --array=0-7%4 ...); NTASKS is
# auto-derived from the array size, so the seed math stays correct.

set -euo pipefail

module load miniforge/25.11.0-0
source activate mvt
cd "$SLURM_SUBMIT_DIR"

MODEL="${MODEL:-DeepSeek-R1-Distill-Llama-8B}"
DATASET="${DATASET:-math-500}"
N_PROBLEMS="${N_PROBLEMS:-15}"
N_SAMPLES="${N_SAMPLES:-80}"
# Number of array tasks, auto-derived from the array size so overriding --array
# keeps the seed math correct.
NTASKS="${SLURM_ARRAY_TASK_COUNT:-16}"

# This task's contiguous seed block: [start, start+count)
PER=$(( (N_SAMPLES + NTASKS - 1) / NTASKS ))
START=$(( SLURM_ARRAY_TASK_ID * PER ))
if [ "$START" -ge "$N_SAMPLES" ]; then
    echo "task $SLURM_ARRAY_TASK_ID: seed start $START >= N_SAMPLES $N_SAMPLES, nothing to do."
    exit 0
fi
COUNT=$PER
if [ $(( START + COUNT )) -gt "$N_SAMPLES" ]; then
    COUNT=$(( N_SAMPLES - START ))
fi

echo "[sample_array] task=$SLURM_ARRAY_TASK_ID model=$MODEL dataset=$DATASET seeds=[$START,$((START+COUNT))) problems=$N_PROBLEMS"

python "pipeline/run_sampling.py" \
    --model-name "$MODEL" \
    --dataset "$DATASET" \
    --seed-start "$START" \
    --n-samples "$COUNT" \
    --n-problems "$N_PROBLEMS"
