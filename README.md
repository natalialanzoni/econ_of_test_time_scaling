# econ_of_test_time_scaling

A campaign pipeline for measuring **how much chain-of-thought reasoning is
removable**, and **how predictable that is across models**, across math
reasoning benchmarks. Wraps and patches the
[reasoning-importance](https://github.com/technion-cs-nlp/reasoning-importance)
framework from Bogdan, Macar et al.

## What this repo is

This repo contains:

- `pipeline/` — SLURM batch scripts and Python wrappers that orchestrate the
  five-stage pipeline (sample → curate → identify shortcut steps →
  attribution pruning → distribution report) across many seeds and problems.
- `reasoning-importance/` — A **patched fork** of the upstream paper code,
  included as a git submodule. See
  [natalialanzoni/extract_min_trace](https://github.com/natalialanzoni/extract_min_trace)
  for the fork; patches relative to upstream are described under
  [Patches to upstream](#patches-to-upstream).
- `requirements.txt` — Python dependencies with the minimum versions that
  matter (see "non-obvious version pins" below).

## Quickstart

```bash
# Clone with the patched paper-code submodule
git clone --recurse-submodules https://github.com/natalialanzoni/econ_of_test_time_scaling.git
cd econ_of_test_time_scaling

# (If you already cloned without --recurse-submodules:)
# git submodule update --init --recursive

# Conda env setup (Python 3.11 recommended)
module load miniforge/25.11.0-0      # or your cluster's conda module
conda create -n mvt python=3.11 -y
conda activate mvt
pip install -r requirements.txt

# Submit a full sampling + processing run for one (model, dataset).
# This is the canonical campaign command:
MODEL=DeepSeek-R1-Distill-Llama-8B \
DATASET=math-500 \
N_PROBLEMS=15 \
N_SAMPLES=80 \
sbatch --parsable pipeline/sample_array.sbatch          # → sample_jobid
MODEL=DeepSeek-R1-Distill-Llama-8B \
DATASET=math-500 \
sbatch --parsable --dependency=afterany:<sample_jobid> pipeline/process.sbatch
```

The two-step pattern (sample array, then dependent process job) keeps Stage 1
parallelizable while letting Stages 2-5 run automatically once sampling
completes.

## Pipeline stages

1. **Sampling** (`pipeline/sample_array.sbatch` → `run_sampling.py`):
   parallelizable SLURM array job. Generates `N_SAMPLES` (default 80)
   reasoning chains for each of the first `N_PROBLEMS` problems in the
   dataset, one seed per chain. Resumable per-seed.
2. **Curation** (`pipeline/curate_traces.py`, default `k_per_problem=6`):
   pick up to 6 successful traces per problem. We curate more than we need
   (3) so the suff-gate has more candidates.
3. **Stage 2: identify shortcut steps**
   (`reasoning-importance/identify_shortcut_steps.py`): per trace, find
   sentences that alone recover the answer (heuristic + 5-resample empirical
   sufficiency at threshold 0.8), and mark them for removal. Saves the
   pre- and post-removal sentence structure.
4. **Stage 3: greedy attribution-based pruning**
   (`reasoning-importance/eval_attribution_pruning.py`, default
   `target_per_problem=3`): for each trace that passes the suff gate, find
   the sufficient minimal prefix, compute gradient attribution, then greedily
   remove low-influence sentences until sufficiency or obtainability would
   drop below threshold. **Stops at 3 successful extractions per problem.**
   For 32B+ models, request 2 GPUs (`-G h200:2`) because the gradient
   attribution backward pass needs roughly model-size worth of activations.
5. **Distribution report** (`pipeline/distribution_report.py`): per-(model,
   dataset) plot + JSON summary overlaying the extracted min-cores on the
   N-sample trace-length distribution.
6. **(Post-hoc) Variance analysis** (`pipeline/analysis.py`): per-model and
   cross-model variance decomposition; SD-vs-success-rate and CV-vs-success-
   rate scatter, plus a cross-model pairwise correlation heatmap on
   `(success_rate, mean, SD, CV)`.

## Supported models and datasets

Models are declared in
`reasoning-importance/consts.py:MODEL_NAME_TO_ID_PATH`. Currently registered:

| name | id | parser branch |
|---|---|---|
| `gpt-oss-20b` | `openai/gpt-oss-20b` | `gpt-oss` |
| `DeepSeek-R1-Distill-Qwen-1.5B` / `7B` / `14B` | `deepseek-ai/...` | `deepseek` / `qwen` |
| `DeepSeek-R1-Distill-Llama-8B` | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | `deepseek` |
| `Olmo-3-7B-Think` / `3-32B-Think` / `3.1-32B-Think` | `allenai/Olmo-3*-Think` | `olmo` |

To add a model: add an entry to `consts.py` mapping its short name to its HF
repo id, and verify the chat-template / `<think>` format works with the
parser branches in `cot_utils.py` (`get_prefill_ending`,
`get_empty_cot_ending`, `extract_cot_from_output`, etc.).

Datasets are declared in `consts.py:DATASET_REGISTRY`. Currently supported:
`math-500`, `aime-2024`, `harp-standard`.

## Patches to upstream

Relative to
[technion-cs-nlp/reasoning-importance](https://github.com/technion-cs-nlp/reasoning-importance),
the submodule fork includes these patches (all in
[natalialanzoni/extract_min_trace](https://github.com/natalialanzoni/extract_min_trace)):

1. **`loading_utils.py`**: Fix the filename glob in `_load_results` to match
   what the stage writers actually produce
   (`{ds}_seed={seed}_{stage}.json`, not `{ds}_{stage}_seed={seed}.json`).
   Without this, Stage 3 silently loads zero entries and the campaign
   produces empty pruning results.
2. **`cot_utils.py`**: Add `_sympy_numeric_equiv` as an additive fallback in
   `are_answers_equivalent`. Catches arithmetic equivalence (`25 + 8 ≡ 33`)
   and simplifiable surd / fraction forms (`\\sqrt{117} ≡ 3\\sqrt{13}`,
   `3 + 5/3 ≡ \\frac{14}{3}`). Returns False on any sympy parse failure, so
   strictly additive — never weakens the original matcher.
3. **`identify_shortcut_steps.py`**: Handle `AnswerError.ANSWER_NOT_FOUND`
   enum returns from `find_answer_sentence`. The original code only checked
   `== -1`, which let the enum value slip through and crashed downstream as
   a tensor index when the matcher accepts an expression-form answer that
   isn't directly findable in the trace.
4. **`consts.py`**: Replace `/PATH_TO_HF_CACHE/...` placeholder paths with
   actual HF repo IDs, and add entries for `Olmo-3-32B-Think` and
   `Olmo-3.1-32B-Think`.
5. **`eval_attribution_pruning.py`**: Add `--target-per-problem` (default 3)
   that caps the number of successful Stage-3 extractions per problem,
   preventing wasted GPU when curation provides more candidates than needed.
6. **`aime_dataset.py`, `aime_metadata.py`**: AIME-2024 loader.

## Output structure

After a successful `(MODEL, DATASET)` run:

```
reasoning-importance/results/<MODEL>/
├── raw_samples/<DATASET>/         (one JSON per seed)
├── <DATASET>_generations_curated.json
├── <DATASET>_distribution_stats.json
├── <DATASET>_seed=42_processed_sentences.json
├── <DATASET>_seed=42_attribution_pruning.json
├── <DATASET>_analysis/             (plot + JSON + similarity report)
├── variance_analysis/              (after analysis.py runs)
└── <DATASET>__archive/<ts_jobid>/  (prior derived outputs from past runs)
```

Reruns of `process.sbatch` archive the prior derived outputs into a dated
subdirectory before re-deriving, so old results are never silently
overwritten.

## Non-obvious version pins

- `transformers >= 4.57` is required for Olmo-3 architecture support;
  earlier versions throw `KeyError: 'olmo3'` at `AutoModelForCausalLM.from_pretrained`.
- `sympy >= 1.13` is required by the patched matcher in `cot_utils.py`.

## SLURM cluster portability

The sbatch scripts hardcode `--partition=mit_normal_gpu --account=mit_amf_advanced_gpu --qos=mit_amf_advanced_gpu`,
which is specific to the MIT ORCD cluster. For other clusters, override on
the CLI:

```bash
sbatch --partition=<your_partition> --account=<your_account> --qos=<your_qos> \
       pipeline/sample_array.sbatch
```

Or edit the `#SBATCH` directives at the top of `pipeline/sample_array.sbatch`
and `pipeline/process.sbatch`.

The campaign assumes:
- A modern HF cache layout (HF_HOME or `~/.cache/huggingface` writable).
  Symlink `~/.cache/huggingface` to a non-home scratch dir if your home
  quota is tight — model weights for the 32B variants are ~64 GB each.
- A walltime of at least 24h per job (sampling for 32B models on AIME takes
  this long; smaller models finish in ~6-7h).
- The `mit_amf_advanced_gpu` QOS has a 4-GPU concurrency cap; arrays use
  `%4` throttling. Override the array width / throttle for clusters with
  different limits.

## Acknowledgements

This pipeline builds on the
[reasoning-importance](https://github.com/technion-cs-nlp/reasoning-importance)
framework from Bogdan, Macar et al. (Technion CS NLP). The patches in the
submodule fork are extensions intended to support multi-model campaigns and
reproducibility, not corrections to specific scientific claims in the
upstream paper.
