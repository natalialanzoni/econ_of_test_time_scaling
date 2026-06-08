"""Curate raw multi-sample traces for one (model, dataset) into:

  1. <dataset>_generations_curated.json     # first K successful traces per problem, in seed order.
                                              Schema matches what load_generations expects, so step 2
                                              consumes it without modification.
  2. <dataset>_distribution_stats.json      # full N-trace summary per problem (success rate,
                                              trace-length array, correctness array, etc).

"Successful" = the model's last boxed answer is_equivalent to gt_answer
(via the repo's are_answers_equivalent + extract_boxed_answers).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REASONING_DIR = REPO_ROOT / "reasoning-importance"
SAMPLES_SUBDIR = "raw_samples"
sys.path.insert(0, str(REASONING_DIR))

from cot_utils import extract_boxed_answers, are_answers_equivalent  # noqa: E402
from aime_metadata import infer_aime_2024_metadata  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-name", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--k-per-problem", type=int, default=6,
                   help="max successful traces to keep per problem. Bumped from 3 -> 6 so "
                        "problems whose first 3 traces all fail the Stage-3 suff gate have "
                        "more candidates; surplus that pass don't hurt -- they're independent "
                        "extractions and add data points to the per-problem CV.")
    return p.parse_args()


def is_successful(output_text: str, gt_answer) -> tuple[bool, str | None]:
    """Replicates the paper's correctness check: extract boxed answers from the
    output, take the last one, compare via are_answers_equivalent.

    `gt_answer` may arrive as int (e.g. AIME stores answers as int 0-999);
    cast to str since are_answers_equivalent calls normalize_latex which
    requires strings.
    """
    if gt_answer is None:
        return False, None
    gt_str = str(gt_answer)
    boxed = extract_boxed_answers(output_text)
    if not boxed:
        return False, None
    last = boxed[-1]
    return are_answers_equivalent(last, gt_str), last


def load_raw_samples(model_name: str, dataset: str) -> list[tuple[int, dict, dict]]:
    """Returns list of (seed, entries_dict, metadata) ordered by seed."""
    ds_name = dataset.split("/")[-1]
    raw_dir = REASONING_DIR / "results" / model_name / SAMPLES_SUBDIR / ds_name
    if not raw_dir.exists():
        raise FileNotFoundError(f"No raw samples at {raw_dir}. Run run_sampling.py first.")
    files = sorted(raw_dir.glob(f"{ds_name}_generations_seed=*.json"))
    if not files:
        raise FileNotFoundError(f"No seed files in {raw_dir}.")

    out = []
    for f in files:
        stem = f.stem  # e.g. aime-2024_generations_seed=3
        seed = int(stem.rsplit("seed=", 1)[1])
        data = json.loads(f.read_text())
        if isinstance(data, list) and len(data) == 2:
            entries, metadata = data
        else:
            entries, metadata = data, {}
        out.append((seed, entries, metadata))
    out.sort(key=lambda t: t[0])
    return out


def source_metadata(dataset: str, input_str: str, entry: dict) -> dict:
    if "aime-2024" not in dataset.lower():
        return {}

    keys = (
        "dataset_sample_idx",
        "aime_year",
        "aime_exam",
        "aime_problem_number",
        "aime_problem_id",
        "aops_title",
        "aops_url",
    )
    existing = {key: entry[key] for key in keys if key in entry}
    if "aime_problem_id" in existing and "aops_title" in existing:
        return existing
    return {**infer_aime_2024_metadata(input_str, entry.get("gt_answer")), **existing}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [curate] %(message)s")
    args = parse_args()
    ds_name = args.dataset.split("/")[-1]

    raw = load_raw_samples(args.model_name, args.dataset)
    logging.info(f"Loaded {len(raw)} seed files for {args.model_name} / {ds_name}")

    # by_problem[input_str] = list of (seed, entry) ordered by seed
    by_problem: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for seed, entries, _meta in raw:
        for input_str, entry in entries.items():
            by_problem[input_str].append((seed, entry))

    curated_entries: dict[str, dict] = {}
    dist_stats: list[dict] = []

    for problem_idx, (input_str, samples) in enumerate(sorted(by_problem.items())):
        gt_answer = samples[0][1].get("gt_answer")
        problem_metadata = source_metadata(args.dataset, input_str, samples[0][1])
        correctness: list[bool] = []
        trace_tok_lens: list[int] = []
        seeds_used: list[int] = []
        boxed_answers: list[str | None] = []

        successful_picked: list[tuple[int, dict]] = []

        for seed, entry in samples:
            ok, last_boxed = is_successful(entry.get("output", ""), gt_answer)
            correctness.append(ok)
            trace_tok_lens.append(int(entry.get("cot_token_len", entry.get("output_token_len", 0))))
            seeds_used.append(seed)
            boxed_answers.append(last_boxed)
            if ok and len(successful_picked) < args.k_per_problem:
                successful_picked.append((seed, entry))

        n = len(samples)
        n_ok = sum(correctness)
        logging.info(
            f"problem[{problem_idx}] gt={gt_answer!r:>10} n={n} success={n_ok}/{n} "
            f"({100*n_ok/n:.0f}%) curated={len(successful_picked)}"
        )

        for seed, entry in successful_picked:
            key = f"problem_{problem_idx:03d}_seed_{seed:03d}"
            # Normalize gt_answer to str: paper's downstream code (eval_immediate_answer
            # in cot_evaluations.py) does tokenizer(gt_answer), which requires str.
            # Some HF datasets (e.g. Maxwell-Jia/AIME_2024) ship gt as int.
            entry = {
                **entry,
                **problem_metadata,
                "gt_answer": str(entry["gt_answer"]) if entry.get("gt_answer") is not None else None,
            }
            curated_entries[key] = entry

        dist_stats.append({
            "problem_idx": problem_idx,
            **problem_metadata,
            "input_str": input_str,
            "gt_answer": str(gt_answer) if gt_answer is not None else None,
            "n_samples": n,
            "n_success": n_ok,
            "success_rate": n_ok / n if n else 0.0,
            "seeds": seeds_used,
            "correct": correctness,
            "trace_token_lengths": trace_tok_lens,
            "boxed_answers": boxed_answers,
            "curated_seeds": [s for s, _ in successful_picked],
        })

    # Curated output schema: [entries_dict, metadata] (matches load_generations)
    out_dir = REASONING_DIR / "results" / args.model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    curated_path = out_dir / f"{ds_name}_generations_curated.json"
    stats_path = out_dir / f"{ds_name}_distribution_stats.json"

    base_meta = raw[0][2] if raw else {}
    curated_meta = {
        **base_meta,
        "curated_from": SAMPLES_SUBDIR,
        "n_problems": len(by_problem),
        "k_per_problem": args.k_per_problem,
        "n_raw_seeds": len(raw),
    }
    curated_path.write_text(json.dumps([curated_entries, curated_meta], indent=2))
    stats_path.write_text(json.dumps(dist_stats, indent=2))

    logging.info(f"Wrote {len(curated_entries)} curated entries -> {curated_path}")
    logging.info(f"Wrote distribution stats for {len(dist_stats)} problems -> {stats_path}")


if __name__ == "__main__":
    main()
