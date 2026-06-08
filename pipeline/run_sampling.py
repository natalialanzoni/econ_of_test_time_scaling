"""Drive generate_reasoning_chains.py across N seeds for one (model, dataset).

Writes each seed's output to:
  reasoning-importance/results/<model>/raw_samples/<dataset>/<dataset>_generations_seed=<i>.json

Skips seeds whose output file already exists, so reruns / slurm-array restarts
are cheap.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REASONING_DIR = REPO_ROOT / "reasoning-importance"
SAMPLES_SUBDIR = "raw_samples"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-name", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--n-samples", type=int, default=80, help="seeds 0..N-1")
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--n-problems", type=int, default=15, help="--max-samples for the gen script")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-toks-per-prompt", type=int, default=8000)
    p.add_argument("--only-seed", type=int, default=None, help="Run only this seed (for slurm arrays)")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def output_path(model_name: str, dataset: str, seed: int) -> Path:
    ds_name = dataset.split("/")[-1]
    return (
        REASONING_DIR
        / "results"
        / model_name
        / SAMPLES_SUBDIR
        / ds_name
        / f"{ds_name}_generations_seed={seed}.json"
    )


def run_seeds_batch(args, seeds: list[int]) -> int:
    """Run all given seeds in ONE subprocess so the model loads exactly once.
    Skips seeds whose output file already exists (the gen script also has
    per-entry resume; this just avoids the model-load if everything's done)."""
    # Filter out seeds already fully complete on disk
    remaining = []
    for s in seeds:
        out = output_path(args.model_name, args.dataset, s)
        if out.exists() and out.stat().st_size > 0:
            logging.info(f"seed={s}: already exists ({out}), skipping")
        else:
            remaining.append(s)
    if not remaining:
        logging.info("All requested seeds already have outputs. Nothing to do.")
        return 0

    cmd = [
        sys.executable,
        "generate_reasoning_chains.py",
        "--model-name", args.model_name,
        "--dataset", args.dataset,
        "--seeds", ",".join(str(s) for s in remaining),
        "--temperature", str(args.temperature),
        "--top-p", str(args.top_p),
        "--max-toks-per-prompt", str(args.max_toks_per_prompt),
        "--max-samples", str(args.n_problems),
        "--samples-subdir", SAMPLES_SUBDIR,
    ]
    logging.info(f"seeds={remaining}: {' '.join(cmd)}")
    if args.dry_run:
        return 0
    return subprocess.call(cmd, cwd=str(REASONING_DIR))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [run_sampling] %(message)s")
    args = parse_args()

    if args.only_seed is not None:
        seeds = [args.only_seed]
    else:
        seeds = list(range(args.seed_start, args.seed_start + args.n_samples))

    rc = run_seeds_batch(args, seeds)
    if rc != 0:
        logging.error(f"Sampling subprocess exited with code {rc}")
        sys.exit(1)
    logging.info(f"Done. {len(seeds)} seed(s) processed in one model-load.")


if __name__ == "__main__":
    main()
