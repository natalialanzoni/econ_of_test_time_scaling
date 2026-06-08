"""Diagnostic: for each curated trace whose `post_removal_full_cot_suff` is
below the Stage-3 gate, re-run the sufficiency eval but capture all 5 rollout
completions instead of just the score. Classify each rollout into:

  no_boxed     - rollout ended without a closed \\boxed{...} (truncation or
                 the model didn't reach a box in the gt_len*2 token budget)
  boxed_match  - extracted boxed text was are_answers_equivalent to gt
  boxed_other  - extracted boxed text, but mismatched gt (matching or genuine)

Output:
  results_inspection/<dataset>_suff_diagnosis.json   raw per-entry rollouts
  results_inspection/<dataset>_suff_diagnosis.txt    human-readable summary

This reuses the exact same generation parameters as cot_evaluations.eval_immediate_answer
(temp=0.6, top_p=0.95, new_toks=gt_len*2, set_deterministic(seed)) so the
reproduced rollouts match what the production gate saw.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
REASONING_DIR = REPO_ROOT / "reasoning-importance"
sys.path.insert(0, str(REASONING_DIR))

from consts import MODEL_NAME_TO_ID_PATH  # noqa: E402
from general_utils import load_model, generate_output, set_deterministic  # noqa: E402
from cot_utils import (  # noqa: E402
    apply_step_mask_to_cot,
    are_answers_equivalent,
    extract_boxed_answers,
    get_prefill_ending,
)

torch.set_grad_enabled(False)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-name", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--step2-seed", type=int, default=42)
    p.add_argument("--gate", type=float, default=0.8,
                   help="Suff threshold below which a trace is considered a failure to diagnose")
    p.add_argument("--n-resamples", type=int, default=5)
    return p.parse_args()


def classify(boxed, gt):
    if boxed is None:
        return "no_boxed"
    if are_answers_equivalent(boxed, gt):
        return "boxed_match"
    return "boxed_other"


def main():
    args = parse_args()
    ds_name = args.dataset.split("/")[-1]
    model_id, model_path = MODEL_NAME_TO_ID_PATH[args.model_name]
    print(f"[diag] loading {model_id} from {model_path}", flush=True)
    model, tokenizer = load_model(model_path, dtype=torch.bfloat16, device_map="auto")
    model.model_name = args.model_name

    step2_path = (REASONING_DIR / "results" / args.model_name /
                  f"{ds_name}_seed={args.step2_seed}_processed_sentences.json")
    print(f"[diag] reading {step2_path}", flush=True)
    step2 = json.loads(step2_path.read_text())
    entries = step2[0] if isinstance(step2, list) else step2

    out_dir = REPO_ROOT / "results_inspection"
    out_dir.mkdir(parents=True, exist_ok=True)

    failing = [(k, v) for k, v in entries.items()
               if not v.get("skipped")
               and v.get("post_removal_full_cot_suff", 0) < args.gate
               and v.get("post_removal", {}).get("answer_sentence_idx", -1) >= 0]
    print(f"[diag] {len(failing)} failing entries to diagnose", flush=True)

    diag = {}
    prefill = get_prefill_ending(args.model_name)
    for ek, e in failing:
        gt = e["gt_answer"]
        gt_len = len(tokenizer(gt).input_ids)
        new_toks = gt_len * 2
        sents = e["post_removal"]["sentences"]
        ans_idx = e["post_removal"]["answer_sentence_idx"]
        full_prompt = e["post_removal"]["full_prompt"]

        # Reproduce eval_sufficiency on the FULL cleaned trace: mask=all-ones minus
        # the answer sentence (sufficiency_mask[answer_sentence_idx] = False).
        mask = torch.ones(len(sents), dtype=torch.bool)
        mask[ans_idx] = False
        pruned = apply_step_mask_to_cot(full_prompt, sents, mask,
                                        args.model_name, clean_whitespace=False)
        pruned += prefill

        set_deterministic(args.step2_seed)
        rollouts = []
        for i in range(args.n_resamples):
            forced = generate_output(model, tokenizer, pruned, new_toks=new_toks,
                                     sampling_temp=0.6, sampling_top_p=0.95)
            boxed_all = extract_boxed_answers(pruned + forced)
            boxed_last = boxed_all[-1] if boxed_all else None
            rollouts.append({
                "completion": forced,
                "boxed_extracted": boxed_last,
                "class": classify(boxed_last, gt),
            })

        cls_counts = {"no_boxed": 0, "boxed_match": 0, "boxed_other": 0}
        for r in rollouts:
            cls_counts[r["class"]] += 1
        diag[ek] = {
            "gt": gt,
            "gt_tok_len": gt_len,
            "rollout_budget_tokens": new_toks,
            "recorded_suff": e["post_removal_full_cot_suff"],
            "reproduced_match_rate": cls_counts["boxed_match"] / args.n_resamples,
            "class_counts": cls_counts,
            "rollouts": rollouts,
        }
        idx = ek.rsplit(":", 1)[-1]
        print(f"  [{idx}] gt={gt!r} new_toks={new_toks} recorded_suff={e['post_removal_full_cot_suff']} "
              f"reproduced=match{cls_counts['boxed_match']}/other{cls_counts['boxed_other']}/none{cls_counts['no_boxed']}",
              flush=True)

    json_path = out_dir / f"{ds_name}_suff_diagnosis.json"
    json_path.write_text(json.dumps(diag, indent=2))

    # Human-readable summary
    lines = [f"Sufficiency-failure diagnosis  ({args.model_name} / {ds_name})",
             f"  gate: suff < {args.gate}", f"  failing entries: {len(diag)}", ""]
    agg = {"no_boxed": 0, "boxed_match": 0, "boxed_other": 0}
    n_truncation = n_matching = n_genuine = 0
    for ek, d in diag.items():
        for k, v in d["class_counts"].items():
            agg[k] += v
        # Per-entry verdict: majority class among the 5
        c = d["class_counts"]
        if c["boxed_match"] >= 4:
            verdict = "WOULD_HAVE_PASSED"
        elif c["no_boxed"] >= 3:
            verdict = "TRUNCATION"
            n_truncation += 1
        elif c["boxed_other"] >= 3 and c["boxed_match"] == 0:
            verdict = "MATCHING_OR_GENUINE"
            n_matching += 1
        else:
            verdict = "MIXED"
        lines.append(f"=== {ek.rsplit(':',1)[-1]}  gt={d['gt']!r}  gt_tok_len={d['gt_tok_len']} "
                     f"budget={d['rollout_budget_tokens']}  ({verdict}) ===")
        lines.append(f"  recorded_suff={d['recorded_suff']}  "
                     f"reproduced: match={d['class_counts']['boxed_match']}/{args.n_resamples}, "
                     f"other={d['class_counts']['boxed_other']}, none={d['class_counts']['no_boxed']}")
        for i, r in enumerate(d["rollouts"]):
            comp = r["completion"].replace("\n", "\\n")[:140]
            lines.append(f"  rollout {i}: [{r['class']:11s}] extracted={r['boxed_extracted']!r}  comp={comp!r}")
        lines.append("")
    lines.append("="*70)
    lines.append("AGGREGATE")
    lines.append("="*70)
    lines.append(f"per-rollout totals: {agg}")
    txt_path = out_dir / f"{ds_name}_suff_diagnosis.txt"
    txt_path.write_text("\n".join(lines))
    print(f"\n[diag] wrote {json_path}\n[diag] wrote {txt_path}", flush=True)


if __name__ == "__main__":
    main()
