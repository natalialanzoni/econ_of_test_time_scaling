"""Per-(model, dataset) distribution report.

Inputs (all under reasoning-importance/results/<model>/):
  <dataset>_distribution_stats.json           # from curate_traces.py: N-sample summary per problem
  <dataset>_generations_curated.json          # from curate_traces.py: maps entry index -> problem id
  <dataset>_seed=42_processed_sentences.json  # from identify_shortcut_steps.py (per-sentence token borders)
  <dataset>_seed=42_attribution_pruning.json  # from eval_attribution_pruning.py: the minimum core

The "min trace" line is the Stage-3 minimum core (attribution_pruning), i.e. the kept
sentences after greedy removal -- NOT the Stage-2 shortcut-only removal.

Outputs (under reasoning-importance/results/<model>/<dataset>_analysis/):
  trace_length_with_min_trace.png   # 80-run scatter + mean+/-SD + min-core overlays
  trace_length_with_min_trace.json  # numbers behind the plot
  similarity_report.txt             # Part 1 CV-of-min-core-extractions table

Generalized from /home/nfl234/extract_mvt/analyze_min_trace_vs_80runs.py.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

REPO_ROOT = Path(__file__).resolve().parent.parent
REASONING_DIR = REPO_ROOT / "reasoning-importance"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-name", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--step2-seed", type=int, default=42, help="seed used for identify_shortcut_steps.py / eval_attribution_pruning.py")
    p.add_argument(
        "--step3-suffix",
        type=str,
        default="",
        help=(
            "Filename suffix on the attribution_pruning.json (set by non-default thresholds, "
            "e.g. '-suff0.5-atnb0.8'). Empty for the default suff=0.8/obtn=0.8 run."
        ),
    )
    return p.parse_args()


def trace_token_span(token_borders) -> int:
    """token_borders is list of (start_tok, end_tok). Return total span."""
    if not token_borders:
        return 0
    starts = [tb[0] for tb in token_borders]
    ends = [tb[1] for tb in token_borders]
    return int(max(ends) - min(starts))


def kept_token_length(token_borders, mask) -> int:
    """Total tokens across the KEPT sentences (mask[i]==1). Unlike trace_token_span,
    this sums per-sentence lengths so removed-sentence gaps are not counted -- the
    right measure for a non-contiguous pruned core."""
    total = 0
    for i, (s, e) in enumerate(token_borders):
        if i < len(mask) and mask[i]:
            total += int(e - s)
    return total


def final_core_mask(ap_entry, suff_threshold: float, obtn_threshold: float):
    """The kept-sentence mask after greedy removal. Falls back to the threshold
    starting mask (then all-ones) when no greedy removals were recorded."""
    gr = ap_entry.get("greedy_results", [])
    if gr:
        return gr[-1]["mask"]
    # No greedy removals: replicate get_starting_mask_from_thresholds (first passing).
    for r in ap_entry.get("threshold_results", []):
        if r["suff"] >= suff_threshold and r["obtn"] >= obtn_threshold:
            return r["mask"]
    return [1] * (ap_entry["prefix_length"] + 1)


def index_to_pid_map(curated_entries: dict) -> dict[int, int]:
    """load_generations re-keys curated entries as '<file>:<NNNNN>' in iteration
    order. Map that NNNNN index back to the problem id parsed from the curated key
    'problem_<pid>_seed_<s>'."""
    out = {}
    for idx, ckey in enumerate(curated_entries.keys()):
        try:
            pid = int(ckey.split("_seed_")[0].rsplit("_", 1)[-1])
        except ValueError:
            continue
        out[idx] = pid
    return out


def main():
    args = parse_args()
    ds_name = args.dataset.split("/")[-1]
    model_dir = REASONING_DIR / "results" / args.model_name
    dist_path = model_dir / f"{ds_name}_distribution_stats.json"
    curated_path = model_dir / f"{ds_name}_generations_curated.json"
    step2_path = model_dir / f"{ds_name}_seed={args.step2_seed}_processed_sentences.json"
    step3_path = model_dir / f"{ds_name}_seed={args.step2_seed}{args.step3_suffix}_attribution_pruning.json"
    out_dir = model_dir / f"{ds_name}_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not dist_path.exists():
        raise FileNotFoundError(f"Missing {dist_path}. Run curate_traces.py first.")
    if not curated_path.exists():
        raise FileNotFoundError(f"Missing {curated_path}. Run curate_traces.py first.")
    if not step2_path.exists():
        raise FileNotFoundError(f"Missing {step2_path}. Run identify_shortcut_steps.py first.")
    if not step3_path.exists():
        raise FileNotFoundError(f"Missing {step3_path}. Run eval_attribution_pruning.py first.")

    dist = json.loads(dist_path.read_text())
    curated_entries = json.loads(curated_path.read_text())[0]
    step2_data = json.loads(step2_path.read_text())
    step2_entries = step2_data[0] if isinstance(step2_data, list) else step2_data
    step3_data = json.loads(step3_path.read_text())
    step3_entries = step3_data[0] if isinstance(step3_data, list) else step3_data
    step3_meta = step3_data[1] if isinstance(step3_data, list) and len(step3_data) == 2 else {}
    suff_t = step3_meta.get("suff_threshold", 0.8)
    obtn_t = step3_meta.get("obtn_threshold", 0.8)

    idx_to_pid = index_to_pid_map(curated_entries)

    # --- Min core = Stage-3 attribution pruning; source = its pre-removal trace ---
    # Entry keys look like 'results/.../<ds>_generations_curated.json:<NNNNN>'.
    mins_by_pid: dict[int, list[int]] = defaultdict(list)
    origs_by_pid: dict[int, list[int]] = defaultdict(list)
    for key, ap_entry in step3_entries.items():
        if "greedy_results" not in ap_entry and "final_n_kept" not in ap_entry:
            continue  # entry was created but Stage 3 didn't finish it
        try:
            idx = int(key.rsplit(":", 1)[1])
        except (IndexError, ValueError):
            continue
        pid = idx_to_pid.get(idx)
        if pid is None:
            continue
        s2 = step2_entries.get(key, {})
        if s2.get("skipped") or "post_removal" not in s2:
            continue
        plen = ap_entry["prefix_length"]
        prefix_borders = s2["post_removal"].get("token_borders", [])[:plen]
        mask = final_core_mask(ap_entry, suff_t, obtn_t)
        mins_by_pid[pid].append(kept_token_length(prefix_borders, mask))
        origs_by_pid[pid].append(trace_token_span(s2.get("pre_removal", {}).get("token_borders", [])))

    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.dpi"] = 120

    # ---------- Part 1: similarity of extracted minimums ----------------------
    rep_lines = []
    rep_lines.append("=" * 76)
    rep_lines.append(f"Part 1: CV of (up to k) min-trace extractions per problem  [{args.model_name} / {ds_name}]")
    rep_lines.append("=" * 76)
    rep_lines.append(f"{'problem':>8} {'n':>3} {'min':>7} {'max':>7} {'mean':>7} {'sd':>7} {'range':>8} {'cv':>7}  values")
    rep_lines.append("-" * 76)

    multi_cvs = []
    for pid in sorted(mins_by_pid):
        vals = mins_by_pid[pid]
        n = len(vals)
        mn, mx = min(vals), max(vals)
        mean = sum(vals) / n
        sd = statistics.stdev(vals) if n >= 2 else float("nan")
        rng_v = mx - mn
        cv = sd / mean if n >= 2 and mean else float("nan")
        if n >= 2:
            multi_cvs.append(cv)
        sd_s = f"{sd:7.1f}" if n >= 2 else "    n/a"
        cv_s = f"{cv*100:6.1f}%" if n >= 2 else "    n/a"
        rep_lines.append(f"{pid:>8} {n:>3} {mn:>7} {mx:>7} {mean:>7.0f} {sd_s} {rng_v:>8} {cv_s}  {vals}")

    rep_lines.append("-" * 76)
    if multi_cvs:
        rep_lines.append(f"Problems with >= 2 extractions (n={len(multi_cvs)}):")
        rep_lines.append(f"  mean CV:   {np.mean(multi_cvs)*100:5.1f}%")
        rep_lines.append(f"  median CV: {np.median(multi_cvs)*100:5.1f}%")
        rep_lines.append(f"  max CV:    {np.max(multi_cvs)*100:5.1f}%")

    report_text = "\n".join(rep_lines)
    print(report_text)
    (out_dir / "similarity_report.txt").write_text(report_text + "\n")

    # ---------- Part 2: scatter + min-trace overlays --------------------------
    dist_by_pid = {d["problem_idx"]: d for d in dist}
    pids_sorted = sorted(dist_by_pid.keys(), key=lambda p: dist_by_pid[p]["success_rate"])

    agg = []
    for pid in pids_sorted:
        d = dist_by_pid[pid]
        toks = np.array(d["trace_token_lengths"], dtype=float)
        agg.append({
            "pid": pid,
            "n": int(d["n_samples"]),
            "mean": float(np.mean(toks)) if len(toks) else float("nan"),
            "sd": float(np.std(toks, ddof=1)) if len(toks) >= 2 else float("nan"),
            "success_rate": float(d["success_rate"]),
            "tokens": toks,
        })

    fig, ax = plt.subplots(figsize=(max(13, 0.85 * len(agg)), 6.2))
    x_positions = np.arange(len(agg))
    rng = np.random.default_rng(0)
    trial_jitter = 0.12

    for i, a in enumerate(agg):
        xs = np.full(a["n"], i) + rng.uniform(-trial_jitter, trial_jitter, size=a["n"])
        ax.scatter(
            xs, a["tokens"], s=8, color="#005F73", alpha=0.18,
            edgecolors="none", zorder=2,
            label="per-sample trial" if i == 0 else None,
        )

    means = [a["mean"] for a in agg]
    sds = [a["sd"] for a in agg]
    ax.errorbar(
        x_positions, means, yerr=sds,
        fmt="o", color="#005F73", ecolor="#005F73",
        markersize=8, elinewidth=1.6, capsize=4, alpha=0.95,
        markeredgecolor="white", markeredgewidth=1.0,
        label="mean +/- 1 SD", zorder=4,
    )

    bar_half = 0.32
    min_color = "#C44E52"
    plotted_min = plotted_orig = False
    for i, a in enumerate(agg):
        pid = a["pid"]
        for v in origs_by_pid.get(pid, []):
            ax.hlines(
                v, i - bar_half, i + bar_half,
                colors="#888888", linewidth=1.2, alpha=0.6, zorder=3,
                label=("source-trace tokens" if not plotted_orig else None),
            )
            plotted_orig = True
        for v in mins_by_pid.get(pid, []):
            ax.hlines(
                v, i - bar_half, i + bar_half,
                colors=min_color, linewidth=2.4, zorder=5,
                label=("min-trace tokens (extracted)" if not plotted_min else None),
            )
            plotted_min = True

    labels = []
    for a in agg:
        n_ext = len(mins_by_pid.get(a["pid"], []))
        labels.append(f"p{a['pid']}\nSR={a['success_rate']:.2f}\nextr={n_ext}")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, fontsize=8)

    ax.set_xlabel(f"{ds_name} problem (ordered hardest -> easiest by sample success rate)")
    ax.set_ylabel("trace_length_tokens")
    ax.set_title(
        f"{args.model_name} on {ds_name}: per-problem trace length\n"
        f"per-sample trials with mean +/- SD; red ticks = min-trace extractions "
        f"(grey = source-trace each was extracted from)"
    )
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    fig_path = out_dir / "trace_length_with_min_trace.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"saved plot -> {fig_path}")

    summary = {
        "model_name": args.model_name,
        "dataset": ds_name,
        "per_problem": [
            {
                "pid": a["pid"],
                "n_trials": a["n"],
                "mean_tokens": a["mean"],
                "sd_tokens": a["sd"],
                "success_rate": a["success_rate"],
                "extracted_minimums": mins_by_pid.get(a["pid"], []),
                "extracted_source_traces": origs_by_pid.get(a["pid"], []),
            }
            for a in agg
        ],
        "similarity_summary": {
            "mean_cv": float(np.mean(multi_cvs)) if multi_cvs else None,
            "median_cv": float(np.median(multi_cvs)) if multi_cvs else None,
            "max_cv": float(np.max(multi_cvs)) if multi_cvs else None,
            "n_problems_with_multi": len(multi_cvs),
        },
    }
    (out_dir / "trace_length_with_min_trace.json").write_text(json.dumps(summary, indent=2))
    print(f"saved summary -> {out_dir / 'trace_length_with_min_trace.json'}")


if __name__ == "__main__":
    main()
