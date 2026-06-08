"""Variance analysis of per-problem trace length distributions.

Per model with `<dataset>_distribution_stats.json` files on disk, compute
per-problem trace-length statistics split by sample outcome (success / failure)
and plot SD and CV (SD/mean) against the problem's success rate. For models
with multiple datasets (MATH + AIME), also produce a pooled view that spans
a wider success-rate range.

Outputs go to `reasoning-importance/results/<model>/variance_analysis/`:
  - per_problem.json         # combined per-problem records, tagged with dataset
  - sd_vs_success.png        # SD vs success rate; per-dataset markers; trend lines per dataset
  - cv_vs_success.png        # CV (SD/mean) vs success rate; same layout
  - pooled_vs_success.png    # SD and CV side-by-side, MATH+AIME pooled (only when both present)
  - correlations.txt         # Pearson + Spearman + partial-correlations (per dataset and pooled)

Usage:
  python pipeline/analysis.py                            # all models on disk
  python pipeline/analysis.py --model Olmo-3-7B-Think    # restrict to one model
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats

REPO_ROOT = Path(__file__).resolve().parent.parent
REASONING_DIR = REPO_ROOT / "reasoning-importance"

COLOR_SUCCESS = "#2A9D8F"
COLOR_FAILURE = "#E76F51"
# Markers per dataset to overlay them in one panel
DATASET_MARKER = {"math-500": "o", "aime-2024": "^"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", help="restrict to this model name (default: all on disk)")
    return p.parse_args()


def compute_per_problem_stats(distribution_stats: list[dict], dataset_tag: str) -> list[dict]:
    """Per-problem records with mean/SD split by success vs failure outcome."""
    out = []
    for d in distribution_stats:
        tlens = np.asarray(d["trace_token_lengths"], dtype=float)
        correct = np.asarray(d["correct"], dtype=bool)
        ok, bad = tlens[correct], tlens[~correct]

        def _mean(arr): return float(arr.mean()) if len(arr) else float("nan")
        def _sd(arr):   return float(arr.std(ddof=1)) if len(arr) >= 2 else float("nan")

        out.append({
            "dataset":      dataset_tag,
            "pid":          int(d["problem_idx"]),
            "n_samples":    int(d["n_samples"]),
            "n_success":    int(correct.sum()),
            "n_failure":    int((~correct).sum()),
            "success_rate": float(correct.mean()),
            "mean_success": _mean(ok),
            "sd_success":   _sd(ok),
            "mean_failure": _mean(bad),
            "sd_failure":   _sd(bad),
            "mean_all":     _mean(tlens),
            "sd_all":       _sd(tlens),
        })
    return out


# ---------------- plotting helpers ----------------

def _trend(ax, x, y, label: str, color: Optional[str], linestyle="--"):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return None
    res = scipy_stats.linregress(x[mask], y[mask])
    xs = np.linspace(0, 1, 100)
    ax.plot(xs, res.slope * xs + res.intercept, linestyle=linestyle, linewidth=1.4,
            alpha=0.85, color=color,
            label=f"{label}  slope={res.slope:.2g}  R²={res.rvalue**2:.2f}  p={res.pvalue:.2g}")
    return res


def _scatter_outcome(ax, records: list[dict], y_field_success: str, y_field_failure: str,
                     ds_tag: str, marker: str):
    """Plot the success-outcome and failure-outcome points for one dataset's records."""
    sr = np.array([r["success_rate"] for r in records])
    ys = np.array([r[y_field_success] for r in records])
    yf = np.array([r[y_field_failure] for r in records])
    ax.scatter(sr, ys, color=COLOR_SUCCESS, s=42, alpha=0.8, marker=marker,
               label=f"{ds_tag} success")
    ax.scatter(sr, yf, color=COLOR_FAILURE, s=42, alpha=0.8, marker=marker,
               label=f"{ds_tag} failure")


def _cv_arrays(records: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute success_rate, CV-success, CV-failure with NaN where mean<=0."""
    sr = np.array([r["success_rate"] for r in records])
    ms = np.array([r["mean_success"] for r in records])
    ss = np.array([r["sd_success"] for r in records])
    mf = np.array([r["mean_failure"] for r in records])
    sf = np.array([r["sd_failure"] for r in records])
    with np.errstate(divide="ignore", invalid="ignore"):
        cv_s = np.where(ms > 0, ss / ms, np.nan)
        cv_f = np.where(mf > 0, sf / mf, np.nan)
    return sr, cv_s, cv_f


def plot_sd_vs_success(by_dataset: dict[str, list[dict]], title: str, out_path: Path):
    """SD of trace length vs success rate. One panel; MATH and AIME shown with different
    markers; success/failure shown with different colors; trend lines per dataset+outcome."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for ds, recs in sorted(by_dataset.items()):
        marker = DATASET_MARKER.get(ds, "s")
        _scatter_outcome(ax, recs, "sd_success", "sd_failure", ds, marker)
        sr = np.array([r["success_rate"] for r in recs])
        ss = np.array([r["sd_success"] for r in recs])
        sf = np.array([r["sd_failure"] for r in recs])
        _trend(ax, sr, ss, f"{ds} success", COLOR_SUCCESS,
               linestyle="--" if ds == "math-500" else ":")
        _trend(ax, sr, sf, f"{ds} failure", COLOR_FAILURE,
               linestyle="--" if ds == "math-500" else ":")
    ax.set_xlabel("success rate (proportion of N samples solved)")
    ax.set_ylabel("SD of trace length (tokens)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    plt.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_cv_vs_success(by_dataset: dict[str, list[dict]], title: str, out_path: Path):
    """CV (SD/mean) vs success rate. Same layout as SD plot. Normalizing by the mean
    removes the problem-complexity scaling, so a non-zero slope is a real proportional
    variance effect."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for ds, recs in sorted(by_dataset.items()):
        marker = DATASET_MARKER.get(ds, "s")
        sr, cv_s, cv_f = _cv_arrays(recs)
        ax.scatter(sr, cv_s, color=COLOR_SUCCESS, s=42, alpha=0.8, marker=marker,
                   label=f"{ds} success")
        ax.scatter(sr, cv_f, color=COLOR_FAILURE, s=42, alpha=0.8, marker=marker,
                   label=f"{ds} failure")
        _trend(ax, sr, cv_s, f"{ds} success", COLOR_SUCCESS,
               linestyle="--" if ds == "math-500" else ":")
        _trend(ax, sr, cv_f, f"{ds} failure", COLOR_FAILURE,
               linestyle="--" if ds == "math-500" else ":")
    ax.set_xlabel("success rate")
    ax.set_ylabel("coefficient of variation, CV = SD / mean")
    ax.set_xlim(-0.02, 1.02)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    plt.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_pooled(records: list[dict], title: str, out_path: Path):
    """Wider-x-axis pooled view: SD and CV vs success rate, with MATH+AIME treated as a
    single set for the trend line. Two panels side by side."""
    fig, (ax_sd, ax_cv) = plt.subplots(1, 2, figsize=(13, 5.5))
    # SD panel
    sr = np.array([r["success_rate"] for r in records])
    ss = np.array([r["sd_success"] for r in records])
    sf = np.array([r["sd_failure"] for r in records])
    # use dataset markers for visual reference
    for ds in sorted({r["dataset"] for r in records}):
        marker = DATASET_MARKER.get(ds, "s")
        recs_ds = [r for r in records if r["dataset"] == ds]
        srd = np.array([r["success_rate"] for r in recs_ds])
        ssd = np.array([r["sd_success"] for r in recs_ds])
        sfd = np.array([r["sd_failure"] for r in recs_ds])
        ax_sd.scatter(srd, ssd, color=COLOR_SUCCESS, s=42, alpha=0.7, marker=marker,
                      label=f"{ds} success")
        ax_sd.scatter(srd, sfd, color=COLOR_FAILURE, s=42, alpha=0.7, marker=marker,
                      label=f"{ds} failure")
    _trend(ax_sd, sr, ss, "pooled success", COLOR_SUCCESS)
    _trend(ax_sd, sr, sf, "pooled failure", COLOR_FAILURE)
    ax_sd.set_xlabel("success rate")
    ax_sd.set_ylabel("SD of trace length (tokens)")
    ax_sd.set_xlim(-0.02, 1.02)
    ax_sd.set_title(f"{title} — SD vs success rate (pooled)")
    ax_sd.legend(fontsize=8, loc="best")
    # CV panel
    sr, cv_s, cv_f = _cv_arrays(records)
    for ds in sorted({r["dataset"] for r in records}):
        marker = DATASET_MARKER.get(ds, "s")
        recs_ds = [r for r in records if r["dataset"] == ds]
        srd, cs, cf = _cv_arrays(recs_ds)
        ax_cv.scatter(srd, cs, color=COLOR_SUCCESS, s=42, alpha=0.7, marker=marker,
                      label=f"{ds} success")
        ax_cv.scatter(srd, cf, color=COLOR_FAILURE, s=42, alpha=0.7, marker=marker,
                      label=f"{ds} failure")
    _trend(ax_cv, sr, cv_s, "pooled success", COLOR_SUCCESS)
    _trend(ax_cv, sr, cv_f, "pooled failure", COLOR_FAILURE)
    ax_cv.set_xlabel("success rate")
    ax_cv.set_ylabel("CV = SD / mean")
    ax_cv.set_xlim(-0.02, 1.02)
    ax_cv.set_title(f"{title} — CV vs success rate (pooled)")
    ax_cv.legend(fontsize=8, loc="best")
    plt.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ---------------- correlations ----------------

def _partial_corr(x, y, z):
    """Pearson partial correlation of x and y, controlling for z. Returns (r, p, n)."""
    x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if mask.sum() < 4:
        return float("nan"), float("nan"), int(mask.sum())
    rxy = scipy_stats.pearsonr(x[mask], y[mask]).statistic
    rxz = scipy_stats.pearsonr(x[mask], z[mask]).statistic
    ryz = scipy_stats.pearsonr(y[mask], z[mask]).statistic
    denom = np.sqrt((1 - rxz**2) * (1 - ryz**2))
    if denom == 0:
        return float("nan"), float("nan"), int(mask.sum())
    r = (rxy - rxz * ryz) / denom
    n = int(mask.sum())
    if abs(r) >= 1.0:
        return r, 0.0, n
    t = r * np.sqrt((n - 3) / (1 - r**2))
    p = 2 * scipy_stats.t.sf(abs(t), df=n - 3)
    return float(r), float(p), n


def _corr_block(records: list[dict], title: str) -> list[str]:
    pairs = [
        ("success_rate", "mean_success"),
        ("success_rate", "mean_failure"),
        ("success_rate", "sd_success"),
        ("success_rate", "sd_failure"),
        ("mean_success", "sd_success"),
        ("mean_failure", "sd_failure"),
    ]
    lines = [title, "-" * len(title),
             f"{'pair':>40s}  {'n':>4s}  {'pearson':>10s}  {'p':>8s}  {'spearman':>10s}  {'p':>8s}"]
    for a, b in pairs:
        x = np.array([r[a] for r in records])
        y = np.array([r[b] for r in records])
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 3:
            lines.append(f"{a+' vs '+b:>40s}  {int(mask.sum()):>4d}  (insufficient data)")
            continue
        pr = scipy_stats.pearsonr(x[mask], y[mask])
        sr_ = scipy_stats.spearmanr(x[mask], y[mask])
        lines.append(
            f"{a+' vs '+b:>40s}  {int(mask.sum()):>4d}  "
            f"{pr.statistic:>+10.3f}  {pr.pvalue:>8.2g}  "
            f"{sr_.statistic:>+10.3f}  {sr_.pvalue:>8.2g}"
        )
    # Partial correlations (controls for problem-complexity baseline = mean)
    sr_ = np.array([r["success_rate"] for r in records])
    lines.append("")
    lines.append(f"{'partial r (controlling for complexity baseline)':>56s}")
    lines.append(f"{'pair':>40s}  {'control':>14s}  {'n':>4s}  {'partial r':>10s}  {'p':>8s}")
    for sd_var, mean_var in [("sd_success", "mean_success"), ("sd_failure", "mean_failure")]:
        sd_arr = np.array([r[sd_var] for r in records])
        m_arr = np.array([r[mean_var] for r in records])
        r_p, p_p, n_p = _partial_corr(sr_, sd_arr, m_arr)
        lines.append(
            f"{'success_rate vs '+sd_var:>40s}  {mean_var:>14s}  {n_p:>4d}  "
            f"{r_p:>+10.3f}  {p_p:>8.2g}"
        )
    return lines


def write_correlations(by_dataset: dict[str, list[dict]], pooled: list[dict],
                       model: str, out_path: Path):
    blocks = [f"=== {model} correlations ===", ""]
    for ds, recs in sorted(by_dataset.items()):
        blocks.extend(_corr_block(recs, f"{ds}"))
        blocks.append("")
    if len(by_dataset) > 1:
        blocks.extend(_corr_block(pooled, "pooled " + "+".join(sorted(by_dataset))))
    out_path.write_text("\n".join(blocks) + "\n")


# ---------------- cross-model analysis ----------------

def run_cross_model(targets: list[tuple[str, str, Path]]):
    """For each dataset, build problem×model stat matrices and check whether
    per-problem SD is a property of the problem (correlates across models) or
    a property of the model-problem interaction (doesn't correlate).

    Writes to reasoning-importance/results/cross_model_analysis/.
    """
    by_dataset: dict[str, list[tuple[str, Path]]] = {}
    for model, ds, sp in targets:
        by_dataset.setdefault(ds, []).append((model, sp))

    out_dir = REASONING_DIR / "results" / "cross_model_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    for ds, mods in by_dataset.items():
        if len(mods) < 2:
            print(f"  skipping cross-model for {ds}: only {len(mods)} model")
            continue

        per_model: dict[str, list[dict]] = {}
        max_pid = 0
        for model, sp in mods:
            dist = json.loads(sp.read_text())
            per_model[model] = compute_per_problem_stats(dist, dataset_tag=ds)
            max_pid = max(max_pid, max(r["pid"] for r in per_model[model]) + 1)

        models = sorted(per_model)
        n_m = len(models)
        n_p = max_pid

        success_mat   = np.full((n_p, n_m), np.nan)
        sd_succ_mat   = np.full((n_p, n_m), np.nan)
        mean_succ_mat = np.full((n_p, n_m), np.nan)
        cv_succ_mat   = np.full((n_p, n_m), np.nan)
        for j, m in enumerate(models):
            for r in per_model[m]:
                success_mat[r["pid"], j]   = r["success_rate"]
                sd_succ_mat[r["pid"], j]   = r["sd_success"]
                mean_succ_mat[r["pid"], j] = r["mean_success"]
                if r["mean_success"] and r["mean_success"] > 0:
                    cv_succ_mat[r["pid"], j] = r["sd_success"] / r["mean_success"]

        # Heatmap: 4 panels (success rate, mean, SD, CV), problems × models
        fig, axes = plt.subplots(1, 4, figsize=(18, max(5, 0.3 * n_p + 2)))
        for ax, mat, title, cmap, vmin, vmax in [
            (axes[0], success_mat,   "success rate",        "viridis", 0,    1),
            (axes[1], mean_succ_mat, "mean trace length",   "magma",   None, None),
            (axes[2], sd_succ_mat,   "SD of trace length",  "magma",   None, None),
            (axes[3], cv_succ_mat,   "CV (SD/mean)",        "magma",   None, None),
        ]:
            im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                           interpolation="nearest")
            ax.set_xticks(range(n_m))
            ax.set_xticklabels([m[:18] for m in models], rotation=30, ha="right", fontsize=7)
            ax.set_yticks(range(n_p))
            ax.set_xlabel("model")
            ax.set_ylabel("problem id")
            ax.set_title(f"{ds}: {title}")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        fig.savefig(out_dir / f"{ds}_problem_x_model.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

        # Cross-model correlation matrices: do per-problem stats agree across models?
        def _pairwise_corr(matrix):
            corr = np.full((n_m, n_m), np.nan)
            for i in range(n_m):
                for j in range(n_m):
                    a, b = matrix[:, i], matrix[:, j]
                    mask = np.isfinite(a) & np.isfinite(b)
                    if mask.sum() >= 3:
                        corr[i, j] = scipy_stats.pearsonr(a[mask], b[mask]).statistic
            return corr

        c_sr   = _pairwise_corr(success_mat)
        c_mean = _pairwise_corr(mean_succ_mat)
        c_sd   = _pairwise_corr(sd_succ_mat)
        c_cv   = _pairwise_corr(cv_succ_mat)

        fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
        for ax, mat, title in [
            (axes[0], c_sr,   "success rate"),
            (axes[1], c_mean, "mean trace length"),
            (axes[2], c_sd,   "SD of trace length"),
            (axes[3], c_cv,   "CV (SD/mean)"),
        ]:
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_xticks(range(n_m))
            ax.set_xticklabels([m[:18] for m in models], rotation=30, ha="right", fontsize=7)
            ax.set_yticks(range(n_m))
            ax.set_yticklabels([m[:18] for m in models], fontsize=7)
            ax.set_title(f"{ds}: pairwise Pearson r\nper-problem {title} across models")
            for i in range(n_m):
                for j in range(n_m):
                    if np.isfinite(mat[i, j]):
                        ax.text(j, i, f"{mat[i,j]:+.2f}", ha="center", va="center",
                                fontsize=6, color="white" if abs(mat[i,j]) > 0.5 else "black")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        fig.savefig(out_dir / f"{ds}_cross_model_correlations.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

        # Text report with the off-diagonal means (interpretation: are these problem-stats
        # transferring across models, or model-specific?)
        def _offdiag_mean(c):
            mask = ~np.eye(n_m, dtype=bool) & np.isfinite(c)
            return float(c[mask].mean()) if mask.any() else float("nan")

        lines = [
            f"=== {ds} cross-model analysis ===",
            f"models compared (n={n_m}):",
        ]
        for m in models:
            n_probs = sum(1 for r in per_model[m] if np.isfinite(r["sd_success"]))
            lines.append(f"  {m}  ({n_probs} problems with finite sd_success)")
        lines.append("")
        lines.append("Mean off-diagonal pairwise Pearson r (across-model agreement on per-problem stats):")
        lines.append(f"  success rate of a problem:       <r> = {_offdiag_mean(c_sr):+.3f}")
        lines.append(f"  mean trace length of a problem:  <r> = {_offdiag_mean(c_mean):+.3f}")
        lines.append(f"  SD of trace length of a problem: <r> = {_offdiag_mean(c_sd):+.3f}")
        lines.append(f"  CV (SD/mean) of a problem:       <r> = {_offdiag_mean(c_cv):+.3f}")
        lines.append("")
        lines.append("Interpretation:")
        lines.append("  high <r> on a stat → that stat is mostly a property of the PROBLEM.")
        lines.append("  low  <r> on a stat → that stat is mostly model-specific (model x problem).")
        lines.append("  comparing the SD's <r> to success rate's <r> tells you whether")
        lines.append("  variance transfers across models the way solvability does.")
        (out_dir / f"{ds}_cross_model_correlations.txt").write_text("\n".join(lines) + "\n")

        print(f"  wrote {out_dir.relative_to(REPO_ROOT)}/{ds}_*  ({n_m} models, {n_p} problems)")


# ---------------- driver ----------------

def discover_targets():
    """List (model_name, dataset, stats_path) tuples for everything on disk."""
    targets = []
    results_dir = REASONING_DIR / "results"
    if not results_dir.exists():
        return targets
    for model_dir in sorted(results_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        for stats in sorted(model_dir.glob("*_distribution_stats.json")):
            ds = stats.name.replace("_distribution_stats.json", "")
            targets.append((model_dir.name, ds, stats))
    return targets


def main():
    args = parse_args()
    targets = discover_targets()
    if args.model:
        targets = [t for t in targets if t[0] == args.model]
    if not targets:
        print("no matching distribution_stats.json files found")
        return

    by_model: dict[str, list[tuple[str, Path]]] = {}
    for model, ds, sp in targets:
        by_model.setdefault(model, []).append((ds, sp))

    for model, datasets in by_model.items():
        print(f"=== {model} ({len(datasets)} dataset(s)) ===")
        out_dir = REASONING_DIR / "results" / model / "variance_analysis"
        out_dir.mkdir(parents=True, exist_ok=True)

        by_dataset: dict[str, list[dict]] = {}
        all_records: list[dict] = []
        for ds, sp in sorted(datasets):
            dist = json.loads(sp.read_text())
            recs = compute_per_problem_stats(dist, dataset_tag=ds)
            by_dataset[ds] = recs
            all_records.extend(recs)
            print(f"  {ds}: {len(recs)} problems")

        # Clear old files we no longer produce (the per-dataset and intermediate plots)
        for stale in (
            list(out_dir.glob("*_mean_vs_success.png"))
            + list(out_dir.glob("*_mean_vs_sd.png"))
            + list(out_dir.glob("*_sd_residualized_vs_success.png"))
            + list(out_dir.glob("*_per_problem.json"))
            + list(out_dir.glob("*_correlations.txt"))
            + list(out_dir.glob("*_cv_vs_success.png"))
            + list(out_dir.glob("*_sd_vs_success.png"))
        ):
            stale.unlink()

        (out_dir / "per_problem.json").write_text(json.dumps(all_records, indent=2))
        plot_sd_vs_success(by_dataset, f"{model} — SD vs success rate",
                           out_dir / "sd_vs_success.png")
        plot_cv_vs_success(by_dataset, f"{model} — CV vs success rate",
                           out_dir / "cv_vs_success.png")
        if len(by_dataset) > 1:
            plot_pooled(all_records, f"{model}", out_dir / "pooled_vs_success.png")
        write_correlations(by_dataset, all_records, model, out_dir / "correlations.txt")
        print(f"  wrote {out_dir.relative_to(REPO_ROOT)}/")

    # Cross-model analysis: are per-problem stats consistent across models?
    if not args.model and len(by_model) >= 2:
        print(f"\n=== cross-model analysis across {len(by_model)} models ===")
        run_cross_model(targets)


if __name__ == "__main__":
    main()
