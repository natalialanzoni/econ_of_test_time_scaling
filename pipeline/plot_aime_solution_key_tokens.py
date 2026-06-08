"""Plot AIME trace lengths with AoPS solution-key token lengths.

This recreates the distribution_report.py trace-length plot from the saved
pipeline outputs, then overlays a line for the average tokenizer length of the
first N AoPS solution sections for each matched AIME problem.
"""

import argparse
import difflib
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
REASONING_DIR = REPO_ROOT / "reasoning-importance"
RESULTS_DIR = REASONING_DIR / "results"
AOIPS_BASE = "https://artofproblemsolving.com/wiki/index.php"
JINA_READER_BASE = "https://r.jina.ai/"
DEFAULT_MODELS = [
    "DeepSeek-R1-Distill-Llama-8B",
    "DeepSeek-R1-Distill-Qwen-7B",
]

# Maxwell-Jia/AIME_2024 stores 15 problems in a mixed AIME I/II order. These
# are the corresponding AoPS numbered pages for that local problem_idx order.
AIME_2024_PID_TO_AOPS_TITLE = {
    0: "2024_AIME_I_Problems/Problem_3",
    1: "2024_AIME_II_Problems/Problem_6",
    2: "2024_AIME_I_Problems/Problem_6",
    3: "2024_AIME_I_Problems/Problem_12",
    4: "2024_AIME_I_Problems/Problem_11",
    5: "2024_AIME_I_Problems/Problem_8",
    6: "2024_AIME_I_Problems/Problem_1",
    7: "2024_AIME_I_Problems/Problem_7",
    8: "2024_AIME_II_Problems/Problem_11",
    9: "2024_AIME_II_Problems/Problem_3",
    10: "2024_AIME_I_Problems/Problem_4",
    11: "2024_AIME_II_Problems/Problem_7",
    12: "2024_AIME_II_Problems/Problem_12",
    13: "2024_AIME_II_Problems/Problem_4",
    14: "2024_AIME_I_Problems/Problem_2",
}

sys.path.insert(0, str(REASONING_DIR))
from consts import MODEL_NAME_TO_ID_PATH  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-name", action="append", choices=sorted(MODEL_NAME_TO_ID_PATH))
    p.add_argument("--dataset", default="aime-2024")
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--solution-count", type=int, default=3)
    p.add_argument("--match-mode", choices=("numbered", "fuzzy"), default="numbered")
    p.add_argument("--match-threshold", type=float, default=0.72)
    p.add_argument("--aops-cache", type=Path)
    p.add_argument("--force-refresh", action="store_true")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--out-name", default="trace_length_with_min_trace_and_solution_key.png")
    return p.parse_args()


def fetch_url(url: str) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "extract-mvt-aime-analysis/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def raw_page_url(title: str) -> str:
    query = urllib.parse.urlencode({"title": title, "action": "raw"})
    return f"{AOIPS_BASE}?{query}"


def source_page_url(title: str) -> str:
    return f"{AOIPS_BASE}?title={urllib.parse.quote(title)}"


def reader_page_url(title: str) -> str:
    return f"{JINA_READER_BASE}{source_page_url(title)}"


def fetch_problem_source(title: str) -> str:
    def usable_source(text: str) -> bool:
        text_l = text.lower()
        if "cloudflare" in text_l and ("sorry, you have been blocked" in text_l or "just a moment" in text_l):
            return False
        problem_sections = re.findall(r"^(?:==\s*problem\s*==|##\s+problem\s*)$", text, flags=re.MULTILINE | re.IGNORECASE)
        solution_sections = re.findall(r"^(?:==\s*solution|##\s+solution)", text, flags=re.MULTILINE | re.IGNORECASE)
        return bool(problem_sections and solution_sections)

    raw_error = None
    try:
        raw = fetch_url(raw_page_url(title))
        if usable_source(raw):
            return raw
        raw_error = RuntimeError(f"AoPS raw response did not contain problem/solution sections for {title}.")
    except Exception as error:
        raw_error = error
        pass

    try:
        reader = fetch_url(reader_page_url(title))
        if usable_source(reader):
            return reader
        raise RuntimeError(f"Jina reader response did not contain problem/solution sections for {title}.")
    except Exception as reader_error:
        raise RuntimeError(
            f"Could not fetch {title} through AoPS raw or Jina reader. "
            f"raw_error={raw_error!r}; reader_error={reader_error!r}"
        )


def normalize_text(text: str) -> str:
    text = html.unescape(text).lower()
    text = re.sub(r"\$+|\\[()[\]]|[{}_^]", " ", text)
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def clean_wikitext(text: str) -> str:
    text = re.sub(r"\$?\[asy\].*?\[/asy\]\$?", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(r"<ref\b.*?</ref>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[\[[^|\]]+\|([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\{\{[^{}]*\}\}", " ", text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return html.unescape(text).strip()


def split_wiki_sections(raw: str) -> List[Tuple[str, str]]:
    heading_re = re.compile(
        r"^(?:(={2,6})\s*(.*?)\s*\1|(\#{2,6})\s+(.*?))\s*$",
        re.MULTILINE,
    )
    matches = list(heading_re.finditer(raw))
    sections = []  # type: List[Tuple[str, str]]
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
        heading = match.group(2) if match.group(2) is not None else match.group(4)
        sections.append((heading.strip(), raw[start:end].strip()))
    return sections


def parse_problem_page(raw: str) -> Tuple[str, List[str]]:
    problem_text = ""
    solutions = []  # type: List[str]
    for heading, body in split_wiki_sections(raw):
        heading_l = heading.lower()
        if heading_l == "problem":
            problem_text = clean_wikitext(body)
        elif heading_l.startswith("solution") and "video" not in heading_l:
            cleaned = clean_wikitext(body)
            if cleaned:
                solutions.append(cleaned)
    return problem_text, solutions


def load_aops_cache(cache_path: Path, year: int, force_refresh: bool) -> List[dict]:
    if cache_path.exists() and not force_refresh:
        pages = json.loads(cache_path.read_text())
        repaired = False
        for page in pages:
            if page.get("problem_text") and page.get("solutions"):
                continue
            try:
                raw = fetch_problem_source(page["title"])
                problem_text, solutions = parse_problem_page(raw)
                if problem_text and solutions:
                    page.update({"problem_text": problem_text, "solutions": solutions})
                    repaired = True
                    time.sleep(0.15)
                else:
                    print(f"warning: fetched {page['title']} but parsed no solutions", file=sys.stderr)
            except Exception as exc:
                print(f"warning: could not repair cached AoPS page {page['title']}: {exc}", file=sys.stderr)
        if repaired:
            cache_path.write_text(json.dumps(pages, indent=2))
        return pages

    pages = []
    for exam in ("I", "II"):
        for number in range(1, 16):
            title = f"{year}_AIME_{exam}_Problems/Problem_{number}"
            raw = fetch_problem_source(title)
            problem_text, solutions = parse_problem_page(raw)
            pages.append(
                {
                    "year": year,
                    "exam": exam,
                    "number": number,
                    "title": title,
                    "url": source_page_url(title),
                    "problem_text": problem_text,
                    "solutions": solutions,
                }
            )
            time.sleep(0.15)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(pages, indent=2))
    return pages


def match_pages(dist: List[dict], pages: List[dict], threshold: float) -> Dict[int, dict]:
    normalized_pages = [(page, normalize_text(page["problem_text"])) for page in pages]
    matched = {}
    for row in dist:
        local_text = normalize_text(row["input_str"])
        scored = [
            (difflib.SequenceMatcher(None, local_text, page_text).ratio(), page)
            for page, page_text in normalized_pages
        ]
        score, page = max(scored, key=lambda item: item[0])
        if score < threshold:
            raise RuntimeError(
                f"Could not confidently match problem_idx={row['problem_idx']} "
                f"(best={page['title']}, score={score:.3f})."
            )
        matched[int(row["problem_idx"])] = {**page, "match_score": score}
    return matched


def numbered_pages(dataset: str, dist: List[dict], pages: List[dict]) -> Dict[int, dict]:
    if dataset != "aime-2024":
        raise ValueError(f"--match-mode numbered is only defined for aime-2024, not {dataset!r}.")

    pages_by_title = {page["title"]: page for page in pages}
    matched = {}
    for row in dist:
        pid = int(row["problem_idx"])
        title = row.get("aops_title") or AIME_2024_PID_TO_AOPS_TITLE.get(pid)
        if title is None:
            raise RuntimeError(f"No AoPS numbered-page mapping for problem_idx={pid}.")
        page = pages_by_title.get(title)
        if page is None:
            raise RuntimeError(f"AoPS cache is missing required page {title}.")
        matched[pid] = {**page, "match_score": None, "match_method": "numbered"}
    return matched


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def make_plot_for_model(args: argparse.Namespace, model_name: str, pages: List[dict]) -> Path:
    ds_name = args.dataset.split("/")[-1]
    model_dir = RESULTS_DIR / model_name
    analysis_dir = model_dir / f"{ds_name}_analysis"
    dist_path = model_dir / f"{ds_name}_distribution_stats.json"
    summary_path = analysis_dir / "trace_length_with_min_trace.json"
    if not dist_path.exists():
        raise FileNotFoundError(dist_path)
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)

    dist = json.loads(dist_path.read_text())
    summary = json.loads(summary_path.read_text())
    dist_by_pid = {int(row["problem_idx"]): row for row in dist}
    if args.match_mode == "numbered":
        matched_pages = numbered_pages(ds_name, dist, pages)
    else:
        matched_pages = match_pages(dist, pages, args.match_threshold)

    tokenizer_id = MODEL_NAME_TO_ID_PATH[model_name][1]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=args.local_files_only)

    solution_stats = {}
    for pid, page in matched_pages.items():
        used = page["solutions"][: args.solution_count]
        token_counts = [count_tokens(tokenizer, solution) for solution in used]
        solution_stats[pid] = {
            "avg_tokens": float(np.mean(token_counts)) if token_counts else float("nan"),
            "token_counts": token_counts,
            "n_solutions_used": len(used),
            "aops_title": page["title"],
            "aops_url": page["url"],
            "aime_problem_id": dist_by_pid[pid].get("aime_problem_id"),
            "aime_exam": dist_by_pid[pid].get("aime_exam"),
            "aime_problem_number": dist_by_pid[pid].get("aime_problem_number"),
            "match_score": page["match_score"],
            "match_method": page.get("match_method", "fuzzy"),
        }

    agg = summary["per_problem"]
    pids_sorted = [int(row["pid"]) for row in agg]

    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.dpi"] = 120
    fig, ax = plt.subplots(figsize=(max(13, 0.85 * len(agg)), 6.2))
    x_positions = np.arange(len(agg))
    rng = np.random.default_rng(0)
    trial_jitter = 0.12

    for i, row in enumerate(agg):
        pid = int(row["pid"])
        toks = np.array(dist_by_pid[pid]["trace_token_lengths"], dtype=float)
        xs = np.full(len(toks), i) + rng.uniform(-trial_jitter, trial_jitter, size=len(toks))
        ax.scatter(
            xs,
            toks,
            s=8,
            color="#005F73",
            alpha=0.18,
            edgecolors="none",
            zorder=2,
            label="per-sample trial" if i == 0 else None,
        )

    means = [row["mean_tokens"] for row in agg]
    sds = [row["sd_tokens"] for row in agg]
    ax.errorbar(
        x_positions,
        means,
        yerr=sds,
        fmt="o",
        color="#005F73",
        ecolor="#005F73",
        markersize=8,
        elinewidth=1.6,
        capsize=4,
        alpha=0.95,
        markeredgecolor="white",
        markeredgewidth=1.0,
        label="mean +/- 1 SD",
        zorder=4,
    )

    bar_half = 0.32
    plotted_min = plotted_orig = False
    for i, row in enumerate(agg):
        for v in row.get("extracted_source_traces", []):
            ax.hlines(
                v,
                i - bar_half,
                i + bar_half,
                colors="#888888",
                linewidth=1.2,
                alpha=0.6,
                zorder=3,
                label="source-trace tokens" if not plotted_orig else None,
            )
            plotted_orig = True
        for v in row.get("extracted_minimums", []):
            ax.hlines(
                v,
                i - bar_half,
                i + bar_half,
                colors="#C44E52",
                linewidth=2.4,
                zorder=5,
                label="min-trace tokens (extracted)" if not plotted_min else None,
            )
            plotted_min = True

    solution_avgs = [solution_stats[pid]["avg_tokens"] for pid in pids_sorted]
    ax.plot(
        x_positions,
        solution_avgs,
        color="#D95F02",
        marker="D",
        markersize=5,
        linewidth=2.0,
        label=f"AoPS solution avg tokens (first {args.solution_count})",
        zorder=6,
    )

    labels = []
    for row in agg:
        pid = int(row["pid"])
        stat = solution_stats[pid]
        if stat.get("aime_exam") and stat.get("aime_problem_number"):
            page_label = f"{stat['aime_exam']} #{stat['aime_problem_number']}"
        else:
            page_label = f"{stat['aops_title'].split('_Problems/Problem_')[-1]}"
        labels.append(
            f"p{pid}\nAIME {page_label}\nSR={row['success_rate']:.2f}\nextr={len(row.get('extracted_minimums', []))}"
        )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel(f"{ds_name} problem (ordered hardest -> easiest by sample success rate)")
    ax.set_ylabel("trace_length_tokens")
    ax.set_title(
        f"{model_name} on {ds_name}: trace length vs AoPS solution-key length\n"
        "per-sample trials with mean +/- SD; red ticks = min-trace; orange line = AoPS solution avg"
    )
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    fig_path = analysis_dir / args.out_name
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    json_path = fig_path.with_suffix(".json")
    json_path.write_text(
        json.dumps(
            {
                "model_name": model_name,
                "dataset": ds_name,
                "solution_count_requested": args.solution_count,
                "tokenizer_id": tokenizer_id,
                "per_problem": [
                    {"pid": pid, **solution_stats[pid]}
                    for pid in pids_sorted
                ],
            },
            indent=2,
        )
    )
    print(f"saved plot -> {fig_path}")
    print(f"saved summary -> {json_path}")
    return fig_path


def main() -> None:
    args = parse_args()
    models = args.model_name or DEFAULT_MODELS
    cache_path = args.aops_cache or RESULTS_DIR / f"{args.dataset}_aops_{args.year}_solution_cache.json"
    pages = load_aops_cache(cache_path, args.year, args.force_refresh)
    for model_name in models:
        make_plot_for_model(args, model_name, pages)


if __name__ == "__main__":
    main()
