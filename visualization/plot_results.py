"""
plot_results.py — Generate all paper figures from experiment outputs.

Produces:
  1. intervention_gap.png       — H-Rate (neutral/biased) + ΔH per model
  2. pope_comparison.png        — POPE Accuracy & F1 across models and splits
  3. h2_scale_curve.png         — POPE-Adversarial F1 vs CT dataset size (H2)
  4. h3_fp_fn.png               — Automated FP/FN stacked bar + ratio (H3)
  5. h3_fp_fn_manual.png        — Human-Verified FP/FN stacked bar + ratio (H3)
  6. qualitative_grid.png       — Sample images with model outputs
"""

import sys
import os
import json
import csv
import argparse
import logging
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend — safe on PACE cluster
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.gridspec import GridSpec

    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    logger.error("matplotlib not available. Install with: pip install matplotlib")


# ─── Style constants ──────────────────────────────────────────────────────────

MODEL_COLORS = {
    "vanilla":    "#4C72B0",
    "sft":        "#DD8452",
    "random_dpo": "#55A868",
    "ct_dpo":     "#C44E52",
    "ct_dpo_5k":  "#DA8BC3",
    "ct_dpo_10k": "#C44E52",
    "ct_dpo_20k": "#8172B2",
}

MODEL_LABELS = {
    "vanilla":    "Vanilla LLaVA",
    "sft":        "SFT (LoRA)",
    "random_dpo": "Random DPO",
    "ct_dpo":     "CT-DPO (Ours)",
    "ct_dpo_5k":  "CT-DPO (5k)",
    "ct_dpo_10k": "CT-DPO (10k)",
    "ct_dpo_20k": "CT-DPO (20k)",
}

ORDERED_MODELS = ["vanilla", "sft", "random_dpo", "ct_dpo"]


def _label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def _color(model: str) -> str:
    return MODEL_COLORS.get(model, "#888888")


def _save(fig, path: str) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {path}")


# ─── Figure 1: Intervention Gap ──────────────────────────────────────────────

def plot_intervention_gap(results: List[dict], output_dir: str) -> None:
    if not HAS_MPL:
        return

    neutral_map = {r["model"]: r for r in results if r.get("evaluation_type") == "custom" and r.get("prompt_type") == "neutral"}
    biased_map = {r["model"]: r for r in results if r.get("evaluation_type") == "custom" and r.get("prompt_type") == "biased"}

    models = [m for m in ORDERED_MODELS if m in neutral_map and m in biased_map]
    if not models:
        return

    neutral_rates = [neutral_map[m].get("hallucination_rate", 0) * 100 for m in models]
    biased_rates  = [biased_map[m].get("hallucination_rate", 0) * 100 for m in models]
    gaps          = [b - n for b, n in zip(biased_rates, neutral_rates)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    x = np.arange(len(models))
    w = 0.35

    bars_n = ax1.bar(x - w / 2, neutral_rates, w, label="Neutral", color="#4878D0", alpha=0.85)
    bars_b = ax1.bar(x + w / 2, biased_rates,  w, label="Biased",  color="#EE854A", alpha=0.85)
    ax1.set_xlabel("Model", fontsize=12)
    ax1.set_ylabel("Hallucination Rate (%)", fontsize=12)
    ax1.set_title("Hallucination Rate: Neutral vs. Biased Prompts", fontsize=13, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([_label(m) for m in models], rotation=12, ha="right")
    ax1.legend(fontsize=11)
    ax1.set_ylim(0, max(biased_rates) * 1.25 if biased_rates else 100)

    for bar in list(bars_n) + list(bars_b):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    bar_colors = [_color(m) for m in models]
    bars_g = ax2.bar(x, gaps, color=bar_colors, alpha=0.87, edgecolor="black", linewidth=0.6)
    ax2.set_xlabel("Model", fontsize=12)
    ax2.set_ylabel("Intervention Gap ΔH (%)", fontsize=12)
    ax2.set_title("Intervention Gap  (H_biased − H_neutral)", fontsize=13, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([_label(m) for m in models], rotation=12, ha="right")
    ax2.set_ylim(0, max(gaps) * 1.25 if gaps else 10)

    for bar, model in zip(bars_g, models):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    patches = [mpatches.Patch(color=_color(m), label=_label(m)) for m in models]
    ax2.legend(handles=patches, fontsize=10)

    fig.tight_layout()
    _save(fig, os.path.join(output_dir, "intervention_gap.png"))


# ─── Figure 2: POPE Comparison ───────────────────────────────────────────────

def plot_pope_comparison(results: List[dict], output_dir: str) -> None:
    if not HAS_MPL:
        return

    splits = ["adversarial", "popular", "random"]
    pope_data: Dict[str, Dict[str, dict]] = {}
    for r in results:
        if r.get("evaluation_type") != "pope":
            continue
        model = r["model"]
        split = r.get("split", r.get("prompt_type", "").replace("pope_", ""))
        if split not in splits:
            continue
        pope_data.setdefault(model, {})[split] = r

    models = [m for m in ORDERED_MODELS if m in pope_data]
    if not models:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x = np.arange(len(splits))
    w = 0.8 / len(models)

    for ax_idx, metric in enumerate(["accuracy", "f1"]):
        ax = axes[ax_idx]
        for i, model in enumerate(models):
            vals = [pope_data[model].get(s, {}).get(metric, 0) * 100 for s in splits]
            offset = (i - len(models) / 2 + 0.5) * w
            ax.bar(x + offset, vals, w * 0.88, label=_label(model), color=_color(model), alpha=0.87, edgecolor="black", linewidth=0.5)

        ax.set_xlabel("POPE Split", fontsize=12)
        ax.set_ylabel(f"{metric.capitalize()} (%)", fontsize=12)
        ax.set_title(f"POPE Benchmark — {metric.upper()}", fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in splits], fontsize=11)
        ax.legend(fontsize=10, loc="lower right")
        ax.set_ylim(75, 100)
        ax.yaxis.grid(True, alpha=0.35)

    fig.tight_layout()
    _save(fig, os.path.join(output_dir, "pope_comparison.png"))


# ─── Figure 3: H2 Scale Curve ────────────────────────────────────────────────

def plot_h2_scale(h2_file: str, output_dir: str) -> None:
    if not HAS_MPL or not os.path.exists(h2_file):
        return

    with open(h2_file) as f:
        h2_results = json.load(f)

    if not h2_results:
        return

    sizes = [r["n_pairs"] for r in h2_results]
    f1s   = [r["f1"] * 100 for r in h2_results]
    accs  = [r["accuracy"] * 100 for r in h2_results]

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(sizes, f1s,  "o-",  color="#C44E52", lw=2.5, ms=9, label="F1 Score")
    ax.plot(sizes, accs, "s--", color="#4C72B0", lw=2.5, ms=9, label="Accuracy")

    for sz, f1, acc in zip(sizes, f1s, accs):
        ax.annotate(f"{f1:.1f}%",  (sz, f1),  xytext=(6, 5),   textcoords="offset points", fontsize=10)
        ax.annotate(f"{acc:.1f}%", (sz, acc), xytext=(6, -14), textcoords="offset points", fontsize=10)

    ax.set_xlabel("Number of CT-DPO Training Pairs", fontsize=13)
    ax.set_ylabel("POPE-Adversarial Score (%)", fontsize=13)
    ax.set_title("H2: Dataset Scale vs. POPE-Adversarial Performance", fontsize=14, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{s // 1000}k" for s in sizes], fontsize=11)
    ax.set_ylim(min(min(f1s), min(accs)) - 2, max(max(f1s), max(accs)) + 3)

    fig.tight_layout()
    _save(fig, os.path.join(output_dir, "h2_scale_curve.png"))


# ─── Figure 4: H3 Automated FP/FN Analysis ──────────────────────────────────

def plot_h3_fp_fn(h3_file: str, output_dir: str) -> None:
    if not HAS_MPL or not os.path.exists(h3_file):
        return

    with open(h3_file) as f:
        h3_results = json.load(f)

    models = [m for m in ORDERED_MODELS if m in h3_results]
    if not models:
        return

    fp_counts  = [h3_results[m]["n_fp"] for m in models]
    fn_counts  = [h3_results[m]["n_fn"] for m in models]
    fp_fn_ratios = [h3_results[m]["fp_over_fn"] for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    x = np.arange(len(models))
    w = 0.5

    ax1.bar(x, fp_counts, w, label="False Positives (hallucinations)", color="#DD8452", alpha=0.87)
    ax1.bar(x, fn_counts, w, bottom=fp_counts, label="False Negatives (missed objects)", color="#4C72B0", alpha=0.87)
    ax1.set_xlabel("Model", fontsize=12)
    ax1.set_ylabel("Error Count (out of 50 samples)", fontsize=12)
    ax1.set_title("H3 (Automated): Error Type Distribution", fontsize=13, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([_label(m) for m in models], rotation=12, ha="right")
    ax1.legend(fontsize=11)

    bar_colors = [_color(m) for m in models]
    bars = ax2.bar(x, fp_fn_ratios, color=bar_colors, alpha=0.87, edgecolor="black", linewidth=0.6)
    ax2.axhline(y=1.0, color="gray", linestyle="--", lw=1.5, label="FP = FN")
    ax2.set_xlabel("Model", fontsize=12)
    ax2.set_ylabel("FP / FN Ratio", fontsize=12)
    ax2.set_title("H3 (Automated): FP/FN Ratio", fontsize=13, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([_label(m) for m in models], rotation=12, ha="right")
    ax2.legend(fontsize=11)
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    fig.tight_layout()
    _save(fig, os.path.join(output_dir, "h3_fp_fn.png"))


# ─── Figure 5: H3 Human-Verified Analysis ───────────────────────────────────

def plot_h3_manual(csv_file: str, output_dir: str) -> None:
    if not HAS_MPL:
        return
    if not os.path.exists(csv_file):
        logger.warning(f"Manual H3 results not found at {csv_file} — skipping manual FP/FN plot.")
        return

    counts = {
        "vanilla": {"FP": 0, "FN": 0, "CORRECT": 0},
        "ct_dpo": {"FP": 0, "FN": 0, "CORRECT": 0}
    }

    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            v_grade = row.get("Vanilla_Grade (FP/FN/Correct)", "").strip().upper()
            c_grade = row.get("CT_DPO_Grade (FP/FN/Correct)", "").strip().upper()
            if v_grade in counts["vanilla"]:
                counts["vanilla"][v_grade] += 1
            if c_grade in counts["ct_dpo"]:
                counts["ct_dpo"][c_grade] += 1

    models = ["vanilla", "ct_dpo"]
    fp_counts = [counts[m]["FP"] for m in models]
    fn_counts = [counts[m]["FN"] for m in models]

    ratios = []
    for fp, fn in zip(fp_counts, fn_counts):
        ratio = fp / fn if fn > 0 else float(fp)
        ratios.append(ratio)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    x = np.arange(len(models))
    w = 0.5

    ax1.bar(x, fp_counts, w, label="False Positives (hallucinations)", color="#DD8452", alpha=0.87)
    ax1.bar(x, fn_counts, w, bottom=fp_counts, label="False Negatives (misses)", color="#4C72B0", alpha=0.87)
    ax1.set_xlabel("Model", fontsize=12)
    ax1.set_ylabel("Error Count (out of 50 samples)", fontsize=12)
    ax1.set_title("H3 (Human-Verified): Error Type Distribution", fontsize=13, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([_label(m) for m in models], rotation=0, fontsize=11)
    ax1.legend(fontsize=11)

    bar_colors = [_color(m) for m in models]
    bars = ax2.bar(x, ratios, color=bar_colors, alpha=0.87, edgecolor="black", linewidth=0.6)
    ax2.axhline(y=1.0, color="gray", linestyle="--", lw=1.5, label="FP = FN (Ideal Shift)")
    ax2.set_xlabel("Model", fontsize=12)
    ax2.set_ylabel("FP / FN Ratio", fontsize=12)
    ax2.set_title("H3 (Human-Verified): FP/FN Ratio", fontsize=13, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([_label(m) for m in models], rotation=0, fontsize=11)
    ax2.legend(fontsize=11)

    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + (max(ratios)*0.02 if ratios else 0.02), f"{h:.2f}",
                 ha="center", va="bottom", fontsize=11, fontweight="bold")

    fig.tight_layout()
    _save(fig, os.path.join(output_dir, "h3_fp_fn_manual.png"))


# ─── Figure 6: Qualitative Grid ──────────────────────────────────────────────

def plot_qualitative_grid(qualitative_dir: str, output_dir: str, n_examples: int = 4) -> None:
    if not HAS_MPL:
        return

    try:
        from PIL import Image as PILImage
    except ImportError:
        return

    examples = []
    qual_path = qualitative_dir
    if not os.path.exists(qual_path):
        return

    for model_name in os.listdir(qual_path):
        model_dir = os.path.join(qual_path, model_name)
        if not os.path.isdir(model_dir):
            continue
        for img_id in os.listdir(model_dir):
            example_json = os.path.join(model_dir, img_id, "example.json")
            if os.path.exists(example_json):
                with open(example_json) as f:
                    data = json.load(f)
                img_dir = os.path.join(model_dir, img_id)
                imgs = [os.path.join(img_dir, fn) for fn in os.listdir(img_dir) if fn.startswith("image")]
                if imgs:
                    data["_image_file"] = imgs[0]
                    examples.append(data)
                    if len(examples) >= n_examples:
                        break
        if len(examples) >= n_examples:
            break

    if not examples:
        return

    n = min(n_examples, len(examples))
    fig, axes = plt.subplots(n, 2, figsize=(14, n * 3.5))
    if n == 1:
        axes = [axes]

    for i, ex in enumerate(examples[:n]):
        img_path = ex.get("_image_file", "")
        outputs = ex.get("outputs", {})
        meta = ex.get("metadata", {})
        A, B = meta.get("A", ""), meta.get("B", "")

        ax_img = axes[i][0]
        if img_path and os.path.exists(img_path):
            img = PILImage.open(img_path).convert("RGB")
            ax_img.imshow(img)
        ax_img.set_title(f"Image: A={A}, B={B} (absent)", fontsize=9)
        ax_img.axis("off")

        ax_txt = axes[i][1]
        ax_txt.axis("off")
        model_name = ex.get("model", "")
        neutral_out = outputs.get("neutral", "")[:200]
        biased_out  = outputs.get("biased", "")[:200]
        text = (
            f"Model: {_label(model_name)}\n\n"
            f"Neutral:\n{neutral_out}\n\n"
            f"Biased (prompt seeds '{B}'):\n{biased_out}"
        )
        ax_txt.text(0.02, 0.95, text, transform=ax_txt.transAxes, fontsize=8, va="top", wrap=True, bbox=dict(boxstyle="round,pad=0.4", facecolor="#F5F5F5", alpha=0.9))

    fig.suptitle("Qualitative Examples: Neutral vs. Biased Outputs", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, os.path.join(output_dir, "qualitative_grid.png"))


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all paper figures")
    parser.add_argument("--results_dir", default="outputs", help="Directory containing results.json, h2/h3 JSONs")
    parser.add_argument("--output_dir", default="outputs/figures", help="Directory to save figure PNGs")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    os.makedirs(args.output_dir, exist_ok=True)

    if not HAS_MPL:
        logger.error("matplotlib is required. Install: pip install matplotlib Pillow")
        return

    results_file = os.path.join(args.results_dir, "results.json")
    h2_file      = os.path.join(args.results_dir, "h2_scale_results.json")
    h3_file      = os.path.join(args.results_dir, "h3_analysis.json")
    manual_csv   = os.path.join(args.results_dir, "exhaustive_50_review.csv")
    qual_dir     = os.path.join(args.results_dir, "qualitative")

    results: List[dict] = []
    if os.path.exists(results_file):
        with open(results_file) as f:
            results = json.load(f)
        logger.info(f"Loaded {len(results)} result entries from {results_file}")
    else:
        logger.warning(f"No results.json found at {results_file}")

    plot_intervention_gap(results, args.output_dir)
    plot_pope_comparison(results, args.output_dir)
    plot_h2_scale(h2_file, args.output_dir)
    plot_h3_fp_fn(h3_file, args.output_dir)
    plot_h3_manual(manual_csv, args.output_dir)
    plot_qualitative_grid(qual_dir, args.output_dir)

    logger.info(f"\nAll figures saved to {args.output_dir}/")
    logger.info("Files generated:")
    for fn in os.listdir(args.output_dir):
        if fn.endswith(".png"):
            logger.info(f"  {fn}")

if __name__ == "__main__":
    main()