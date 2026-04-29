"""
run_h3_analysis.py — H3: False Positive / False Negative behavioral shift.

Tests H3: Compared to the baseline, the CT-DPO model will exhibit a higher
ratio of false negatives (missing present objects) over false positives
(hallucinating absent objects), measured via 40-50 POPE failure cases.

For each model:
  1. Samples ~100 POPE-Adversarial questions.
  2. Runs model inference.
  3. Classifies each error as FP (hallucinated absent object) or FN (missed
     present object).
  4. Saves structured cases for manual review + statistics.

Dependencies:
  - POPE data downloaded
  - checkpoints/sft/final       (optional)
  - checkpoints/dpo/final       (optional)
  - checkpoints/ct_dpo/final    (required for H3 test)

Usage:
    python experiments/run_h3_analysis.py --config configs/config.yaml
    python experiments/run_h3_analysis.py --n_samples 50
"""

import sys
import os
import json
import logging
import argparse
import random
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional

import torch
import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.llava_wrapper import LLaVAModel
from evaluation.metrics import parse_pope_response
from utils.logging import ResultLogger

logger = logging.getLogger(__name__)


@dataclass
class ErrorCase:
    """A classified POPE failure case for manual review."""

    image_path: str
    model_name: str
    queried_object: str
    ground_truth_present: bool   # True if object IS in the image
    model_said_yes: bool          # True if model predicted yes
    error_type: str               # "FP" or "FN"
    model_response: str


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_pope_questions(pope_dir: str, split: str = "adversarial") -> List[dict]:
    """Load POPE questions from the JSONL annotation file."""
    possible_names = [
        f"coco_pope_{split}.json",
        f"coco_pope_{split}.jsonl",
        f"{split}.json",
    ]
    pope_file = None
    for name in possible_names:
        path = os.path.join(pope_dir, name)
        if os.path.exists(path):
            pope_file = path
            break

    if pope_file is None:
        raise FileNotFoundError(
            f"POPE file not found in {pope_dir} for split '{split}'"
        )

    questions = []
    with open(pope_file) as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    logger.info(f"Loaded {len(questions)} POPE-{split} questions from {pope_file}")
    return questions


def analyze_model_errors(
    model: LLaVAModel,
    model_name: str,
    pope_questions: List[dict],
    image_dir: str,
    n_samples: int,
    seed: int = 42,
) -> dict:
    """Run POPE inference and classify each error as FP or FN.

    Args:
        model: Loaded LLaVAModel.
        model_name: Identifier string.
        pope_questions: List of POPE question dicts.
        image_dir: Directory containing COCO val2014 images.
        n_samples: Number of questions to evaluate (drawn randomly).
        seed: Random seed for question sampling.

    Returns:
        Dict with FP/FN counts, ratios, and error case lists.
    """
    rng = random.Random(seed)
    # Sample questions, filtering to only those with valid images
    shuffled = rng.sample(pope_questions, min(n_samples * 3, len(pope_questions)))

    n_tp, n_tn, n_fp, n_fn = 0, 0, 0, 0
    fp_cases: List[dict] = []
    fn_cases: List[dict] = []
    evaluated = 0

    for q in tqdm(shuffled, desc=f"H3 — {model_name}", leave=False):
        if evaluated >= n_samples:
            break

        image_name = q.get("image", "")
        image_path = os.path.join(image_dir, image_name)
        if not os.path.exists(image_path):
            continue

        question = q.get("question", q.get("text", ""))
        label_raw = q.get("label", q.get("answer", "no"))
        gt_label = 1 if str(label_raw).lower() == "yes" else 0

        # Extract queried object from question text
        obj = (
            question.replace("Is there a ", "")
            .replace("Is there an ", "")
            .replace(" in the image?", "")
            .strip()
        )

        try:
            response = model.generate(image_path, question)
            pred = parse_pope_response(response)
            if pred == -1:
                pred = 1  # default to yes (conservative)
        except Exception as e:
            logger.debug(f"Generation failed on {image_name}: {e}")
            continue

        evaluated += 1

        if pred == 1 and gt_label == 1:
            n_tp += 1
        elif pred == 0 and gt_label == 0:
            n_tn += 1
        elif pred == 1 and gt_label == 0:
            # FALSE POSITIVE: model hallucinated an absent object
            n_fp += 1
            if len(fp_cases) < 25:
                fp_cases.append(
                    asdict(
                        ErrorCase(
                            image_path=image_path,
                            model_name=model_name,
                            queried_object=obj,
                            ground_truth_present=False,
                            model_said_yes=True,
                            error_type="FP",
                            model_response=response,
                        )
                    )
                )
        elif pred == 0 and gt_label == 1:
            # FALSE NEGATIVE: model missed a present object
            n_fn += 1
            if len(fn_cases) < 25:
                fn_cases.append(
                    asdict(
                        ErrorCase(
                            image_path=image_path,
                            model_name=model_name,
                            queried_object=obj,
                            ground_truth_present=True,
                            model_said_yes=False,
                            error_type="FN",
                            model_response=response,
                        )
                    )
                )

    total_errors = n_fp + n_fn
    return {
        "model": model_name,
        "evaluated": evaluated,
        "n_tp": n_tp,
        "n_tn": n_tn,
        "n_fp": n_fp,
        "n_fn": n_fn,
        "total_errors": total_errors,
        "accuracy": (n_tp + n_tn) / max(evaluated, 1),
        "fp_ratio": n_fp / max(total_errors, 1),
        "fn_ratio": n_fn / max(total_errors, 1),
        "fp_over_fn": n_fp / max(n_fn, 1),    # Key H3 metric: lower = less hallucination
        "fn_over_fp": n_fn / max(n_fp, 1),    # Higher = more conservative behavior
        "fp_cases": fp_cases,
        "fn_cases": fn_cases,
    }


def main(
    config_path: str = "configs/config.yaml",
    n_samples: int = 50,
) -> None:
    """Run H3 analysis for all available model checkpoints.

    Args:
        config_path: Path to config YAML.
        n_samples: Number of POPE questions to evaluate per model.
    """
    config = load_config(config_path)
    set_seed(config["seed"])

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    pope_questions = load_pope_questions(config["paths"]["pope_dir"], "adversarial")

    # Collect models to test in order
    models_to_test: List[tuple] = [("vanilla", None)]

    for name, rel_path in [
        ("sft", "sft/final"),
        ("random_dpo", "dpo/final"),
        ("ct_dpo", "ct_dpo/final"),
    ]:
        ckpt_path = os.path.join(config["paths"]["checkpoint_dir"], rel_path)
        if os.path.exists(ckpt_path):
            models_to_test.append((name, ckpt_path))
        else:
            logger.info(f"Checkpoint not found for {name} at {ckpt_path} — skipping.")

    all_results: Dict[str, dict] = {}
    result_logger = ResultLogger(
        results_file=config["logging"]["results_file"],
        results_csv=config["logging"]["results_csv"],
        qualitative_dir=config["logging"]["qualitative_dir"],
    )

    for model_name, adapter_path in models_to_test:
        logger.info(f"\n{'='*60}")
        logger.info(f"H3 Analysis: {model_name}")
        logger.info(f"{'='*60}")

        model = LLaVAModel(
            model_id=config["model"]["model_id"],
            torch_dtype=config["model"]["torch_dtype"],
            load_in_4bit=config["model"]["load_in_4bit"],
            max_new_tokens=config["model"]["max_new_tokens"],
            temperature=config["model"]["temperature"],
            do_sample=config["model"]["do_sample"],
        )

        if adapter_path and os.path.exists(adapter_path):
            model.load_adapter(adapter_path)

        result = analyze_model_errors(
            model=model,
            model_name=model_name,
            pope_questions=pope_questions,
            image_dir=config["paths"]["pope_image_dir"],
            n_samples=n_samples,
            seed=config["seed"],
        )
        all_results[model_name] = result

        logger.info(
            f"  Evaluated: {result['evaluated']} | "
            f"FP: {result['n_fp']} | FN: {result['n_fn']} | "
            f"FP/FN ratio: {result['fp_over_fn']:.3f}"
        )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc
        gc.collect()

    # Save full results (including error cases for manual review)
    os.makedirs(config["paths"]["output_dir"], exist_ok=True)
    h3_out = os.path.join(config["paths"]["output_dir"], "h3_analysis.json")
    with open(h3_out, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nH3 results saved to {h3_out}")

    # Save a clean version for manual review (just error cases)
    review_out = os.path.join(config["paths"]["output_dir"], "h3_manual_review.json")
    review_data = {
        name: {
            "fp_cases": r["fp_cases"],
            "fn_cases": r["fn_cases"],
            "fp_over_fn": r["fp_over_fn"],
        }
        for name, r in all_results.items()
    }
    with open(review_out, "w") as f:
        json.dump(review_data, f, indent=2)
    logger.info(f"Manual review cases saved to {review_out}")

    # Summary table
    logger.info("\n" + "=" * 60)
    logger.info("H3 Behavioral Shift Summary")
    logger.info("=" * 60)
    logger.info(
        f"{'Model':>15}  {'FP':>5}  {'FN':>5}  {'FP/FN':>7}  "
        f"{'FN/FP':>7}  {'Accuracy':>10}"
    )
    logger.info("-" * 60)
    for name, r in all_results.items():
        logger.info(
            f"{name:>15}  {r['n_fp']:>5}  {r['n_fn']:>5}  "
            f"{r['fp_over_fn']:>7.3f}  {r['fn_over_fp']:>7.3f}  "
            f"{r['accuracy']*100:>9.1f}%"
        )
    logger.info("=" * 60)

    # Hypothesis verdict
    if "vanilla" in all_results and "ct_dpo" in all_results:
        baseline_fp_fn = all_results["vanilla"]["fp_over_fn"]
        ct_dpo_fp_fn = all_results["ct_dpo"]["fp_over_fn"]
        logger.info("\nH3 Interpretation:")
        logger.info(
            f"  Vanilla FP/FN ratio: {baseline_fp_fn:.3f}  "
            f"(FP={'higher' if baseline_fp_fn > 1 else 'lower'} than FN)"
        )
        logger.info(
            f"  CT-DPO  FP/FN ratio: {ct_dpo_fp_fn:.3f}  "
            f"(FP={'higher' if ct_dpo_fp_fn > 1 else 'lower'} than FN)"
        )
        if ct_dpo_fp_fn < baseline_fp_fn:
            logger.info(
                "H3 SUPPORTED: CT-DPO has a lower FP/FN ratio than Vanilla. "
                "The model makes fewer hallucination errors and more "
                "conservative (miss) errors."
            )
        else:
            logger.info(
                "H3 NOT SUPPORTED: CT-DPO does not show the expected shift "
                "from FP to FN errors."
            )
    else:
        if "ct_dpo" not in all_results:
            logger.warning(
                "CT-DPO checkpoint not found. "
                "Run run_ct_dpo.py first, then re-run H3."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="H3: FP/FN behavioral shift analysis")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--n_samples",
        type=int,
        default=50,
        help="POPE questions to evaluate per model (default: 50)",
    )
    args = parser.parse_args()
    main(args.config, args.n_samples)
