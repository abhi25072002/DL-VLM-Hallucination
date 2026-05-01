"""
run_h2_scale.py — H2: Dataset scale experiment.

Tests H2: Increasing the number of correlation-targeted preference pairs
(5k → 10k → 20k) will monotonically improve POPE-Adversarial F1, with β,
LoRA rank, and training steps per sample held constant.

Trains three CT-DPO models on subsets of a larger pool of CT pairs, then
evaluates each on POPE-Adversarial. All hyperparameters except dataset size
are held fixed (same config, same seed).

Dependencies:
  - outputs/ct_pairs_20000.json   (from generate_ct_pairs.py --n_pairs 20000)

Usage:
    python experiments/run_h2_scale.py --config configs/config.yaml
    python experiments/run_h2_scale.py --pairs_file outputs/ct_pairs_20000.json
    python experiments/run_h2_scale.py --sizes 5000 10000 20000
"""

import sys
import os
import json
import logging
import argparse
import random

import torch
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.coco_loader import COCODataset
from data.pmi import load_pmi_cache
from models.llava_wrapper import LLaVAModel
from models.dpo_trainer import DPOTrainer
from evaluation.pope_eval import POPEEvaluator
from utils.logging import ResultLogger

logger = logging.getLogger(__name__)

DEFAULT_SIZES = [5000, 10000, 20000]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def train_and_eval_one_scale(
    config: dict,
    all_pairs: list,
    n_pairs: int,
    result_logger: ResultLogger,
    seed: int = 42,
) -> dict:
    """Train CT-DPO on n_pairs and evaluate on POPE-Adversarial.

    This function trains from scratch each time so results are comparable.
    GPU memory is freed after each run.

    Args:
        config: Full config dict.
        all_pairs: Full pool of CT preference pairs (≥ n_pairs items).
        n_pairs: Number of pairs to subsample for this training run.
        result_logger: Logger for structured results.
        seed: Random seed for subsample and training.

    Returns:
        Dict with n_pairs, model_name, and POPE metrics.
    """
    rng = random.Random(seed)
    pairs_subset = rng.sample(all_pairs, min(n_pairs, len(all_pairs)))
    model_name = f"ct_dpo_{n_pairs // 1000}k"

    logger.info("\n" + "=" * 60)
    logger.info(f"H2: Training {model_name} ({len(pairs_subset)} pairs)")
    logger.info("=" * 60)

    model = LLaVAModel(
        model_id=config["model"]["model_id"],
        torch_dtype=config["model"]["torch_dtype"],
        load_in_4bit=config["model"]["load_in_4bit"],
        max_new_tokens=config["model"]["max_new_tokens"],
    )

    coco_train = COCODataset(
        image_dir=config["paths"]["coco_train_images"],
        annotation_file=config["paths"]["coco_train_annotations"],
        caption_file=config["paths"]["coco_train_captions"],
    )

    pmi_scores = {}
    pmi_cache = config["pmi"].get("cache_file", "outputs/pmi_cache.json")
    if os.path.exists(pmi_cache):
        pmi_scores = load_pmi_cache(pmi_cache)

    checkpoint_dir = os.path.join(
        config["paths"]["checkpoint_dir"], f"h2_{model_name}"
    )

    ct_dpo_config = config.get("ct_dpo", config["dpo"])

    trainer = DPOTrainer(
        llava_model=model,
        coco_dataset=coco_train,
        config=ct_dpo_config,
        lora_config=config["lora"],
        output_dir=checkpoint_dir,
        negative_strategy="ct",
        pmi_scores=pmi_scores,
        precomputed_pairs=pairs_subset,
    )
    trainer.train()
    model.model.eval()

    # Evaluate on POPE-Adversarial
    pope_evaluator = POPEEvaluator(
        llava_model=model,
        pope_dir=config["paths"]["pope_dir"],
        image_dir=config["paths"]["pope_image_dir"],
        split="adversarial",
        result_logger=result_logger,
        model_name=model_name,
        max_samples=config["evaluation"]["pope"].get("max_eval_samples"),
    )
    pope_metrics = pope_evaluator.evaluate()

    result = {
        "n_pairs": len(pairs_subset),
        "model_name": model_name,
        "checkpoint": checkpoint_dir,
        **pope_metrics,
    }

    logger.info(
        f"{model_name}: F1={result['f1']*100:.2f}%, "
        f"Acc={result['accuracy']*100:.2f}%"
    )

    # Free GPU memory before next run
    del model
    del trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc
    gc.collect()

    return result


def main(
    config_path: str = "configs/config.yaml",
    pairs_file: str = None,
    sizes: list = None,
    output: str = None,
) -> None:
    """Run H2 scale experiment across multiple dataset sizes.

    Args:
        config_path: Path to config YAML.
        pairs_file: Path to large CT pairs pool JSON (should have ≥ max(sizes) pairs).
        sizes: List of dataset sizes to test.
    """
    config = load_config(config_path)
    set_seed(config["seed"])

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if sizes is None:
        sizes = DEFAULT_SIZES

    if pairs_file is None:
        pairs_file = os.path.join(
            config["paths"]["output_dir"], "ct_pairs_20000.json"
        )

    if not os.path.exists(pairs_file):
        raise FileNotFoundError(
            f"CT pairs pool not found: {pairs_file}\n"
            f"Run: python scripts/generate_ct_pairs.py --n_pairs {max(sizes)}"
        )

    logger.info(f"Loading CT pairs pool from {pairs_file}...")
    with open(pairs_file) as f:
        all_pairs = json.load(f)
    logger.info(f"Pool size: {len(all_pairs)} pairs")

    # Warn if pool is too small for largest size
    for s in sizes:
        if s > len(all_pairs):
            logger.warning(
                f"Requested {s} pairs but only {len(all_pairs)} available. "
                "Will use all available pairs for this size."
            )

    result_logger = ResultLogger(
        results_file=config["logging"]["results_file"],
        results_csv=config["logging"]["results_csv"],
        qualitative_dir=config["logging"]["qualitative_dir"],
    )

    h2_results = []
    for n in sorted(sizes):
        result = train_and_eval_one_scale(
            config=config,
            all_pairs=all_pairs,
            n_pairs=n,
            result_logger=result_logger,
            seed=config["seed"],
        )
        h2_results.append(result)

    # Save results
    os.makedirs(config["paths"]["output_dir"], exist_ok=True)
    h2_out = output or os.path.join(config["paths"]["output_dir"], "h2_scale_results.json")
    with open(h2_out, "w") as f:
        json.dump(h2_results, f, indent=2)
    logger.info(f"\nH2 results saved to {h2_out}")

    # Summary table
    logger.info("\n" + "=" * 55)
    logger.info("H2 Dataset Scale Results — POPE-Adversarial")
    logger.info("=" * 55)
    logger.info(f"{'Pairs':>8}  {'Accuracy':>10}  {'Precision':>10}  {'Recall':>8}  {'F1':>8}")
    logger.info("-" * 55)
    for r in h2_results:
        logger.info(
            f"{r['n_pairs']:>8}  {r['accuracy']*100:>9.2f}%  "
            f"{r['precision']*100:>9.2f}%  {r['recall']*100:>7.2f}%  "
            f"{r['f1']*100:>7.2f}%"
        )
    logger.info("=" * 55)

    # Hypothesis verdict
    if len(h2_results) >= 2:
        f1_values = [r["f1"] for r in h2_results]
        is_monotone = all(
            f1_values[i] <= f1_values[i + 1] for i in range(len(f1_values) - 1)
        )
        if is_monotone:
            logger.info("H2 SUPPORTED: F1 increases monotonically with dataset size.")
        else:
            logger.info(
                "H2 NOT FULLY SUPPORTED: F1 is not strictly monotone. "
                "Check for training instability or compute budget mismatch."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="H2: Dataset scale experiment")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--pairs_file",
        default=None,
        help="Path to CT pairs pool JSON (20k+ pairs)",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=DEFAULT_SIZES,
        help="Dataset sizes to test (default: 5000 10000 20000)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Override output JSON path (default: outputs/h2_scale_results.json)",
    )
    args = parser.parse_args()
    main(args.config, args.pairs_file, args.sizes, args.output)
