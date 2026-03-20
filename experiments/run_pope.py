"""
run_pope.py — POPE benchmark evaluation script.

Evaluates models on the official POPE dataset using adversarial,
popular, and random splits.
"""

import sys
import os
import logging
import yaml
import random
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.llava_wrapper import LLaVAModel
from evaluation.pope_eval import POPEEvaluator
from utils.logging import ResultLogger

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_pope_eval(
    config: dict,
    model_name: str = "vanilla",
    adapter_path: str = None,
    split: str = "adversarial",
) -> dict:
    """Run POPE benchmark evaluation for a specific model.

    Args:
        config: Configuration dict.
        model_name: Model identifier.
        adapter_path: Optional LoRA adapter path.
        split: POPE split ("adversarial", "popular", "random").

    Returns:
        POPE evaluation results.
    """
    set_seed(config["seed"])

    # Load model
    model = LLaVAModel(
        model_id=config["model"]["model_id"],
        torch_dtype=config["model"]["torch_dtype"],
        load_in_4bit=config["model"]["load_in_4bit"],
        max_new_tokens=config["model"]["max_new_tokens"],
        temperature=config["model"]["temperature"],
        do_sample=config["model"]["do_sample"],
    )

    if adapter_path and os.path.exists(adapter_path):
        logger.info(f"Loading adapter from {adapter_path}")
        model.load_adapter(adapter_path)

    result_logger = ResultLogger(
        results_file=config["logging"]["results_file"],
        results_csv=config["logging"]["results_csv"],
        qualitative_dir=config["logging"]["qualitative_dir"],
    )

    evaluator = POPEEvaluator(
        llava_model=model,
        pope_dir=config["paths"]["pope_dir"],
        image_dir=config["paths"]["pope_image_dir"],
        split=split,
        result_logger=result_logger,
        model_name=model_name,
        max_samples=config["evaluation"]["pope"].get("max_eval_samples"),
    )

    return evaluator.evaluate()


def main(config_path: str = "configs/config.yaml") -> None:
    """Run POPE evaluation on all available models and splits."""
    config = load_config(config_path)

    logging.basicConfig(
        level=getattr(logging, config["logging"]["log_level"]),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    set_seed(config["seed"])

    # Models to evaluate
    models = [("vanilla", None)]

    sft_path = os.path.join(config["paths"]["checkpoint_dir"], "sft", "final")
    if os.path.exists(sft_path):
        models.append(("sft", sft_path))

    dpo_path = os.path.join(config["paths"]["checkpoint_dir"], "dpo", "final")
    if os.path.exists(dpo_path):
        models.append(("random_dpo", dpo_path))

    # Splits to evaluate
    primary_split = config["evaluation"]["pope"].get("split", "adversarial")
    splits = [primary_split]

    all_results = {}
    for model_name, adapter_path in models:
        for split in splits:
            logger.info(f"\n{'='*60}")
            logger.info(f"POPE eval: {model_name} / {split}")
            logger.info(f"{'='*60}")

            results = run_pope_eval(config, model_name, adapter_path, split)
            all_results[f"{model_name}_{split}"] = results

    # Summary
    logger.info(f"\n{'='*60}")
    logger.info("POPE Evaluation Summary")
    logger.info(f"{'='*60}")
    for key, results in all_results.items():
        logger.info(
            f"  {key}: Acc={results['accuracy']:.4f}, "
            f"P={results['precision']:.4f}, "
            f"R={results['recall']:.4f}, "
            f"F1={results['f1']:.4f}"
        )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run POPE benchmark evaluation")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", default=None, help="Specific model to evaluate")
    parser.add_argument("--adapter", default=None, help="Path to LoRA adapter")
    parser.add_argument("--split", default="adversarial",
                        choices=["adversarial", "popular", "random"])
    args = parser.parse_args()

    if args.model:
        config = load_config(args.config)
        run_pope_eval(config, args.model, args.adapter, args.split)
    else:
        main(args.config)
