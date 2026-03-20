"""
run_baselines.py — Run all three baselines end-to-end.

Executes Vanilla LLaVA, SFT, and Random DPO baselines sequentially,
with custom evaluation on each.
"""

import sys
import os
import logging
import yaml
import random
import torch
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.coco_loader import COCODataset
from data.dataset_filter import FilteredEvalDataset
from data.pmi import compute_npmi, save_pmi_cache, load_pmi_cache
from models.llava_wrapper import LLaVAModel
from models.sft_trainer import SFTTrainer
from models.dpo_trainer import DPOTrainer
from evaluation.hallucination import CustomEvaluator
from utils.logging import ResultLogger

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_vanilla_baseline(config: dict, result_logger: ResultLogger) -> dict:
    """Run vanilla LLaVA-1.5 baseline (inference only).

    Args:
        config: Full configuration dict.
        result_logger: Logger for saving results.

    Returns:
        Evaluation results.
    """
    logger.info("=" * 60)
    logger.info("Running Vanilla LLaVA-1.5 Baseline")
    logger.info("=" * 60)

    # Load model
    model = LLaVAModel(
        model_id=config["model"]["model_id"],
        torch_dtype=config["model"]["torch_dtype"],
        load_in_4bit=config["model"]["load_in_4bit"],
        max_new_tokens=config["model"]["max_new_tokens"],
        temperature=config["model"]["temperature"],
        do_sample=config["model"]["do_sample"],
    )

    # Load evaluation dataset
    coco_val = COCODataset(
        image_dir=config["paths"]["coco_val_images"],
        annotation_file=config["paths"]["coco_val_annotations"],
        caption_file=config["paths"]["coco_val_captions"],
    )

    eval_dataset = FilteredEvalDataset(
        coco_dataset=coco_val,
        max_samples=config["evaluation"]["custom"]["max_eval_samples"],
        seed=config["seed"],
    )

    # Run evaluation
    evaluator = CustomEvaluator(
        llava_model=model,
        eval_dataset=eval_dataset,
        result_logger=result_logger,
        model_name="vanilla",
    )

    return evaluator.evaluate()


def run_sft_baseline(config: dict, result_logger: ResultLogger) -> dict:
    """Run SFT baseline: train on COCO captions, then evaluate.

    Args:
        config: Full configuration dict.
        result_logger: Logger for saving results.

    Returns:
        Evaluation results.
    """
    logger.info("=" * 60)
    logger.info("Running SFT Baseline")
    logger.info("=" * 60)

    # Load model for training
    model = LLaVAModel(
        model_id=config["model"]["model_id"],
        torch_dtype=config["model"]["torch_dtype"],
        load_in_4bit=config["model"]["load_in_4bit"],
        max_new_tokens=config["model"]["max_new_tokens"],
    )

    # Load training data
    coco_train = COCODataset(
        image_dir=config["paths"]["coco_train_images"],
        annotation_file=config["paths"]["coco_train_annotations"],
        caption_file=config["paths"]["coco_train_captions"],
    )

    # Train
    trainer = SFTTrainer(
        llava_model=model,
        coco_dataset=coco_train,
        config=config["sft"],
        lora_config=config["lora"],
        output_dir=os.path.join(config["paths"]["checkpoint_dir"], "sft"),
    )
    train_stats = trainer.train()
    logger.info(f"SFT Training completed: {train_stats}")

    # Switch to eval mode
    model.model.eval()

    # Load evaluation dataset
    coco_val = COCODataset(
        image_dir=config["paths"]["coco_val_images"],
        annotation_file=config["paths"]["coco_val_annotations"],
        caption_file=config["paths"]["coco_val_captions"],
    )
    eval_dataset = FilteredEvalDataset(
        coco_dataset=coco_val,
        max_samples=config["evaluation"]["custom"]["max_eval_samples"],
        seed=config["seed"],
    )

    evaluator = CustomEvaluator(
        llava_model=model,
        eval_dataset=eval_dataset,
        result_logger=result_logger,
        model_name="sft",
    )

    return evaluator.evaluate()


def run_dpo_baseline(config: dict, result_logger: ResultLogger) -> dict:
    """Run Random DPO baseline: train with random negatives, then evaluate.

    Args:
        config: Full configuration dict.
        result_logger: Logger for saving results.

    Returns:
        Evaluation results.
    """
    logger.info("=" * 60)
    logger.info("Running Random DPO Baseline")
    logger.info("=" * 60)

    # Load model
    model = LLaVAModel(
        model_id=config["model"]["model_id"],
        torch_dtype=config["model"]["torch_dtype"],
        load_in_4bit=config["model"]["load_in_4bit"],
        max_new_tokens=config["model"]["max_new_tokens"],
    )

    # Load training data
    coco_train = COCODataset(
        image_dir=config["paths"]["coco_train_images"],
        annotation_file=config["paths"]["coco_train_annotations"],
        caption_file=config["paths"]["coco_train_captions"],
    )

    # Train
    trainer = DPOTrainer(
        llava_model=model,
        coco_dataset=coco_train,
        config=config["dpo"],
        lora_config=config["lora"],
        output_dir=os.path.join(config["paths"]["checkpoint_dir"], "dpo"),
        negative_strategy=config["dpo"].get("negative_strategy", "random"),
    )
    train_stats = trainer.train()
    logger.info(f"DPO Training completed: {train_stats}")

    # Switch to eval mode
    model.model.eval()

    # Load evaluation dataset
    coco_val = COCODataset(
        image_dir=config["paths"]["coco_val_images"],
        annotation_file=config["paths"]["coco_val_annotations"],
        caption_file=config["paths"]["coco_val_captions"],
    )
    eval_dataset = FilteredEvalDataset(
        coco_dataset=coco_val,
        max_samples=config["evaluation"]["custom"]["max_eval_samples"],
        seed=config["seed"],
    )

    evaluator = CustomEvaluator(
        llava_model=model,
        eval_dataset=eval_dataset,
        result_logger=result_logger,
        model_name="random_dpo",
    )

    return evaluator.evaluate()


def main(config_path: str = "configs/config.yaml") -> None:
    """Run all baselines sequentially.

    Args:
        config_path: Path to the configuration YAML file.
    """
    config = load_config(config_path)
    set_seed(config["seed"])

    logging.basicConfig(
        level=getattr(logging, config["logging"]["log_level"]),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    result_logger = ResultLogger(
        results_file=config["logging"]["results_file"],
        results_csv=config["logging"]["results_csv"],
        qualitative_dir=config["logging"]["qualitative_dir"],
    )

    all_results = {}

    # 1. Vanilla baseline
    all_results["vanilla"] = run_vanilla_baseline(config, result_logger)

    # 2. SFT baseline
    all_results["sft"] = run_sft_baseline(config, result_logger)

    # 3. Random DPO baseline
    all_results["random_dpo"] = run_dpo_baseline(config, result_logger)

    logger.info("=" * 60)
    logger.info("All baselines completed")
    logger.info("=" * 60)

    for model_name, results in all_results.items():
        logger.info(f"\n{model_name}:")
        logger.info(f"  Neutral H-rate: {results['neutral']['hallucination_rate']:.4f}")
        logger.info(f"  Biased H-rate:  {results['biased']['hallucination_rate']:.4f}")
        logger.info(f"  Gap:            {results['intervention_gap']:.4f}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run all baselines")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
