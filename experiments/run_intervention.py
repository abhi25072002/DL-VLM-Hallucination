"""
run_intervention.py — Custom evaluation with neutral vs. biased prompts.

Runs the intervention test on COCO 2014 validation data, measuring
how biased prompts affect hallucination rates compared to neutral prompts.
"""

import sys
import os
import logging
import yaml
import random
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.coco_loader import COCODataset
from data.dataset_filter import FilteredEvalDataset
from data.pmi import compute_npmi, load_pmi_cache, save_pmi_cache
from models.llava_wrapper import LLaVAModel
from evaluation.hallucination import CustomEvaluator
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


def run_intervention_test(
    config: dict,
    model_name: str = "vanilla",
    adapter_path: str = None,
) -> dict:
    """Run the intervention test for a specific model.

    Args:
        config: Configuration dict.
        model_name: Identifier for the model ("vanilla", "sft", "random_dpo").
        adapter_path: Optional path to LoRA adapter weights.

    Returns:
        Evaluation results with intervention gap.
    """
    logging.basicConfig(
        level=getattr(logging, config["logging"]["log_level"]),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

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

    # Load adapter if specified
    if adapter_path and os.path.exists(adapter_path):
        logger.info(f"Loading adapter from {adapter_path}")
        model.load_adapter(adapter_path)

    # Load evaluation dataset
    coco_val = COCODataset(
        image_dir=config["paths"]["coco_val_images"],
        annotation_file=config["paths"]["coco_val_annotations"],
        caption_file=config["paths"]["coco_val_captions"],
    )

    # Optional: compute or load PMI scores for filtering
    pmi_scores = None
    pmi_cache = config["pmi"].get("cache_file")
    if pmi_cache and os.path.exists(pmi_cache):
        logger.info(f"Loading PMI cache from {pmi_cache}")
        pmi_scores = load_pmi_cache(pmi_cache)
    elif config["evaluation"]["custom"].get("min_pmi", 0) > 0:
        logger.info("Computing PMI scores from COCO captions...")
        coco_train = COCODataset(
            image_dir=config["paths"]["coco_train_images"],
            annotation_file=config["paths"]["coco_train_annotations"],
            caption_file=config["paths"]["coco_train_captions"],
        )
        pmi_scores = compute_npmi(
            coco_train,
            min_count=config["pmi"].get("min_count", 5),
        )
        if pmi_cache:
            save_pmi_cache(pmi_scores, pmi_cache)

    eval_dataset = FilteredEvalDataset(
        coco_dataset=coco_val,
        pmi_scores=pmi_scores,
        min_pmi=config["evaluation"]["custom"].get("min_pmi", 0.0),
        max_samples=config["evaluation"]["custom"]["max_eval_samples"],
        seed=config["seed"],
    )

    result_logger = ResultLogger(
        results_file=config["logging"]["results_file"],
        results_csv=config["logging"]["results_csv"],
        qualitative_dir=config["logging"]["qualitative_dir"],
    )

    evaluator = CustomEvaluator(
        llava_model=model,
        eval_dataset=eval_dataset,
        result_logger=result_logger,
        model_name=model_name,
    )

    return evaluator.evaluate()


def main(config_path: str = "configs/config.yaml") -> None:
    """Run intervention tests for all available models."""
    config = load_config(config_path)

    models_to_test = [
        ("vanilla", None),
    ]

    # Check for trained checkpoints
    sft_path = os.path.join(config["paths"]["checkpoint_dir"], "sft", "final")
    if os.path.exists(sft_path):
        models_to_test.append(("sft", sft_path))

    dpo_path = os.path.join(config["paths"]["checkpoint_dir"], "dpo", "final")
    if os.path.exists(dpo_path):
        models_to_test.append(("random_dpo", dpo_path))

    for model_name, adapter_path in models_to_test:
        logger.info(f"\n{'='*60}")
        logger.info(f"Intervention test: {model_name}")
        logger.info(f"{'='*60}")
        results = run_intervention_test(config, model_name, adapter_path)
        logger.info(f"  Gap: {results['intervention_gap']:.4f}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run intervention tests")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", default=None,
                        help="Specific model to test (vanilla/sft/random_dpo)")
    parser.add_argument("--adapter", default=None,
                        help="Path to LoRA adapter")
    args = parser.parse_args()

    if args.model:
        config = load_config(args.config)
        run_intervention_test(config, args.model, args.adapter)
    else:
        main(args.config)
