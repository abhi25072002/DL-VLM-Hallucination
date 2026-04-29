"""
run_ct_dpo.py — H1: Train CT-DPO and compare against all baselines.

Tests H1: Fine-tuning LLaVA-v1.5 with CT-DPO will improve F1-score and
Accuracy on POPE-Adversarial compared to the untrained baseline, given
identical evaluation prompts and generation settings.

Dependencies:
  - outputs/ct_pairs_10000.json  (from generate_ct_pairs.py)
  - checkpoints/sft/final        (optional, for comparison)
  - checkpoints/dpo/final        (optional, for comparison)

Usage:
    python experiments/run_ct_dpo.py --config configs/config.yaml
    python experiments/run_ct_dpo.py --pairs_file outputs/ct_pairs_10000.json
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
from data.dataset_filter import FilteredEvalDataset
from data.pmi import load_pmi_cache
from models.llava_wrapper import LLaVAModel
from models.dpo_trainer import DPOTrainer
from evaluation.hallucination import CustomEvaluator
from evaluation.pope_eval import POPEEvaluator
from utils.logging import ResultLogger

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _make_result_logger(config: dict) -> ResultLogger:
    return ResultLogger(
        results_file=config["logging"]["results_file"],
        results_csv=config["logging"]["results_csv"],
        qualitative_dir=config["logging"]["qualitative_dir"],
    )


def _make_eval_dataset(config: dict) -> FilteredEvalDataset:
    coco_val = COCODataset(
        image_dir=config["paths"]["coco_val_images"],
        annotation_file=config["paths"]["coco_val_annotations"],
        caption_file=config["paths"]["coco_val_captions"],
    )
    return FilteredEvalDataset(
        coco_dataset=coco_val,
        max_samples=config["evaluation"]["custom"]["max_eval_samples"],
        seed=config["seed"],
    )


def evaluate_model_fully(
    model: LLaVAModel,
    model_name: str,
    config: dict,
    result_logger: ResultLogger,
    eval_dataset: FilteredEvalDataset,
    pope_split: str = "adversarial",
) -> dict:
    """Run custom + POPE evaluation for a loaded model.

    Args:
        model: Loaded LLaVAModel (already in eval mode).
        model_name: Identifier string.
        config: Full config dict.
        result_logger: Logger for structured results.
        eval_dataset: Pre-built FilteredEvalDataset for custom eval.
        pope_split: POPE split to evaluate.

    Returns:
        Combined results dict with 'custom' and 'pope' keys.
    """
    # Custom hallucination eval
    custom_evaluator = CustomEvaluator(
        llava_model=model,
        eval_dataset=eval_dataset,
        result_logger=result_logger,
        model_name=model_name,
    )
    custom_results = custom_evaluator.evaluate()

    # POPE benchmark
    pope_evaluator = POPEEvaluator(
        llava_model=model,
        pope_dir=config["paths"]["pope_dir"],
        image_dir=config["paths"]["pope_image_dir"],
        split=pope_split,
        result_logger=result_logger,
        model_name=model_name,
        max_samples=config["evaluation"]["pope"].get("max_eval_samples"),
    )
    pope_results = pope_evaluator.evaluate()

    return {"custom": custom_results, f"pope_{pope_split}": pope_results}


def train_ct_dpo(
    config: dict,
    pairs_file: str,
    checkpoint_dir: str,
) -> LLaVAModel:
    """Load pre-generated CT pairs and fine-tune LLaVA via CT-DPO.

    Args:
        config: Full config dict.
        pairs_file: Path to JSON file produced by generate_ct_pairs.py.
        checkpoint_dir: Directory to save LoRA checkpoint.

    Returns:
        Trained LLaVAModel in eval mode.
    """
    logger.info("=" * 60)
    logger.info("CT-DPO Training")
    logger.info("=" * 60)

    if not os.path.exists(pairs_file):
        raise FileNotFoundError(
            f"CT pairs file not found: {pairs_file}\n"
            "Run: python scripts/generate_ct_pairs.py --n_pairs 10000"
        )

    with open(pairs_file) as f:
        ct_pairs = json.load(f)
    logger.info(f"Loaded {len(ct_pairs)} CT preference pairs from {pairs_file}")

    model = LLaVAModel(
        model_id=config["model"]["model_id"],
        torch_dtype=config["model"]["torch_dtype"],
        load_in_4bit=config["model"]["load_in_4bit"],
        max_new_tokens=config["model"]["max_new_tokens"],
    )

    # DPOTrainer uses coco_dataset only for vocabulary/metadata when
    # precomputed_pairs are provided — still need to load it
    coco_train = COCODataset(
        image_dir=config["paths"]["coco_train_images"],
        annotation_file=config["paths"]["coco_train_annotations"],
        caption_file=config["paths"]["coco_train_captions"],
    )

    pmi_scores = {}
    pmi_cache = config["pmi"].get("cache_file", "outputs/pmi_cache.json")
    if os.path.exists(pmi_cache):
        pmi_scores = load_pmi_cache(pmi_cache)

    ct_dpo_config = config.get("ct_dpo", config["dpo"])

    trainer = DPOTrainer(
        llava_model=model,
        coco_dataset=coco_train,
        config=ct_dpo_config,
        lora_config=config["lora"],
        output_dir=checkpoint_dir,
        negative_strategy="ct",
        pmi_scores=pmi_scores,
        precomputed_pairs=ct_pairs,
    )

    train_stats = trainer.train()
    logger.info(f"CT-DPO training complete: {train_stats}")

    model.model.eval()
    return model


def load_baseline_model(
    config: dict,
    model_name: str,
    adapter_path: Optional[str] = None,
) -> LLaVAModel:
    """Load a baseline model (vanilla / SFT / random_dpo) for comparison."""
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
    return model


def main(
    config_path: str = "configs/config.yaml",
    pairs_file: Optional[str] = None,
    pope_split: str = "adversarial",
    skip_baselines: bool = False,
) -> None:
    """Run H1 experiment: train CT-DPO and compare with all baselines.

    Args:
        config_path: Path to config YAML.
        pairs_file: Path to CT preference pairs JSON (overrides config).
        pope_split: POPE split to evaluate on.
        skip_baselines: If True, only evaluate CT-DPO (skip baseline re-eval).
    """
    config = load_config(config_path)
    set_seed(config["seed"])

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Resolve pairs file
    if pairs_file is None:
        pairs_file = config.get("ct_dpo", {}).get(
            "pairs_file",
            os.path.join(config["paths"]["output_dir"], "ct_pairs_10000.json"),
        )

    result_logger = _make_result_logger(config)
    eval_dataset = _make_eval_dataset(config)

    all_results = {}

    # ─── Optional: re-evaluate baselines for fair comparison ─────────────────
    if not skip_baselines:
        baseline_models = [("vanilla", None)]

        sft_path = os.path.join(config["paths"]["checkpoint_dir"], "sft", "final")
        if os.path.exists(sft_path):
            baseline_models.append(("sft", sft_path))

        dpo_path = os.path.join(config["paths"]["checkpoint_dir"], "dpo", "final")
        if os.path.exists(dpo_path):
            baseline_models.append(("random_dpo", dpo_path))

        for model_name, adapter_path in baseline_models:
            logger.info(f"\nEvaluating baseline: {model_name}")
            model = load_baseline_model(config, model_name, adapter_path)
            results = evaluate_model_fully(
                model, model_name, config, result_logger, eval_dataset, pope_split
            )
            all_results[model_name] = results
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ─── CT-DPO: Train + Evaluate ─────────────────────────────────────────────
    ct_checkpoint_dir = os.path.join(config["paths"]["checkpoint_dir"], "ct_dpo")
    ct_final_path = os.path.join(ct_checkpoint_dir, "final")

    if os.path.exists(ct_final_path):
        logger.info(f"Found existing CT-DPO checkpoint at {ct_final_path}, loading...")
        ct_model = load_baseline_model(config, "ct_dpo", ct_final_path)
    else:
        ct_model = train_ct_dpo(config, pairs_file, ct_checkpoint_dir)

    logger.info("Evaluating CT-DPO...")
    ct_results = evaluate_model_fully(
        ct_model, "ct_dpo", config, result_logger, eval_dataset, pope_split
    )
    all_results["ct_dpo"] = ct_results
    del ct_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ─── Save H1 Summary ──────────────────────────────────────────────────────
    os.makedirs(config["paths"]["output_dir"], exist_ok=True)
    h1_out = os.path.join(config["paths"]["output_dir"], "h1_results.json")
    with open(h1_out, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"H1 results saved to {h1_out}")

    # ─── Print Summary Table ──────────────────────────────────────────────────
    logger.info("\n" + "=" * 65)
    logger.info("H1 Results — POPE-Adversarial Comparison")
    logger.info("=" * 65)
    logger.info(f"{'Model':>15} {'H-Rate(N)':>10} {'Gap':>8} {'POPE-F1':>9} {'POPE-Acc':>10}")
    logger.info("-" * 65)

    for name, res in all_results.items():
        h_neutral = res.get("custom", {}).get("neutral", {}).get("hallucination_rate", 0)
        gap = res.get("custom", {}).get("intervention_gap", 0)
        pope_key = f"pope_{pope_split}"
        pope_f1 = res.get(pope_key, {}).get("f1", 0)
        pope_acc = res.get(pope_key, {}).get("accuracy", 0)
        logger.info(
            f"{name:>15} {h_neutral*100:>9.1f}% {gap*100:>7.1f}% "
            f"{pope_f1*100:>8.1f}% {pope_acc*100:>9.1f}%"
        )

    logger.info("=" * 65)

    # Hypothesis verdict
    if "vanilla" in all_results and "ct_dpo" in all_results:
        baseline_f1 = all_results["vanilla"][f"pope_{pope_split}"]["f1"]
        ct_dpo_f1 = all_results["ct_dpo"][f"pope_{pope_split}"]["f1"]
        if ct_dpo_f1 > baseline_f1:
            logger.info(
                f"H1 SUPPORTED: CT-DPO F1 ({ct_dpo_f1*100:.1f}%) > "
                f"Baseline F1 ({baseline_f1*100:.1f}%)"
            )
        else:
            logger.info(
                f"H1 NOT SUPPORTED: CT-DPO F1 ({ct_dpo_f1*100:.1f}%) <= "
                f"Baseline F1 ({baseline_f1*100:.1f}%)"
            )


if __name__ == "__main__":
    from typing import Optional

    parser = argparse.ArgumentParser(description="H1: CT-DPO vs baseline experiment")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--pairs_file",
        default=None,
        help="Path to CT preference pairs JSON (default from config)",
    )
    parser.add_argument(
        "--pope_split",
        default="adversarial",
        choices=["adversarial", "popular", "random"],
    )
    parser.add_argument(
        "--skip_baselines",
        action="store_true",
        help="Skip re-evaluating baselines (use if already done)",
    )
    args = parser.parse_args()
    main(args.config, args.pairs_file, args.pope_split, args.skip_baselines)
