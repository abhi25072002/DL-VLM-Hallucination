"""
main.py — Unified CLI entry point for VLM Hallucination evaluation.

Usage:
    python main.py --mode baseline --config configs/config.yaml
    python main.py --mode intervention --model vanilla
    python main.py --mode pope --split adversarial
"""

import sys
import os
import argparse
import logging

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import yaml


def load_config(config_path: str) -> dict:
    """Load YAML configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="VLM Hallucination Evaluation Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all baselines (vanilla, SFT, DPO)
  python main.py --mode baseline --config configs/config.yaml

  # Run intervention test (neutral vs biased prompts)
  python main.py --mode intervention --model vanilla

  # Run POPE benchmark on adversarial split
  python main.py --mode pope --split adversarial

  # Run POPE with a fine-tuned model
  python main.py --mode pope --model sft --adapter checkpoints/sft/final
        """,
    )

    parser.add_argument(
        "--mode",
        required=True,
        choices=["baseline", "intervention", "pope"],
        help="Execution mode: baseline (train+eval), intervention (custom eval), pope (benchmark)",
    )
    parser.add_argument(
        "--model",
        default=None,
        choices=["vanilla", "sft", "random_dpo"],
        help="Specific model to evaluate (default: run all)",
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to configuration YAML (default: configs/config.yaml)",
    )
    parser.add_argument(
        "--adapter",
        default=None,
        help="Path to LoRA adapter checkpoint (for fine-tuned models)",
    )
    parser.add_argument(
        "--split",
        default="adversarial",
        choices=["adversarial", "popular", "random"],
        help="POPE split (only used with --mode pope)",
    )

    args = parser.parse_args()

    # Setup logging
    config = load_config(args.config)
    logging.basicConfig(
        level=getattr(logging, config["logging"]["log_level"]),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger(__name__)

    logger.info(f"Running mode: {args.mode}")

    if args.mode == "baseline":
        from experiments.run_baselines import main as run_baselines_main
        run_baselines_main(args.config)

    elif args.mode == "intervention":
        from experiments.run_intervention import run_intervention_test, main as run_intervention_main

        if args.model:
            run_intervention_test(config, args.model, args.adapter)
        else:
            run_intervention_main(args.config)

    elif args.mode == "pope":
        from experiments.run_pope import run_pope_eval, main as run_pope_main

        if args.model:
            run_pope_eval(config, args.model, args.adapter, args.split)
        else:
            run_pope_main(args.config)


if __name__ == "__main__":
    main()
