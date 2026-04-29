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
        choices=["baseline", "intervention", "pope", "ct_dpo", "h2_scale", "h3_analysis", "visualize"],
        help=(
            "Execution mode:\n"
            "  baseline     — train Vanilla + SFT + Random DPO, then evaluate\n"
            "  intervention — neutral vs biased prompt gap test\n"
            "  pope         — POPE benchmark evaluation\n"
            "  ct_dpo       — H1: train CT-DPO and compare with baselines\n"
            "  h2_scale     — H2: dataset scale experiment (5k/10k/20k pairs)\n"
            "  h3_analysis  — H3: FP/FN behavioral shift analysis\n"
            "  visualize    — generate all paper figures"
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        choices=["vanilla", "sft", "random_dpo", "ct_dpo"],
        help="Specific model to evaluate (default: run all)",
    )
    parser.add_argument(
        "--pairs_file",
        default=None,
        help="Path to CT preference pairs JSON (used with --mode ct_dpo / h2_scale)",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=None,
        help="Dataset sizes for H2 scale experiment (e.g. --sizes 5000 10000 20000)",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=50,
        help="POPE samples per model for H3 analysis (default: 50)",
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

    elif args.mode == "ct_dpo":
        from experiments.run_ct_dpo import main as run_ct_dpo_main

        run_ct_dpo_main(
            config_path=args.config,
            pairs_file=args.pairs_file,
            pope_split=args.split,
        )

    elif args.mode == "h2_scale":
        from experiments.run_h2_scale import main as run_h2_main

        run_h2_main(
            config_path=args.config,
            pairs_file=args.pairs_file,
            sizes=args.sizes,
        )

    elif args.mode == "h3_analysis":
        from experiments.run_h3_analysis import main as run_h3_main

        run_h3_main(config_path=args.config, n_samples=args.n_samples)

    elif args.mode == "visualize":
        from visualization.plot_results import main as run_viz_main

        run_viz_main()


if __name__ == "__main__":
    main()
