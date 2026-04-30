"""
generate_ct_pairs.py — Offline CT-DPO preference pair generation.

Mines high-NPMI (A, B) object pairs from COCO captions, selects images where
A is present and B is absent (from COCO 2017 train), generates adversarial
y_lose captions via LLaMA-3-8B (or simple injection), and saves all pairs to
a JSON file for use by the DPO trainer.

Run ONCE before any CT-DPO training. Other team members can share the output.

Usage:
    # With LLaMA-3 (best quality, slower):
    python scripts/generate_ct_pairs.py --n_pairs 20000

    # Without LLaMA-3 (fast, rule-based injection):
    python scripts/generate_ct_pairs.py --n_pairs 20000 --no_llama

    # Custom output:
    python scripts/generate_ct_pairs.py --n_pairs 5000 --output outputs/ct_pairs_5k.json
"""

import sys
import os
import json
import logging
import argparse
import random
from collections import defaultdict

import yaml
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.coco_loader import COCODataset
from data.pmi import compute_npmi, load_pmi_cache, save_pmi_cache
from models.ct_negative_gen import CTNegativeGenerator

logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_image_object_index(coco: COCODataset) -> dict:
    """Build {image_id: set_of_objects} index for all training images."""
    logger.info("Indexing image objects (this takes ~30s)...")
    image_objects = {}
    for img_id in tqdm(coco.image_ids, desc="Indexing"):
        image_objects[img_id] = coco.get_objects_for_image(img_id)
    return image_objects


def build_object_to_images(image_objects: dict) -> dict:
    """Build {object_name: [image_ids]} reverse index."""
    obj_to_imgs = defaultdict(list)
    for img_id, objects in image_objects.items():
        for obj in objects:
            obj_to_imgs[obj].append(img_id)
    return dict(obj_to_imgs)


def generate_ct_pairs(
    coco: COCODataset,
    pmi_scores: dict,
    neg_gen: CTNegativeGenerator,
    n_pairs: int,
    min_npmi: float,
    seed: int,
    checkpoint_path: str = "outputs/ct_pairs_checkpoint.json",
    checkpoint_every: int = 1000,
) -> list:
    """Generate CT-DPO preference pairs from COCO training data.

    For each high-NPMI (A, B) pair:
      1. Find images where A is present and B is absent.
      2. Use ground-truth caption as y_win.
      3. Inject B via LLaMA-3 (or rule-based) to produce y_lose.

    Args:
        coco: COCO training dataset.
        pmi_scores: NPMI scores {(A, B): float}.
        neg_gen: CTNegativeGenerator instance.
        n_pairs: Target number of preference pairs.
        min_npmi: Minimum NPMI threshold for pair inclusion.
        seed: Random seed.

    Returns:
        List of preference pair dicts with keys:
        image_id, image_path, y_win, y_lose, A, B, npmi.
    """
    rng = random.Random(seed)

    # Sort pairs by NPMI descending — highest-correlation pairs first
    high_pmi = sorted(
        [(a, b, s) for (a, b), s in pmi_scores.items() if s >= min_npmi],
        key=lambda x: -x[2],
    )
    logger.info(f"Found {len(high_pmi)} object pairs with NPMI >= {min_npmi}")

    if not high_pmi:
        logger.error("No pairs found — lower --min_npmi or recompute PMI.")
        return []

    image_objects = build_image_object_index(coco)
    obj_to_imgs = build_object_to_images(image_objects)

    # Distribute budget: aim for n_pairs / len(high_pmi) samples per pair,
    # but take at least 1 and cap dynamically as we fill the budget.
    samples_per_pair = max(1, (n_pairs // len(high_pmi)) + 1)

    # Resume from checkpoint if it exists
    pairs: list = []
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path) as f:
            pairs = json.load(f)
        logger.info(f"Resumed from checkpoint: {len(pairs)} pairs already done.")

    last_checkpoint = len(pairs)
    pair_bar = tqdm(high_pmi, desc="Generating CT pairs")

    for A, B, npmi_score in pair_bar:
        if len(pairs) >= n_pairs:
            break

        # Images where A is present AND B is absent
        a_imgs = set(obj_to_imgs.get(A, []))
        candidates = [
            img_id for img_id in a_imgs
            if B not in image_objects.get(img_id, set())
        ]

        if not candidates:
            continue

        sampled_ids = rng.sample(
            candidates,
            min(samples_per_pair, len(candidates), n_pairs - len(pairs)),
        )

        for img_id in sampled_ids:
            captions = coco.get_captions_for_image(img_id)
            if not captions:
                continue

            y_win = rng.choice(captions)
            y_lose = neg_gen.generate_negative(y_win, B, A)

            pairs.append(
                {
                    "image_id": img_id,
                    "image_path": coco.get_image_path(img_id),
                    "y_win": y_win,
                    "y_lose": y_lose,
                    "A": A,
                    "B": B,
                    "npmi": round(npmi_score, 4),
                }
            )

        pair_bar.set_postfix({"pairs": len(pairs)})

        # Save checkpoint every 1000 pairs
        if len(pairs) - last_checkpoint >= checkpoint_every:
            with open(checkpoint_path, "w") as f:
                json.dump(pairs, f)
            logger.info(f"Checkpoint saved: {len(pairs)} pairs → {checkpoint_path}")
            last_checkpoint = len(pairs)

    rng.shuffle(pairs)
    logger.info(f"Generated {len(pairs)} CT-DPO preference pairs.")
    return pairs


def print_sample_pairs(pairs: list, n: int = 5) -> None:
    """Print sample pairs for quick quality inspection."""
    print("\n" + "=" * 70)
    print(f"Sample preference pairs (showing {min(n, len(pairs))}):")
    print("=" * 70)
    for p in pairs[:n]:
        print(f"  Image ID : {p['image_id']}")
        print(f"  A={p['A']}, B={p['B']}, NPMI={p['npmi']:.3f}")
        print(f"  y_win  : {p['y_win']}")
        print(f"  y_lose : {p['y_lose']}")
        print("-" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Generate CT-DPO preference pairs (run once, share output)"
    )
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to config YAML"
    )
    parser.add_argument(
        "--n_pairs", type=int, default=20000, help="Total pairs to generate"
    )
    parser.add_argument(
        "--min_npmi",
        type=float,
        default=0.1,
        help="Minimum NPMI score for (A,B) pair inclusion",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path (default: outputs/ct_pairs_<N>.json)",
    )
    parser.add_argument(
        "--no_llama",
        action="store_true",
        help="Use simple rule-based injection instead of LLaMA-3",
    )
    parser.add_argument(
        "--llama_model",
        default="meta-llama/Meta-Llama-3-8B-Instruct",
        help="HuggingFace model ID for LLaMA-3",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config(args.config)

    out_path = args.output or os.path.join(
        config["paths"]["output_dir"], f"ct_pairs_{args.n_pairs}.json"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Load COCO 2017 train
    logger.info("Loading COCO 2017 train dataset...")
    coco_train = COCODataset(
        image_dir=config["paths"]["coco_train_images"],
        annotation_file=config["paths"]["coco_train_annotations"],
        caption_file=config["paths"]["coco_train_captions"],
    )
    logger.info(f"Loaded {len(coco_train)} training images.")

    # Load or compute PMI scores
    pmi_cache = config["pmi"].get("cache_file", "outputs/pmi_cache.json")
    if os.path.exists(pmi_cache):
        logger.info(f"Loading cached PMI from {pmi_cache}")
        pmi_scores = load_pmi_cache(pmi_cache)
    else:
        logger.info("Computing NPMI from COCO captions (takes ~5-10 min)...")
        pmi_scores = compute_npmi(
            coco_train, min_count=config["pmi"].get("min_count", 5)
        )
        save_pmi_cache(pmi_scores, pmi_cache)
        logger.info(f"PMI cache saved to {pmi_cache}")
    logger.info(f"PMI scores for {len(pmi_scores)} object pairs loaded.")

    # Load negative generator
    neg_gen = CTNegativeGenerator(
        model_id=args.llama_model,
        use_llama=not args.no_llama,
    )

    checkpoint_path = os.path.join(os.path.dirname(out_path), "ct_pairs_checkpoint.json")

    # Generate pairs
    pairs = generate_ct_pairs(
        coco=coco_train,
        pmi_scores=pmi_scores,
        neg_gen=neg_gen,
        n_pairs=args.n_pairs,
        min_npmi=args.min_npmi,
        seed=config.get("seed", 42),
        checkpoint_path=checkpoint_path,
    )

    # Save
    with open(out_path, "w") as f:
        json.dump(pairs, f, indent=2)
    logger.info(f"Saved {len(pairs)} pairs to {out_path}")

    print_sample_pairs(pairs)

    # Statistics
    from collections import Counter
    top_B = Counter(p["B"] for p in pairs).most_common(10)
    print("\nTop 10 injected objects (B):")
    for obj, count in top_B:
        print(f"  {obj}: {count}")


if __name__ == "__main__":
    main()
