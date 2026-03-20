"""
pmi.py — Pointwise Mutual Information computation from COCO captions.

Computes PMI and Normalized PMI (NPMI) between object pairs based on
their co-occurrence in COCO captions. Used for correlation-aware DPO
and evaluation filtering.
"""

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from data.coco_loader import COCODataset


def _object_in_caption(caption: str, obj: str) -> bool:
    """Check if an object name appears in a caption using word boundaries.

    Args:
        caption: Caption text.
        obj: Object name to search for.

    Returns:
        True if found.
    """
    pattern = r"\b" + re.escape(obj.lower()) + r"\b"
    return bool(re.search(pattern, caption.lower()))


def compute_pmi(
    coco_dataset: COCODataset,
    object_vocabulary: Optional[List[str]] = None,
    min_count: int = 5,
) -> Dict[Tuple[str, str], float]:
    """Compute Pointwise Mutual Information between object pairs from captions.

    PMI(A, B) = log( P(A, B) / (P(A) * P(B)) )

    Where P(A) is the fraction of captions mentioning A, and P(A, B) is the
    fraction of captions mentioning both A and B.

    Args:
        coco_dataset: The COCODataset to extract captions from.
        object_vocabulary: List of object names. Defaults to all COCO categories.
        min_count: Minimum number of caption occurrences for an object to be
                   included. Avoids noise from rare objects.

    Returns:
        Dict mapping (A, B) tuples to PMI values.
    """
    if object_vocabulary is None:
        object_vocabulary = coco_dataset.all_object_names

    # Collect all captions
    all_captions: List[str] = []
    for image_id in coco_dataset.image_ids:
        captions = coco_dataset.get_captions_for_image(image_id)
        all_captions.extend(captions)

    n_captions = len(all_captions)
    if n_captions == 0:
        return {}

    # Count single object occurrences
    single_counts: Counter = Counter()
    for caption in all_captions:
        for obj in object_vocabulary:
            if _object_in_caption(caption, obj):
                single_counts[obj] += 1

    # Filter by min_count
    valid_objects = [
        obj for obj in object_vocabulary if single_counts[obj] >= min_count
    ]

    # Count co-occurrences
    pair_counts: Counter = Counter()
    for caption in all_captions:
        mentioned = [obj for obj in valid_objects if _object_in_caption(caption, obj)]
        for i, a in enumerate(mentioned):
            for b in mentioned[i + 1:]:
                pair_counts[(a, b)] += 1
                pair_counts[(b, a)] += 1

    # Compute PMI
    pmi_scores: Dict[Tuple[str, str], float] = {}
    for (a, b), joint_count in pair_counts.items():
        p_a = single_counts[a] / n_captions
        p_b = single_counts[b] / n_captions
        p_ab = joint_count / n_captions

        if p_a > 0 and p_b > 0 and p_ab > 0:
            pmi_scores[(a, b)] = math.log(p_ab / (p_a * p_b))

    return pmi_scores


def compute_npmi(
    coco_dataset: COCODataset,
    object_vocabulary: Optional[List[str]] = None,
    min_count: int = 5,
) -> Dict[Tuple[str, str], float]:
    """Compute Normalized PMI between object pairs.

    NPMI(A, B) = PMI(A, B) / (-log P(A, B))

    NPMI is bounded in [-1, 1], where 1 indicates perfect co-occurrence.

    Args:
        coco_dataset: The COCODataset to extract captions from.
        object_vocabulary: List of object names.
        min_count: Minimum caption count threshold.

    Returns:
        Dict mapping (A, B) tuples to NPMI values.
    """
    if object_vocabulary is None:
        object_vocabulary = coco_dataset.all_object_names

    # Collect all captions
    all_captions: List[str] = []
    for image_id in coco_dataset.image_ids:
        captions = coco_dataset.get_captions_for_image(image_id)
        all_captions.extend(captions)

    n_captions = len(all_captions)
    if n_captions == 0:
        return {}

    # Count single occurrences
    single_counts: Counter = Counter()
    for caption in all_captions:
        for obj in object_vocabulary:
            if _object_in_caption(caption, obj):
                single_counts[obj] += 1

    valid_objects = [
        obj for obj in object_vocabulary if single_counts[obj] >= min_count
    ]

    # Count co-occurrences
    pair_counts: Counter = Counter()
    for caption in all_captions:
        mentioned = [obj for obj in valid_objects if _object_in_caption(caption, obj)]
        for i, a in enumerate(mentioned):
            for b in mentioned[i + 1:]:
                pair_counts[(a, b)] += 1
                pair_counts[(b, a)] += 1

    # Compute NPMI
    npmi_scores: Dict[Tuple[str, str], float] = {}
    for (a, b), joint_count in pair_counts.items():
        p_a = single_counts[a] / n_captions
        p_b = single_counts[b] / n_captions
        p_ab = joint_count / n_captions

        if p_a > 0 and p_b > 0 and p_ab > 0:
            pmi = math.log(p_ab / (p_a * p_b))
            h_ab = -math.log(p_ab)
            if h_ab > 0:
                npmi_scores[(a, b)] = pmi / h_ab

    return npmi_scores


def save_pmi_cache(
    pmi_scores: Dict[Tuple[str, str], float],
    cache_file: str,
) -> None:
    """Save PMI scores to a JSON cache file.

    Args:
        pmi_scores: PMI score dictionary.
        cache_file: Path to output JSON file.
    """
    # Convert tuple keys to strings for JSON serialization
    serializable = {f"{a}||{b}": v for (a, b), v in pmi_scores.items()}
    Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w") as f:
        json.dump(serializable, f, indent=2)


def load_pmi_cache(cache_file: str) -> Dict[Tuple[str, str], float]:
    """Load PMI scores from a JSON cache file.

    Args:
        cache_file: Path to the cached PMI JSON file.

    Returns:
        PMI score dictionary.
    """
    with open(cache_file, "r") as f:
        raw = json.load(f)
    return {
        tuple(k.split("||")): v  # type: ignore[misc]
        for k, v in raw.items()
    }
