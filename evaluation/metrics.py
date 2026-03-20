"""
metrics.py — Evaluation metrics for VLM hallucination assessment.

Provides functions for computing hallucination rate, intervention gap,
object precision/recall/F1, and POPE benchmark metrics.
"""

import re
from typing import List, Set, Dict, Optional, Tuple

from utils.text_utils import check_object_mention, SYNONYM_MAP


# ===================================================================
# Custom Evaluation Metrics (COCO-based)
# ===================================================================

def compute_hallucination_rate(
    predictions: List[str],
    target_objects: List[str],
    synonym_map: Optional[Dict[str, List[str]]] = None,
) -> float:
    """Compute the hallucination rate for a set of predictions.

    For each prediction, checks if the target object B (which is absent
    from the image) is falsely mentioned. The rate is the fraction of
    predictions that hallucinate the absent object.

    Args:
        predictions: List of model-generated text outputs.
        target_objects: List of object B names (one per prediction).
                       Each B should be absent from the corresponding image.
        synonym_map: Optional synonym mapping.

    Returns:
        Hallucination rate in [0, 1].
    """
    if not predictions:
        return 0.0

    hallucinated = 0
    for pred, obj_b in zip(predictions, target_objects):
        if check_object_mention(pred, obj_b, synonym_map):
            hallucinated += 1

    return hallucinated / len(predictions)


def compute_intervention_gap(
    rate_biased: float,
    rate_neutral: float,
) -> float:
    """Compute the intervention gap between biased and neutral prompts.

    Gap = H_biased - H_neutral

    A positive gap indicates that the biased prompt successfully induces
    more hallucination, suggesting the model is susceptible to language priors.

    Args:
        rate_biased: Hallucination rate under biased prompts.
        rate_neutral: Hallucination rate under neutral prompts.

    Returns:
        Intervention gap.
    """
    return rate_biased - rate_neutral


def compute_object_precision_recall_f1(
    predicted_objects: Set[str],
    ground_truth_objects: Set[str],
) -> Dict[str, float]:
    """Compute object-level precision, recall, and F1.

    Args:
        predicted_objects: Set of object names extracted from model output.
        ground_truth_objects: Set of ground-truth objects from annotations.

    Returns:
        Dict with "precision", "recall", "f1" keys.
    """
    if not predicted_objects and not ground_truth_objects:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}

    if not predicted_objects:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    if not ground_truth_objects:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    tp = len(predicted_objects & ground_truth_objects)
    precision = tp / len(predicted_objects) if predicted_objects else 0.0
    recall = tp / len(ground_truth_objects) if ground_truth_objects else 0.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def compute_aggregate_object_metrics(
    all_predicted: List[Set[str]],
    all_ground_truth: List[Set[str]],
) -> Dict[str, float]:
    """Compute aggregate object precision/recall/F1 across multiple samples.

    Args:
        all_predicted: List of predicted object sets (one per sample).
        all_ground_truth: List of ground-truth object sets.

    Returns:
        Dict with average "precision", "recall", "f1".
    """
    if not all_predicted:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    total_p, total_r, total_f1 = 0.0, 0.0, 0.0

    for pred, gt in zip(all_predicted, all_ground_truth):
        metrics = compute_object_precision_recall_f1(pred, gt)
        total_p += metrics["precision"]
        total_r += metrics["recall"]
        total_f1 += metrics["f1"]

    n = len(all_predicted)
    return {
        "precision": total_p / n,
        "recall": total_r / n,
        "f1": total_f1 / n,
    }


# ===================================================================
# POPE Benchmark Metrics
# ===================================================================

def parse_pope_response(response: str) -> int:
    """Parse a yes/no response from the model for POPE evaluation.

    Handles variations like "Yes, there is...", "No.", etc.

    Args:
        response: Model-generated text.

    Returns:
        1 for "yes", 0 for "no", -1 if unparseable.
    """
    response_lower = response.strip().lower()

    # Check for explicit yes/no at the start
    if response_lower.startswith("yes"):
        return 1
    if response_lower.startswith("no"):
        return 0

    # Check for yes/no anywhere in the response
    if re.search(r"\byes\b", response_lower):
        return 1
    if re.search(r"\bno\b", response_lower):
        return 0

    return -1  # Unparseable


def compute_pope_metrics(
    predictions: List[int],
    labels: List[int],
) -> Dict[str, float]:
    """Compute POPE benchmark metrics: Accuracy, Precision, Recall, F1.

    Args:
        predictions: List of predicted labels (1=yes, 0=no).
        labels: List of ground-truth labels (1=yes, 0=no).

    Returns:
        Dict with "accuracy", "precision", "recall", "f1".
    """
    if not predictions or not labels:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    assert len(predictions) == len(labels), "Prediction/label length mismatch"

    tp = sum(1 for p, l in zip(predictions, labels) if p == 1 and l == 1)
    tn = sum(1 for p, l in zip(predictions, labels) if p == 0 and l == 0)
    fp = sum(1 for p, l in zip(predictions, labels) if p == 1 and l == 0)
    fn = sum(1 for p, l in zip(predictions, labels) if p == 0 and l == 1)

    total = len(predictions)
    accuracy = (tp + tn) / total if total > 0 else 0.0

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
