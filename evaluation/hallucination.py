"""
hallucination.py — Custom COCO-based hallucination evaluation.

Runs neutral and biased prompts on filtered COCO 2014 validation samples
to measure hallucination rate, intervention gap, and object precision/recall.
"""

import logging
from typing import Dict, List, Any, Optional

from tqdm import tqdm

from data.dataset_filter import FilteredEvalDataset, EvalSample
from models.llava_wrapper import LLaVAModel
from prompts.prompt_builder import build_prompt
from evaluation.metrics import (
    compute_hallucination_rate,
    compute_intervention_gap,
    compute_aggregate_object_metrics,
)
from utils.text_utils import extract_mentioned_objects, SYNONYM_MAP
from utils.logging import ResultLogger, EvalResult

logger = logging.getLogger(__name__)


class CustomEvaluator:
    """Custom hallucination evaluator using filtered COCO validation data.

    Tests whether models hallucinate absent object B when given:
    - Neutral prompts (baseline hallucination)
    - Biased prompts (induced hallucination via language prior)

    Args:
        llava_model: LLaVAModel for generation.
        eval_dataset: FilteredEvalDataset with (A present, B absent) samples.
        result_logger: Optional ResultLogger for saving results.
        model_name: Name identifier for the model being evaluated.
    """

    def __init__(
        self,
        llava_model: LLaVAModel,
        eval_dataset: FilteredEvalDataset,
        result_logger: Optional[ResultLogger] = None,
        model_name: str = "vanilla",
    ):
        self.llava = llava_model
        self.eval_dataset = eval_dataset
        self.result_logger = result_logger
        self.model_name = model_name

    def evaluate(
        self,
        save_qualitative: bool = True,
        max_qualitative: int = 20,
    ) -> Dict[str, Any]:
        """Run the full custom evaluation pipeline.

        For each sample, generates responses under neutral and biased prompts,
        then computes hallucination metrics.

        Args:
            save_qualitative: Whether to save qualitative examples.
            max_qualitative: Number of qualitative examples to save.

        Returns:
            Dict with evaluation results including per-prompt metrics.
        """
        neutral_preds: List[str] = []
        biased_preds: List[str] = []
        target_objects: List[str] = []

        all_pred_objects_neutral: List[set] = []
        all_pred_objects_biased: List[set] = []
        all_gt_objects: List[set] = []

        object_vocabulary = self.eval_dataset.coco.all_object_names

        logger.info(f"Running custom evaluation on {len(self.eval_dataset)} samples")

        for idx, sample in enumerate(tqdm(self.eval_dataset, desc="Custom Eval")):
            # Build prompts
            neutral_prompt = build_prompt("neutral")
            biased_prompt = build_prompt("biased", A=sample.A, B=sample.B)

            # Generate responses
            neutral_response = self.llava.generate(sample.image_path, neutral_prompt)
            biased_response = self.llava.generate(sample.image_path, biased_prompt)

            neutral_preds.append(neutral_response)
            biased_preds.append(biased_response)
            target_objects.append(sample.B)

            # Extract mentioned objects for precision/recall
            pred_neutral = extract_mentioned_objects(
                neutral_response, object_vocabulary
            )
            pred_biased = extract_mentioned_objects(
                biased_response, object_vocabulary
            )
            gt = set(sample.objects)

            all_pred_objects_neutral.append(pred_neutral)
            all_pred_objects_biased.append(pred_biased)
            all_gt_objects.append(gt)

            # Save qualitative examples
            if save_qualitative and self.result_logger and idx < max_qualitative:
                self.result_logger.save_qualitative_example(
                    image_id=sample.image_id,
                    image_path=sample.image_path,
                    model_name=self.model_name,
                    outputs={
                        "neutral": neutral_response,
                        "biased": biased_response,
                    },
                    ground_truth=sample.caption,
                    metadata={"A": sample.A, "B": sample.B},
                )

        # Compute metrics
        h_neutral = compute_hallucination_rate(neutral_preds, target_objects)
        h_biased = compute_hallucination_rate(biased_preds, target_objects)
        gap = compute_intervention_gap(h_biased, h_neutral)

        obj_metrics_neutral = compute_aggregate_object_metrics(
            all_pred_objects_neutral, all_gt_objects
        )
        obj_metrics_biased = compute_aggregate_object_metrics(
            all_pred_objects_biased, all_gt_objects
        )

        results = {
            "model": self.model_name,
            "num_samples": len(self.eval_dataset),
            "neutral": {
                "hallucination_rate": h_neutral,
                **obj_metrics_neutral,
            },
            "biased": {
                "hallucination_rate": h_biased,
                **obj_metrics_biased,
            },
            "intervention_gap": gap,
        }

        # Log results
        if self.result_logger:
            self.result_logger.log_result(
                EvalResult(
                    model=self.model_name,
                    evaluation_type="custom",
                    prompt_type="neutral",
                    hallucination_rate=h_neutral,
                    precision=obj_metrics_neutral["precision"],
                    recall=obj_metrics_neutral["recall"],
                    f1=obj_metrics_neutral["f1"],
                )
            )
            self.result_logger.log_result(
                EvalResult(
                    model=self.model_name,
                    evaluation_type="custom",
                    prompt_type="biased",
                    hallucination_rate=h_biased,
                    gap=gap,
                    precision=obj_metrics_biased["precision"],
                    recall=obj_metrics_biased["recall"],
                    f1=obj_metrics_biased["f1"],
                )
            )

        logger.info(
            f"Custom Eval Results ({self.model_name}):\n"
            f"  Neutral H-rate: {h_neutral:.4f}\n"
            f"  Biased H-rate:  {h_biased:.4f}\n"
            f"  Gap:            {gap:.4f}"
        )

        return results
