"""
pope_eval.py — POPE benchmark evaluation for VLMs.

Loads the official POPE dataset and evaluates model responses on the
yes/no object existence task. Supports adversarial, popular, and random splits.
"""

import json
import os
import logging
from dataclasses import dataclass
from typing import Dict, List, Any, Optional

from tqdm import tqdm

from models.llava_wrapper import LLaVAModel
from evaluation.metrics import parse_pope_response, compute_pope_metrics
from utils.logging import ResultLogger, EvalResult

logger = logging.getLogger(__name__)


@dataclass
class POPESample:
    """A single POPE benchmark sample.

    Attributes:
        image: Image filename or path.
        question: The yes/no question.
        label: Ground-truth label (1 = yes, 0 = no).
    """

    image: str
    question: str
    label: int


class POPEEvaluator:
    """Evaluator for the POPE (Polling-based Object Probing Evaluation) benchmark.

    Uses the OFFICIAL POPE dataset — does NOT generate synthetic questions.

    Supports splits:
    - adversarial (primary, recommended)
    - popular
    - random

    Args:
        llava_model: LLaVAModel for generation.
        pope_dir: Directory containing POPE annotation files.
        image_dir: Directory containing COCO images (val2014).
        split: POPE split to evaluate ("adversarial", "popular", "random").
        result_logger: Optional ResultLogger.
        model_name: Name of the model being evaluated.
        max_samples: Maximum number of samples to evaluate.
    """

    def __init__(
        self,
        llava_model: LLaVAModel,
        pope_dir: str,
        image_dir: str,
        split: str = "adversarial",
        result_logger: Optional[ResultLogger] = None,
        model_name: str = "vanilla",
        max_samples: Optional[int] = None,
    ):
        self.llava = llava_model
        self.pope_dir = pope_dir
        self.image_dir = image_dir
        self.split = split
        self.result_logger = result_logger
        self.model_name = model_name
        self.max_samples = max_samples

        self.samples = self._load_pope_data()

    def _load_pope_data(self) -> List[POPESample]:
        """Load POPE data from the specified split.

        Expects JSONL files named like:
        - coco_pope_adversarial.json
        - coco_pope_popular.json
        - coco_pope_random.json

        Each line: {"image": "...", "question": "...", "label": "yes"/"no"}

        Returns:
            List of POPESample instances.
        """
        # Try common POPE filename patterns
        possible_names = [
            f"coco_pope_{self.split}.json",
            f"coco_pope_{self.split}.jsonl",
            f"pope_{self.split}.json",
            f"pope_{self.split}.jsonl",
            f"{self.split}.json",
            f"{self.split}.jsonl",
        ]

        pope_file = None
        for name in possible_names:
            path = os.path.join(self.pope_dir, name)
            if os.path.exists(path):
                pope_file = path
                break

        if pope_file is None:
            raise FileNotFoundError(
                f"POPE file not found in {self.pope_dir} for split '{self.split}'. "
                f"Expected one of: {possible_names}"
            )

        logger.info(f"Loading POPE data from {pope_file}")

        samples = []
        with open(pope_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)

                # Parse label
                label_raw = item.get("label", item.get("answer", ""))
                if isinstance(label_raw, int):
                    label = label_raw
                elif isinstance(label_raw, str):
                    label = 1 if label_raw.lower() == "yes" else 0
                else:
                    label = 0

                # Resolve image path
                image_name = item.get("image", "")
                image_path = os.path.join(self.image_dir, image_name)

                samples.append(
                    POPESample(
                        image=image_path,
                        question=item.get("question", item.get("text", "")),
                        label=label,
                    )
                )

        if self.max_samples:
            samples = samples[:self.max_samples]

        logger.info(f"Loaded {len(samples)} POPE samples ({self.split})")
        return samples

    def _checkpoint_path(self) -> str:
        os.makedirs("outputs/pope_checkpoints", exist_ok=True)
        return f"outputs/pope_checkpoints/{self.model_name}_{self.split}.json"

    def _save_checkpoint(self, predictions, labels, raw_responses, unparseable_count):
        with open(self._checkpoint_path(), "w") as f:
            json.dump({
                "predictions": predictions,
                "labels": labels,
                "raw_responses": raw_responses,
                "unparseable_count": unparseable_count,
            }, f)

    def _load_checkpoint(self):
        path = self._checkpoint_path()
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            logger.info(f"Resuming POPE from checkpoint: {len(data['predictions'])} samples done.")
            return (
                data["predictions"],
                data["labels"],
                data["raw_responses"],
                data["unparseable_count"],
            )
        return [], [], [], 0

    def evaluate(self) -> Dict[str, Any]:
        """Run POPE benchmark evaluation.

        For each sample:
        1. Feed (image, question) to the model
        2. Parse yes/no from the response
        3. Compare with ground-truth label

        Returns:
            Dict with POPE metrics (accuracy, precision, recall, F1).
        """
        predictions, labels, raw_responses, unparseable_count = self._load_checkpoint()
        start_idx = len(predictions)

        logger.info(f"Running POPE evaluation ({self.split}) on {len(self.samples)} samples")
        if start_idx > 0:
            logger.info(f"Resuming from sample {start_idx}/{len(self.samples)}")

        for sample in tqdm(self.samples[start_idx:], desc=f"POPE ({self.split})", initial=start_idx, total=len(self.samples)):
            if not os.path.exists(sample.image):
                logger.warning(f"Image not found: {sample.image}, skipping")
                continue

            # Generate response
            response = self.llava.generate(sample.image, sample.question)
            raw_responses.append(response)

            # Parse response
            pred_label = parse_pope_response(response)

            if pred_label == -1:
                unparseable_count += 1
                logger.debug(f"Unparseable response: '{response}'")
                # Default to "yes" for unparseable (conservative for hallucination)
                pred_label = 1

            predictions.append(pred_label)
            labels.append(sample.label)

            # Checkpoint every 100 samples
            if len(predictions) % 100 == 0:
                self._save_checkpoint(predictions, labels, raw_responses, unparseable_count)
                logger.info(f"Checkpoint saved at {len(predictions)}/{len(self.samples)} samples")

        # Remove checkpoint on successful completion
        if os.path.exists(self._checkpoint_path()):
            os.remove(self._checkpoint_path())

        # Compute metrics
        metrics = compute_pope_metrics(predictions, labels)

        results = {
            "model": self.model_name,
            "split": self.split,
            "num_samples": len(predictions),
            "unparseable_count": unparseable_count,
            **metrics,
        }

        # Log results
        if self.result_logger:
            self.result_logger.log_result(
                EvalResult(
                    model=self.model_name,
                    evaluation_type="pope",
                    prompt_type=f"pope_{self.split}",
                    accuracy=metrics["accuracy"],
                    precision=metrics["precision"],
                    recall=metrics["recall"],
                    f1=metrics["f1"],
                    extra={"split": self.split, "unparseable": unparseable_count},
                )
            )

        logger.info(
            f"POPE Results ({self.model_name}, {self.split}):\n"
            f"  Accuracy:  {metrics['accuracy']:.4f}\n"
            f"  Precision: {metrics['precision']:.4f}\n"
            f"  Recall:    {metrics['recall']:.4f}\n"
            f"  F1:        {metrics['f1']:.4f}\n"
            f"  Unparseable: {unparseable_count}"
        )

        return results
