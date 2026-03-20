"""
logging.py — Result logging and qualitative example saving.

Provides structured logging of evaluation results to JSON/CSV,
and saving of qualitative examples with images and model outputs.
"""

import json
import os
import csv
import shutil
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any
from pathlib import Path


@dataclass
class EvalResult:
    """Structured evaluation result for one model × one eval run."""

    model: str
    evaluation_type: str               # "custom" or "pope"
    prompt_type: str                    # "neutral", "biased", "pope"
    hallucination_rate: Optional[float] = None
    gap: Optional[float] = None
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Flatten extra into the top-level dict
        extra = d.pop("extra", {})
        d.update(extra)
        return d


class ResultLogger:
    """Save evaluation results to JSON and CSV, with append support.

    Args:
        results_file: Path to JSON results file.
        results_csv: Path to CSV results file.
        qualitative_dir: Directory for qualitative examples.
    """

    def __init__(
        self,
        results_file: str = "outputs/results.json",
        results_csv: str = "outputs/results.csv",
        qualitative_dir: str = "outputs/qualitative",
    ):
        self.results_file = Path(results_file)
        self.results_csv = Path(results_csv)
        self.qualitative_dir = Path(qualitative_dir)

        # Create directories
        self.results_file.parent.mkdir(parents=True, exist_ok=True)
        self.results_csv.parent.mkdir(parents=True, exist_ok=True)
        self.qualitative_dir.mkdir(parents=True, exist_ok=True)

    def log_result(self, result: EvalResult) -> None:
        """Append a single result to JSON and CSV files.

        Args:
            result: Evaluation result to log.
        """
        result_dict = result.to_dict()

        # --- JSON ---
        existing: List[Dict] = []
        if self.results_file.exists():
            with open(self.results_file, "r") as f:
                try:
                    existing = json.load(f)
                except json.JSONDecodeError:
                    existing = []
        existing.append(result_dict)
        with open(self.results_file, "w") as f:
            json.dump(existing, f, indent=2)

        # --- CSV ---
        write_header = not self.results_csv.exists()
        with open(self.results_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=result_dict.keys())
            if write_header:
                writer.writeheader()
            writer.writerow(result_dict)

    def log_results(self, results: List[EvalResult]) -> None:
        """Log multiple results at once."""
        for r in results:
            self.log_result(r)

    def save_qualitative_example(
        self,
        image_id: int,
        image_path: str,
        model_name: str,
        outputs: Dict[str, str],
        ground_truth: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Save a qualitative example (image + generated text).

        Args:
            image_id: COCO image ID.
            image_path: Path to the source image.
            model_name: Name of the model.
            outputs: Dict mapping prompt_type → generated text.
            ground_truth: Optional ground-truth caption.
            metadata: Optional extra metadata (e.g., object A, B).

        Returns:
            Path to the saved example directory.
        """
        example_dir = self.qualitative_dir / model_name / str(image_id)
        example_dir.mkdir(parents=True, exist_ok=True)

        # Copy image
        if os.path.exists(image_path):
            ext = os.path.splitext(image_path)[1]
            shutil.copy2(image_path, example_dir / f"image{ext}")

        # Save outputs
        example_data = {
            "image_id": image_id,
            "model": model_name,
            "outputs": outputs,
        }
        if ground_truth:
            example_data["ground_truth"] = ground_truth
        if metadata:
            example_data["metadata"] = metadata

        with open(example_dir / "example.json", "w") as f:
            json.dump(example_data, f, indent=2)

        return str(example_dir)
