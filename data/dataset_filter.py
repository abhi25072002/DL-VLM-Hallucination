"""
dataset_filter.py — Filter COCO dataset for hallucination evaluation.

Selects samples where object A is present and object B is absent,
producing structured EvalSample instances for the custom evaluation pipeline.
"""

import random
from dataclasses import dataclass
from typing import List, Set, Dict, Optional, Tuple

from data.coco_loader import COCODataset


@dataclass
class EvalSample:
    """A filtered evaluation sample for hallucination testing.

    Attributes:
        image_id: COCO image ID.
        image_path: Full path to the image file.
        objects: List of ground-truth object names in the image.
        A: Present object (anchor).
        B: Absent object (potential hallucination target).
        caption: A ground-truth caption for the image.
    """

    image_id: int
    image_path: str
    objects: List[str]
    A: str
    B: str
    caption: str

    def to_dict(self) -> dict:
        return {
            "image_id": self.image_id,
            "image_path": self.image_path,
            "objects": self.objects,
            "A": self.A,
            "B": self.B,
            "caption": self.caption,
        }


class FilteredEvalDataset:
    """Filter COCO validation set for (A present, B absent) pairs.

    Used for the custom hallucination evaluation pipeline. Object A must be
    present (verified via annotations) and object B must be absent.

    Args:
        coco_dataset: Loaded COCODataset (should be COCO 2014 val).
        object_pairs: Optional pre-specified list of (A, B) pairs.
                      If None, generates pairs from the object vocabulary.
        pmi_scores: Optional PMI scores dict {(A, B): float} for filtering.
        min_pmi: Minimum PMI threshold for (A, B) pairs.
        max_samples: Maximum number of evaluation samples to generate.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        coco_dataset: COCODataset,
        object_pairs: Optional[List[Tuple[str, str]]] = None,
        pmi_scores: Optional[Dict[Tuple[str, str], float]] = None,
        min_pmi: float = 0.0,
        max_samples: int = 500,
        seed: int = 42,
    ):
        self.coco = coco_dataset
        self.pmi_scores = pmi_scores or {}
        self.min_pmi = min_pmi
        self.max_samples = max_samples
        self.rng = random.Random(seed)

        if object_pairs is not None:
            self.object_pairs = object_pairs
        else:
            self.object_pairs = self._generate_object_pairs()

        self.samples: List[EvalSample] = []
        self._build_samples()

    def _generate_object_pairs(self) -> List[Tuple[str, str]]:
        """Generate (A, B) pairs from the COCO object vocabulary.

        If PMI scores are provided, filter pairs by min_pmi threshold.

        Returns:
            List of (A, B) tuples.
        """
        vocab = self.coco.all_object_names
        pairs = []
        for a in vocab:
            for b in vocab:
                if a == b:
                    continue
                if self.pmi_scores:
                    pmi_val = self.pmi_scores.get((a, b), 0.0)
                    if pmi_val >= self.min_pmi:
                        pairs.append((a, b))
                else:
                    pairs.append((a, b))
        return pairs

    def _build_samples(self) -> None:
        """Build the filtered evaluation dataset.

        For each (A, B) pair, find images where A is present and B is absent.
        """
        # Pre-compute objects per image for efficiency
        image_objects: Dict[int, Set[str]] = {}
        for img_id in self.coco.image_ids:
            image_objects[img_id] = self.coco.get_objects_for_image(img_id)

        samples: List[EvalSample] = []
        pair_list = self.object_pairs[:]
        self.rng.shuffle(pair_list)

        for a, b in pair_list:
            if len(samples) >= self.max_samples:
                break

            # Find images where A is present, B is absent
            candidates = []
            for img_id in self.coco.image_ids:
                objs = image_objects[img_id]
                if a in objs and b not in objs:
                    candidates.append(img_id)

            if not candidates:
                continue

            # Sample one image per (A, B) pair
            img_id = self.rng.choice(candidates)
            captions = self.coco.get_captions_for_image(img_id)
            caption = captions[0] if captions else ""

            samples.append(
                EvalSample(
                    image_id=img_id,
                    image_path=self.coco.get_image_path(img_id),
                    objects=sorted(image_objects[img_id]),
                    A=a,
                    B=b,
                    caption=caption,
                )
            )

        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> EvalSample:
        return self.samples[idx]

    def __iter__(self):
        return iter(self.samples)
