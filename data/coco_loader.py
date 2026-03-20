"""
coco_loader.py — COCO dataset loading and object extraction.

Loads images, instance annotations, and captions from MS COCO.
Provides per-image object sets derived strictly from annotations (not captions).
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Set, Optional, Tuple

from pycocotools.coco import COCO
from PIL import Image


@dataclass
class COCOSample:
    """A single COCO sample with image metadata, objects, and captions."""

    image_id: int
    image_path: str
    objects: List[str]
    captions: List[str]
    width: int = 0
    height: int = 0


class COCODataset:
    """Wrapper around pycocotools for loading COCO images, annotations, captions.

    Extracts object names strictly from instance annotations, NOT from captions.

    Args:
        image_dir: Path to the image directory (e.g., train2017 or val2014).
        annotation_file: Path to instances annotation JSON.
        caption_file: Path to captions annotation JSON (optional).
    """

    def __init__(
        self,
        image_dir: str,
        annotation_file: str,
        caption_file: Optional[str] = None,
    ):
        self.image_dir = image_dir
        self.coco = COCO(annotation_file)

        self.coco_captions = None
        if caption_file and os.path.exists(caption_file):
            self.coco_captions = COCO(caption_file)

        # Build category ID → name mapping
        self.cat_id_to_name: Dict[int, str] = {
            cat["id"]: cat["name"]
            for cat in self.coco.loadCats(self.coco.getCatIds())
        }
        self.all_object_names: List[str] = sorted(set(self.cat_id_to_name.values()))

        # Cache image IDs
        self.image_ids: List[int] = sorted(self.coco.getImgIds())

    def __len__(self) -> int:
        return len(self.image_ids)

    def get_image_path(self, image_id: int) -> str:
        """Get the full file path for an image.

        Args:
            image_id: COCO image ID.

        Returns:
            Absolute path to the image file.
        """
        img_info = self.coco.loadImgs(image_id)[0]
        return os.path.join(self.image_dir, img_info["file_name"])

    def get_objects_for_image(self, image_id: int) -> Set[str]:
        """Extract object names from instance annotations for a given image.

        Objects come ONLY from annotations, not from captions.

        Args:
            image_id: COCO image ID.

        Returns:
            Set of object category names present in the image.
        """
        ann_ids = self.coco.getAnnIds(imgIds=image_id)
        anns = self.coco.loadAnns(ann_ids)
        objects = set()
        for ann in anns:
            cat_id = ann["category_id"]
            if cat_id in self.cat_id_to_name:
                objects.add(self.cat_id_to_name[cat_id])
        return objects

    def get_captions_for_image(self, image_id: int) -> List[str]:
        """Get captions for an image.

        Args:
            image_id: COCO image ID.

        Returns:
            List of caption strings. Empty list if no caption file was loaded.
        """
        if self.coco_captions is None:
            return []
        ann_ids = self.coco_captions.getAnnIds(imgIds=image_id)
        anns = self.coco_captions.loadAnns(ann_ids)
        return [ann["caption"] for ann in anns]

    def get_sample(self, image_id: int) -> COCOSample:
        """Get a complete sample with image path, objects, and captions.

        Args:
            image_id: COCO image ID.

        Returns:
            COCOSample dataclass.
        """
        img_info = self.coco.loadImgs(image_id)[0]
        return COCOSample(
            image_id=image_id,
            image_path=self.get_image_path(image_id),
            objects=sorted(self.get_objects_for_image(image_id)),
            captions=self.get_captions_for_image(image_id),
            width=img_info.get("width", 0),
            height=img_info.get("height", 0),
        )

    def load_image(self, image_id: int) -> Image.Image:
        """Load and return a PIL Image.

        Args:
            image_id: COCO image ID.

        Returns:
            PIL Image in RGB mode.
        """
        path = self.get_image_path(image_id)
        return Image.open(path).convert("RGB")

    def get_all_samples(
        self, max_samples: Optional[int] = None
    ) -> List[COCOSample]:
        """Get all samples (optionally capped).

        Args:
            max_samples: Maximum number of samples to return.

        Returns:
            List of COCOSample objects.
        """
        ids = self.image_ids[:max_samples] if max_samples else self.image_ids
        return [self.get_sample(img_id) for img_id in ids]

    def get_object_to_image_ids(self) -> Dict[str, List[int]]:
        """Build a mapping from object name to list of image IDs containing it.

        Returns:
            Dict mapping object name → list of image IDs.
        """
        obj_to_imgs: Dict[str, List[int]] = {
            name: [] for name in self.all_object_names
        }
        for image_id in self.image_ids:
            objects = self.get_objects_for_image(image_id)
            for obj in objects:
                obj_to_imgs[obj].append(image_id)
        return obj_to_imgs
