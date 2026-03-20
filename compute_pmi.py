"""
Script to pre-compute Pointwise Mutual Information (PMI) scores from COCO captions.
This caches the co-occurrence statistics of objects so that downstream evaluation
scripts don't have to re-calculate them every run.
"""

import os
import yaml
from data.coco_loader import COCODataset
from data.pmi import compute_npmi, save_pmi_cache

def main():
    print("Loading configuration...")
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    paths = config.get("paths", {})
    
    # Ensure all required paths are present
    required_paths = ["coco_train_images", "coco_train_annotations", "coco_train_captions"]
    for p in required_paths:
        if p not in paths:
            raise ValueError(f"Missing required path in config.yaml: {p}")

    print(f"Loading COCO Dataset from {paths['coco_train_images']}...")
    coco = COCODataset(
        image_dir=paths["coco_train_images"],
        annotation_file=paths["coco_train_annotations"],
        caption_file=paths["coco_train_captions"],
    )
    
    print("Computing Normalized PMI (NPMI) scores across all captions...")
    print("This requires counting object co-occurrences and may take a minute or two.")
    
    # Compute NPMI, filtering out rare pairs that appear less than 5 times
    npmi = compute_npmi(coco, min_count=5)
    
    # Ensure outputs directory exists
    os.makedirs("outputs", exist_ok=True)
    cache_path = "outputs/pmi_cache.json"
    
    save_pmi_cache(npmi, cache_path)
    print(f"\nDone! Computed NPMI for {len(npmi)} valid object pairs.")
    print(f"Cache successfully saved to: {cache_path}")

if __name__ == "__main__":
    main()
