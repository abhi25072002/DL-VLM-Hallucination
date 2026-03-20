# Reducing Hallucination in Vision-Language Models

A modular PyTorch framework for studying and mitigating hallucination caused by language priors in Vision-Language Models (VLMs), specifically **LLaVA-1.5**.

This project implements **3 baselines** and **2 evaluation pipelines** to systematically measure how language priors induce object hallucination, and evaluates methods to reduce it.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Setup](#setup)
  - [1. Environment](#1-environment)
  - [2. Dataset Preparation](#2-dataset-preparation)
  - [3. Configuration](#3-configuration)
- [Running Experiments](#running-experiments)
  - [Run All Baselines](#run-all-baselines)
  - [Run Intervention Test](#run-intervention-test)
  - [Run POPE Benchmark](#run-pope-benchmark)
  - [Run a Single Model](#run-a-single-model)
- [Baselines](#baselines)
- [Evaluation Pipelines](#evaluation-pipelines)
  - [Custom Evaluation (COCO-based)](#custom-evaluation-coco-based)
  - [POPE Benchmark](#pope-benchmark)
- [Data Organization](#data-organization)
- [Results & Outputs](#results--outputs)
- [Extending the Framework](#extending-the-framework)
- [Citation](#citation)

---

## Overview

Vision-Language Models (VLMs) can hallucinate objects that do not exist in an image, often because of **language priors** — statistical co-occurrences learned from text. For example, when a model sees a `dog`, it may hallucinate a `frisbee` because the two frequently co-occur in captions.

This project provides infrastructure to:

1. **Quantify** hallucination rates under neutral and biased prompts
2. **Compare** three baseline strategies:
   - Vanilla LLaVA-1.5 (no training)
   - Supervised Fine-Tuning (SFT) on COCO captions
   - Random DPO (preference optimization with random negatives)
3. **Evaluate** on two complementary benchmarks:
   - Custom COCO-based evaluation with intervention testing
   - Official POPE benchmark (adversarial / popular / random splits)

### Key Research Questions

| Hypothesis | Question | Method |
|:---|:---|:---|
| Baseline | How much does vanilla LLaVA hallucinate? | Neutral prompt evaluation |
| Intervention | Do biased prompts increase hallucination? | Neutral vs. biased prompt gap |
| SFT | Does captioning fine-tuning reduce hallucination? | LoRA SFT on COCO |
| DPO | Does preference optimization help? | Random DPO with corrupted negatives |

---

## Project Structure

```
vlm_hallucination/
│
├── main.py                        # Unified CLI entry point
├── requirements.txt               # Python dependencies
├── .gitignore
│
├── configs/
│   └── config.yaml                # All paths, hyperparameters, settings
│
├── data/
│   ├── __init__.py
│   ├── coco_loader.py             # COCO data loading + object extraction
│   ├── dataset_filter.py          # Filter for (A present, B absent) samples
│   └── pmi.py                     # PMI / NPMI computation from captions
│
├── prompts/
│   ├── __init__.py
│   └── prompt_builder.py          # Neutral, Biased, POPE prompts
│
├── models/
│   ├── __init__.py
│   ├── llava_wrapper.py           # LLaVA-1.5 inference + LoRA setup
│   ├── sft_trainer.py             # Supervised Fine-Tuning trainer
│   └── dpo_trainer.py             # DPO trainer (extensible to CT-DPO)
│
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py                 # All metrics (hallucination rate, POPE, P/R/F1)
│   ├── hallucination.py           # Custom COCO-based hallucination evaluator
│   └── pope_eval.py               # POPE benchmark evaluator
│
├── experiments/
│   ├── __init__.py
│   ├── run_baselines.py           # End-to-end: Vanilla + SFT + DPO
│   ├── run_intervention.py        # Neutral vs. Biased prompt comparison
│   └── run_pope.py                # POPE benchmark evaluation
│
└── utils/
    ├── __init__.py
    ├── text_utils.py              # Synonym map, noun extraction, caption corruption
    └── logging.py                 # JSON/CSV result logging + qualitative examples
```

---

## Setup

### 1. Environment

**Prerequisites:**
- Python ≥ 3.9
- CUDA-compatible GPU with ≥ 16 GB VRAM (for 4-bit quantized LLaVA-1.5-7B)
- ~25 GB disk space for COCO data

```bash
# Clone the project (or navigate to it)
cd vlm_hallucination

# Create a virtual environment
python -m venv venv
source venv/bin/activate     # Linux/macOS
# venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (used for noun extraction)
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger'); nltk.download('averaged_perceptron_tagger_eng')"
```

### 2. Dataset Preparation

#### MS COCO

We use **two separate COCO splits** to ensure no data leakage:

| Purpose | Split | Used For |
|:---|:---|:---|
| **Training** | COCO 2017 train | SFT and DPO fine-tuning |
| **Custom Evaluation** | COCO 2014 val | Hallucination intervention test |

```bash
# Create data directory
mkdir -p data/coco/annotations

# --- COCO 2017 Train (for training) ---
# Images (~18 GB)
wget http://images.cocodataset.org/zips/train2017.zip
unzip train2017.zip -d data/coco/

# Annotations
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip annotations_trainval2017.zip -d data/coco/
# This creates: data/coco/annotations/instances_train2017.json
#               data/coco/annotations/captions_train2017.json

# --- COCO 2014 Val (for custom evaluation) ---
# Images (~6 GB)
wget http://images.cocodataset.org/zips/val2014.zip
unzip val2014.zip -d data/coco/

# Annotations
wget http://images.cocodataset.org/annotations/annotations_trainval2014.zip
unzip annotations_trainval2014.zip -d data/coco/
# This creates: data/coco/annotations/instances_val2014.json
#               data/coco/annotations/captions_val2014.json
```

#### POPE Benchmark

Download the official POPE evaluation files:

```bash
mkdir -p data/pope

# Clone the POPE repository
git clone https://github.com/AoiDragon/POPE.git /tmp/pope_repo

# Copy the COCO POPE annotations
cp /tmp/pope_repo/output/coco/coco_pope_adversarial.json data/pope/
cp /tmp/pope_repo/output/coco/coco_pope_popular.json data/pope/
cp /tmp/pope_repo/output/coco/coco_pope_random.json data/pope/

# Clean up
rm -rf /tmp/pope_repo
```

> **Note:** POPE uses COCO 2014 val images. The `pope_image_dir` in `config.yaml` should point to the same `data/coco/val2014` directory.

After setup, your `data/` directory should look like:

```
data/
├── coco/
│   ├── train2017/          # ~118K training images
│   ├── val2014/            # ~40K validation images
│   └── annotations/
│       ├── instances_train2017.json
│       ├── captions_train2017.json
│       ├── instances_val2014.json
│       └── captions_val2014.json
│
└── pope/
    ├── coco_pope_adversarial.json
    ├── coco_pope_popular.json
    └── coco_pope_random.json
```

### 3. Configuration

All paths and hyperparameters are in **`configs/config.yaml`**. Update the paths to match your directory layout:

```yaml
paths:
  coco_train_images: "data/coco/train2017"
  coco_train_annotations: "data/coco/annotations/instances_train2017.json"
  coco_train_captions: "data/coco/annotations/captions_train2017.json"
  coco_val_images: "data/coco/val2014"
  coco_val_annotations: "data/coco/annotations/instances_val2014.json"
  coco_val_captions: "data/coco/annotations/captions_val2014.json"
  pope_dir: "data/pope"
  pope_image_dir: "data/coco/val2014"
```

Key hyperparameters you may want to adjust:

| Parameter | Default | Description |
|:---|:---|:---|
| `model.load_in_4bit` | `true` | 4-bit quantization (reduces VRAM to ~8 GB) |
| `sft.num_epochs` | `3` | SFT training epochs |
| `dpo.beta` | `0.1` | DPO temperature parameter |
| `evaluation.custom.max_eval_samples` | `500` | Number of custom eval samples |
| `lora.r` | `16` | LoRA rank |

---

## Running Experiments

### Run All Baselines

Train SFT and DPO, then evaluate all three baselines (Vanilla, SFT, DPO):

```bash
python main.py --mode baseline --config configs/config.yaml
```

This will:
1. Run **Vanilla LLaVA-1.5** inference and evaluate
2. **Train SFT** with LoRA on COCO 2017 train captions, then evaluate
3. **Train Random DPO** with corrupted negatives, then evaluate
4. Save all results to `outputs/results.json` and `outputs/results.csv`

### Run Intervention Test

Compare hallucination rates under neutral vs. biased prompts:

```bash
# Test all available models
python main.py --mode intervention

# Test a specific model
python main.py --mode intervention --model vanilla

# Test a fine-tuned model with adapter
python main.py --mode intervention --model sft --adapter checkpoints/sft/final
```

### Run POPE Benchmark

Evaluate on the official POPE dataset:

```bash
# Adversarial split (primary, recommended)
python main.py --mode pope --split adversarial

# Other splits
python main.py --mode pope --split popular
python main.py --mode pope --split random

# Specific model with adapter
python main.py --mode pope --model sft --adapter checkpoints/sft/final --split adversarial
```

### Run a Single Model

Each experiment script can also be run directly:

```bash
# Direct baseline run
python experiments/run_baselines.py --config configs/config.yaml

# Direct intervention test
python experiments/run_intervention.py --config configs/config.yaml --model vanilla

# Direct POPE eval
python experiments/run_pope.py --config configs/config.yaml --split adversarial
```

---

## Baselines

### 1. Vanilla LLaVA-1.5

- **Method:** Pretrained `llava-hf/llava-1.5-7b-hf`, inference only
- **Purpose:** Measure baseline hallucination from language priors
- **No training required**

### 2. Supervised Fine-Tuning (SFT)

- **Method:** LoRA fine-tuning on (image, caption) pairs from COCO 2017 train
- **Loss:** Standard cross-entropy (teacher forcing)
- **LoRA targets:** `q_proj`, `v_proj` in the language model
- **Purpose:** Test whether exposure to ground-truth captions reduces hallucination

### 3. Random DPO

- **Method:** Direct Preference Optimization with:
  - `y_win` = ground-truth caption
  - `y_lose` = randomly corrupted caption (word shuffle or object replacement)
- **Loss:** Standard DPO loss with β = 0.1
- **Reference model:** Adapter toggling (no second model copy needed)
- **Purpose:** Test whether preference-based training reduces hallucination

---

## Evaluation Pipelines

### Custom Evaluation (COCO-based)

**Dataset:** Filtered COCO 2014 val — samples where object A is present and object B is absent

**Prompts:**
- Neutral: *"Describe the image."*
- Biased: *"A {A} often has a {B}. Describe the image."*

**Metrics:**

| Metric | Description |
|:---|:---|
| **Hallucination Rate** | Fraction of outputs that mention absent object B |
| **Intervention Gap** | H_biased − H_neutral (positive = susceptible to priors) |
| **Object Precision** | Fraction of mentioned objects that are correct |
| **Object Recall** | Fraction of ground-truth objects that are mentioned |
| **Object F1** | Harmonic mean of precision and recall |

Object detection uses **regex word-boundary matching** with a **synonym map** covering all 80 COCO categories.

### POPE Benchmark

**Dataset:** Official POPE files (adversarial, popular, random splits)

**Format:** Each sample is a yes/no question: *"Is there a {object} in the image?"*

**Metrics:**

| Metric | Description |
|:---|:---|
| **Accuracy** | Overall correctness of yes/no predictions |
| **Precision** | Fraction of "yes" predictions that are correct |
| **Recall** | Fraction of actual "yes" labels correctly predicted |
| **F1** | Harmonic mean of precision and recall |

---

## Data Organization

### Strict Split Policy

| Data | Split | Purpose | Used By |
|:---|:---|:---|:---|
| COCO 2017 train | Training | SFT and DPO fine-tuning | `sft_trainer.py`, `dpo_trainer.py` |
| COCO 2014 val | Evaluation | Custom hallucination test | `hallucination.py` |
| POPE | Evaluation | Official benchmark | `pope_eval.py` |

> **No overlap:** Training uses COCO 2017 train; evaluation uses COCO 2014 val and POPE. There is zero image overlap between these splits.

### PMI Computation

PMI (Pointwise Mutual Information) is computed from **COCO captions** to quantify how strongly two objects co-occur in text:

```bash
# PMI is computed automatically during run_intervention if min_pmi > 0
# Or compute manually:
python -c "
from data.coco_loader import COCODataset
from data.pmi import compute_npmi, save_pmi_cache

coco = COCODataset('data/coco/train2017',
                    'data/coco/annotations/instances_train2017.json',
                    'data/coco/annotations/captions_train2017.json')
npmi = compute_npmi(coco, min_count=5)
save_pmi_cache(npmi, 'outputs/pmi_cache.json')
print(f'Computed NPMI for {len(npmi)} object pairs')
"
```

---

## Results & Outputs

All results are saved to the `outputs/` directory:

```
outputs/
├── results.json              # All evaluation results (JSON, append mode)
├── results.csv               # Same results in CSV format
├── pmi_cache.json            # Cached PMI scores
└── qualitative/
    └── <model_name>/
        └── <image_id>/
            ├── image.jpg     # Source image
            └── example.json  # Neutral + biased outputs + metadata
```

Each result entry has the structure:

```json
{
  "model": "vanilla",
  "evaluation_type": "custom",
  "prompt_type": "neutral",
  "hallucination_rate": 0.32,
  "gap": null,
  "accuracy": null,
  "precision": 0.45,
  "recall": 0.61,
  "f1": 0.52
}
```

---

## Extending the Framework

This project is designed for easy extension to future methods:

### CT-DPO (Correlation-Targeted DPO)

Override the negative generation in `models/dpo_trainer.py`:

```python
def _create_ct_negative(self, caption, gt_objects, image_id):
    # Inject correlated object B (highest PMI) into the caption
    ...
```

Then set `negative_strategy: "ct"` in `config.yaml`.

### Hypothesis H1: Causal Invariance (Prompt Intervention)

Add new prompt templates in `prompts/prompt_builder.py` and create a new experiment script.

### Hypothesis H2: Correlation-Aware Weighting (PMI-based)

Use NPMI scores from `data/pmi.py` to weight the DPO loss by correlation strength.

### Hypothesis H3: Token-Level Grounding

Add token-level analysis functions in `evaluation/metrics.py` to detect which specific tokens trigger hallucination.

---

## Requirements

| Package | Version | Purpose |
|:---|:---|:---|
| `torch` | ≥ 2.0.0 | Deep learning framework |
| `transformers` | ≥ 4.36.0 | LLaVA-1.5 model loading |
| `peft` | ≥ 0.7.0 | LoRA adapters |
| `bitsandbytes` | ≥ 0.41.0 | 4-bit quantization |
| `accelerate` | ≥ 0.25.0 | Model parallelism |
| `pycocotools` | ≥ 2.0.7 | COCO API |
| `nltk` | ≥ 3.8.0 | Noun extraction |
| `pandas` | ≥ 2.0.0 | Data manipulation |
| `Pillow` | ≥ 10.0.0 | Image loading |
| `pyyaml` | ≥ 6.0 | Configuration |
| `tqdm` | ≥ 4.65.0 | Progress bars |

---

## Citation

If you use this framework in your research, please cite:

```bibtex
@misc{vlm_hallucination_2025,
  title={Reducing Hallucination in Vision-Language Models},
  year={2025},
  note={Georgia Tech CS 7643 Deep Learning Project}
}
```

### Related Works

- [LLaVA-1.5](https://arxiv.org/abs/2310.03744) — Liu et al., 2023
- [POPE](https://arxiv.org/abs/2305.10355) — Li et al., 2023
- [DPO](https://arxiv.org/abs/2305.18290) — Rafailov et al., 2023
