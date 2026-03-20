# Setup & Execution Guide

Complete step-by-step instructions to set up, preprocess, train, and evaluate.

> **Requirements:** Python ≥ 3.9, CUDA GPU (≥ 16 GB VRAM), ~30 GB disk for datasets.

---

## Step 1 — Environment Setup

```bash
# 1.1  Navigate to the project
cd vlm_hallucination

# 1.2  Create and activate a virtual environment
python -m venv venv
source venv/bin/activate

# 1.3  Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 1.4  Download NLTK data (required for noun extraction)
python -c "
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')
"
```

---

## Step 2 — Dataset Setup

### 2.1  COCO 2017 Train (for SFT + DPO training)

```bash
mkdir -p data/coco/annotations

# Images (~18 GB)
wget http://images.cocodataset.org/zips/train2017.zip
unzip train2017.zip -d data/coco/
rm train2017.zip

# Annotations (instances + captions)
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip annotations_trainval2017.zip -d data/coco/
rm annotations_trainval2017.zip
```

### 2.2  COCO 2014 Val (for custom evaluation + POPE images)

```bash
# Images (~6 GB)
wget http://images.cocodataset.org/zips/val2014.zip
unzip val2014.zip -d data/coco/
rm val2014.zip

# Annotations (instances + captions)
wget http://images.cocodataset.org/annotations/annotations_trainval2014.zip
unzip annotations_trainval2014.zip -d data/coco/
rm annotations_trainval2014.zip
```

### 2.3  POPE Benchmark

```bash
mkdir -p data/pope

git clone https://github.com/AoiDragon/POPE.git /tmp/pope_repo
cp /tmp/pope_repo/output/coco/coco_pope_adversarial.json data/pope/
cp /tmp/pope_repo/output/coco/coco_pope_popular.json data/pope/
cp /tmp/pope_repo/output/coco/coco_pope_random.json data/pope/
rm -rf /tmp/pope_repo
```

### 2.4  Verify Dataset Structure

```bash
# Run this to confirm everything is in place
echo "=== Checking dataset files ==="

[ -d data/coco/train2017 ]                                    && echo "✓ train2017 images"         || echo "✗ MISSING: train2017 images"
[ -d data/coco/val2014 ]                                      && echo "✓ val2014 images"           || echo "✗ MISSING: val2014 images"
[ -f data/coco/annotations/instances_train2017.json ]         && echo "✓ instances_train2017"      || echo "✗ MISSING: instances_train2017"
[ -f data/coco/annotations/captions_train2017.json ]          && echo "✓ captions_train2017"       || echo "✗ MISSING: captions_train2017"
[ -f data/coco/annotations/instances_val2014.json ]           && echo "✓ instances_val2014"        || echo "✗ MISSING: instances_val2014"
[ -f data/coco/annotations/captions_val2014.json ]            && echo "✓ captions_val2014"         || echo "✗ MISSING: captions_val2014"
[ -f data/pope/coco_pope_adversarial.json ]                   && echo "✓ POPE adversarial"         || echo "✗ MISSING: POPE adversarial"
[ -f data/pope/coco_pope_popular.json ]                       && echo "✓ POPE popular"             || echo "✗ MISSING: POPE popular"
[ -f data/pope/coco_pope_random.json ]                        && echo "✓ POPE random"              || echo "✗ MISSING: POPE random"
```

Expected output — all lines should show `✓`.

---

## Step 3 — Configuration

### 3.1  Review and update paths

Open `configs/config.yaml` and verify all paths match your layout. If you followed steps above exactly, the defaults will work.

### 3.2  (Optional) Adjust hyperparameters

| Parameter | Default | What it controls |
|:---|:---|:---|
| `model.load_in_4bit` | `true` | Set `false` if you have ≥ 40 GB VRAM |
| `evaluation.custom.max_eval_samples` | `500` | Fewer = faster eval runs |
| `sft.num_epochs` | `3` | SFT training duration |
| `sft.max_train_samples` | `null` | Set a number (e.g., `5000`) for quick test runs |
| `dpo.max_train_samples` | `null` | Set a number (e.g., `2000`) for quick test runs |
| `dpo.beta` | `0.1` | DPO temperature |

---

## Step 4 — Preprocessing (PMI Computation)

Compute object co-occurrence statistics from COCO captions. This is optional but recommended — the PMI cache speeds up subsequent runs.

```bash
python -c "
from data.coco_loader import COCODataset
from data.pmi import compute_npmi, save_pmi_cache

coco = COCODataset(
    image_dir='data/coco/train2017',
    annotation_file='data/coco/annotations/instances_train2017.json',
    caption_file='data/coco/annotations/captions_train2017.json',
)
npmi = compute_npmi(coco, min_count=5)
save_pmi_cache(npmi, 'outputs/pmi_cache.json')
print(f'Done — computed NPMI for {len(npmi)} object pairs')
"
```

---

## Step 5 — Run Baselines

### Option A: Run all 3 baselines sequentially

This trains SFT and DPO, then evaluates all three models:

```bash
python main.py --mode baseline --config configs/config.yaml
```

### Option B: Run baselines individually

#### 5.1  Vanilla LLaVA-1.5 (inference only, no training)

```bash
python experiments/run_baselines.py --config configs/config.yaml
```

Or just the vanilla model via the intervention script:

```bash
python main.py --mode intervention --model vanilla --config configs/config.yaml
```

#### 5.2  SFT (Supervised Fine-Tuning)

Trains LoRA adapters on COCO 2017 train captions, then evaluates:

```bash
# Included in run_baselines.py — or train separately:
python main.py --mode baseline --config configs/config.yaml
```

Checkpoints are saved to `checkpoints/sft/final/`.

#### 5.3  Random DPO

Trains DPO with randomly corrupted negatives, then evaluates:

```bash
# Included in run_baselines.py — same command as above
python main.py --mode baseline --config configs/config.yaml
```

Checkpoints are saved to `checkpoints/dpo/final/`.

---

## Step 6 — Run Custom Evaluation (Intervention Test)

Tests whether biased prompts increase hallucination rates vs. neutral prompts.

```bash
# 6.1  Evaluate vanilla model
python main.py --mode intervention --model vanilla --config configs/config.yaml

# 6.2  Evaluate SFT model (requires trained checkpoint from Step 5)
python main.py --mode intervention --model sft --adapter checkpoints/sft/final --config configs/config.yaml

# 6.3  Evaluate DPO model (requires trained checkpoint from Step 5)
python main.py --mode intervention --model random_dpo --adapter checkpoints/dpo/final --config configs/config.yaml

# 6.4  Evaluate ALL available models at once
python main.py --mode intervention --config configs/config.yaml
```

---

## Step 7 — Run POPE Benchmark Evaluation

Official yes/no object probing evaluation.

```bash
# 7.1  Adversarial split (primary, recommended)
python main.py --mode pope --split adversarial --config configs/config.yaml

# 7.2  Popular split
python main.py --mode pope --split popular --config configs/config.yaml

# 7.3  Random split
python main.py --mode pope --split random --config configs/config.yaml

# 7.4  Specific model + split
python main.py --mode pope --model vanilla --split adversarial --config configs/config.yaml
python main.py --mode pope --model sft --adapter checkpoints/sft/final --split adversarial --config configs/config.yaml
```

---

## Step 8 — View Results

```bash
# 8.1  View JSON results
cat outputs/results.json | python -m json.tool

# 8.2  View CSV results
column -t -s',' outputs/results.csv

# 8.3  View qualitative examples
ls outputs/qualitative/
# Each subdirectory contains: image + model outputs (neutral/biased)
```

---

## Quick-Start (Minimal Test Run)

To verify everything works with a small sample before running full experiments:

```bash
# Edit config to use small sample sizes
# In configs/config.yaml, set:
#   sft.max_train_samples: 100
#   dpo.max_train_samples: 100
#   evaluation.custom.max_eval_samples: 20

# Then run
python main.py --mode intervention --model vanilla --config configs/config.yaml
```

---

## Execution Order Summary

```
Step 1  →  Environment setup (venv + pip install + NLTK)
Step 2  →  Download COCO 2017 train + COCO 2014 val + POPE
Step 3  →  Verify/update configs/config.yaml
Step 4  →  Compute PMI cache (optional, recommended)
Step 5  →  Train + evaluate baselines (Vanilla → SFT → DPO)
Step 6  →  Run custom evaluation (neutral vs. biased prompts)
Step 7  →  Run POPE benchmark (adversarial / popular / random)
Step 8  →  View results in outputs/
```

---

## Troubleshooting

| Issue | Fix |
|:---|:---|
| `CUDA out of memory` | Set `model.load_in_4bit: true` in config, or reduce `batch_size` |
| `ModuleNotFoundError: nltk` | Run `pip install nltk` and the NLTK download commands in Step 1 |
| `FileNotFoundError: POPE file` | Verify POPE files are in `data/pope/` (Step 2.3) |
| `FileNotFoundError: COCO annotations` | Verify paths in `configs/config.yaml` match your directory layout |
| Slow training | Set `sft.max_train_samples` / `dpo.max_train_samples` to a smaller number |
| `bitsandbytes` errors on macOS | 4-bit quantization requires a CUDA GPU — run on a Linux GPU server |
