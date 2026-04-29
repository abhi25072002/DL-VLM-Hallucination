# Experimentation Guide — CT-DPO (Phase 2)

This document is the **complete team guide** for running the CT-DPO experimentation phase on GT PACE ICE cluster. Read it fully before submitting any jobs.

---

## Research Overview

### What we're testing

| Hypothesis | Claim | Experiment |
|:---|:---|:---|
| **H1 (Efficacy)** | CT-DPO improves POPE-Adversarial F1 vs Vanilla LLaVA | Train CT-DPO on 10k pairs; compare all 4 models |
| **H2 (Scale)** | Monotone F1 improvement as pairs grow: 5k → 10k → 20k | 3 separate CT-DPO training runs on nested subsets |
| **H3 (Behavioral Shift)** | CT-DPO reduces FP/FN ratio vs baseline | Classify 50 POPE errors per model as FP or FN |

### Our method: CT-DPO

CT-DPO replaces the randomly corrupted `y_lose` in Random DPO with a **targeted adversarial caption** that injects the highest-PMI absent object B. For example:

```
Image: keyboard on a desk (no mouse present)
A = keyboard,  B = mouse  (NPMI = 0.67 — very strongly correlated)

y_win:  "A keyboard sits on a clean wooden desk."
y_lose: "A keyboard and mouse sit on a clean wooden desk."
```

The DPO loss then pushes the model to prefer `y_win` over `y_lose` — directly penalizing reliance on the `keyboard→mouse` language prior.

---

## Team Division

| Person | Role | SLURM Script | Depends On |
|:---|:---|:---|:---|
| **Aaditya** (Person 1) | Data generation | `slurm/job_person1_generate_pairs.sh` | Nothing — run first |
| **Abhishek** (Person 2) | H1: CT-DPO training + eval | `slurm/job_person2_h1_ct_dpo.sh` | Person 1's output |
| **Mani** (Person 3) | H2: Scale experiment | `slurm/job_person3_h2_scale.sh` | Person 1's output |
| **Siddhesh** (Person 4) | H3 + All visualizations | `slurm/job_person4_h3_viz.sh` | Person 2's checkpoint |

**Critical path:** Person 1 → (Person 2 & Person 3 in parallel) → Person 4

---

## Step-by-Step Instructions

### Everyone: First-time PACE setup

```bash
# 1. SSH into PACE
ssh <gtuser>@login-ice.pace.gatech.edu

# 2. Go to scratch (larger quota than home)
cd ~/scratch

# 3. Clone the repo
git clone git@github.gatech.edu:<repo>/vlm_hallucination.git
cd vlm_hallucination

# 4. Create virtual environment
python -m venv vlm_env
source vlm_env/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install matplotlib Pillow  # needed for visualization

# 5. Redirect HuggingFace cache to scratch (IMPORTANT — avoids home quota crash)
export HF_HOME="$PWD/hf_cache"
export NLTK_DATA="$PWD/nltk_data"
export TRANSFORMERS_CACHE="$PWD/hf_cache"

mkdir -p hf_cache nltk_data logs

# 6. Download NLTK data
python -c "
import nltk, os
for pkg in ['punkt', 'punkt_tab', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng']:
    nltk.download(pkg, download_dir=os.environ['NLTK_DATA'])
"

# 7. Download datasets (do once on a compute node, not the login node)
salloc -N1 --gres=gpu:1 -c4 --mem=32G -t 2:00:00 -q inferno
mkdir -p data/coco/annotations data/pope

# COCO 2017 train (~18 GB)
wget -q http://images.cocodataset.org/zips/train2017.zip
unzip -q train2017.zip -d data/coco/ && rm train2017.zip

# COCO 2014 val (~6 GB)
wget -q http://images.cocodataset.org/zips/val2014.zip
unzip -q val2014.zip -d data/coco/ && rm val2014.zip

# Annotations
wget -q http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -q annotations_trainval2017.zip -d data/coco/ && rm annotations_trainval2017.zip

wget -q http://images.cocodataset.org/annotations/annotations_trainval2014.zip
unzip -q annotations_trainval2014.zip -d data/coco/ && rm annotations_trainval2014.zip

# POPE benchmark files
wget -q https://raw.githubusercontent.com/AoiDragon/POPE/main/output/coco/coco_pope_adversarial.json -P data/pope/
wget -q https://raw.githubusercontent.com/AoiDragon/POPE/main/output/coco/coco_pope_popular.json -P data/pope/
wget -q https://raw.githubusercontent.com/AoiDragon/POPE/main/output/coco/coco_pope_random.json -P data/pope/
exit  # leave salloc
```

---

### Person 1 — Data Generation

**Goal:** Produce `outputs/ct_pairs_20000.json` (20k LLaMA-3-rewritten CT preference pairs).

```bash
cd ~/scratch/vlm_hallucination
mkdir -p logs
sbatch slurm/job_person1_generate_pairs.sh

# Monitor:
tail -f logs/person1_datagen_<jobid>.out

# When done, share with team:
# Option A: PACE shared storage
cp outputs/ct_pairs_20000.json /storage/pace-ice/shared/vlm_project/

# Option B: SCP to each person's scratch
scp outputs/ct_pairs_20000.json <person2>@login-ice.pace.gatech.edu:~/scratch/vlm_hallucination/outputs/
```

> **If LLaMA-3 is unavailable** (no Hugging Face access or model gating): use `job_person1_nollama.sh` instead. Rule-based injection runs in ~30 min and produces functional (if less fluent) negatives.

**Expected output:**
```
outputs/ct_pairs_20000.json   (≈ 150 MB)
outputs/pmi_cache.json        (≈ 5 MB, share this too)
```

---

### Person 2 — H1: CT-DPO Training + Evaluation

**Goal:** Train CT-DPO on 10k pairs; produce `h1_results.json` comparing all 4 models.

**Prerequisite:** `outputs/ct_pairs_20000.json` from Person 1.

```bash
# Copy shared pairs file
cp /storage/pace-ice/shared/vlm_project/ct_pairs_20000.json outputs/
cp /storage/pace-ice/shared/vlm_project/pmi_cache.json outputs/

# Submit
sbatch slurm/job_person2_h1_ct_dpo.sh
tail -f logs/person2_h1_<jobid>.out
```

**Expected outputs:**
```
checkpoints/ct_dpo/final/         — CT-DPO LoRA adapter weights
outputs/h1_results.json           — H1 model comparison table
outputs/results.json              — all results (appended)
```

**After job completes**, share the checkpoint with Person 4:
```bash
cp -r checkpoints/ct_dpo /storage/pace-ice/shared/vlm_project/
```

---

### Person 3 — H2: Dataset Scale Experiment

**Goal:** Train CT-DPO on 5k, 10k, 20k pairs; compare POPE-Adversarial F1.

**Prerequisite:** `outputs/ct_pairs_20000.json` from Person 1 (same file).

```bash
cp /storage/pace-ice/shared/vlm_project/ct_pairs_20000.json outputs/
cp /storage/pace-ice/shared/vlm_project/pmi_cache.json outputs/

sbatch slurm/job_person3_h2_scale.sh
tail -f logs/person3_h2_<jobid>.out
```

**Expected outputs:**
```
checkpoints/h2_ct_dpo_5k/final/
checkpoints/h2_ct_dpo_10k/final/
checkpoints/h2_ct_dpo_20k/final/
outputs/h2_scale_results.json
```

Share `h2_scale_results.json` with Person 4 for the scale curve figure.

---

### Person 4 — H3 Analysis + Visualizations

**Goal:** Run FP/FN analysis on all checkpoints; generate all paper figures.

**Prerequisites:**
- `checkpoints/ct_dpo/final/` from Person 2
- `outputs/results.json` from Person 2 (copy it over)
- `outputs/h2_scale_results.json` from Person 3

```bash
# Copy shared results
cp /storage/pace-ice/shared/vlm_project/results.json outputs/
cp /storage/pace-ice/shared/vlm_project/h2_scale_results.json outputs/
cp -r /storage/pace-ice/shared/vlm_project/ct_dpo checkpoints/

sbatch slurm/job_person4_h3_viz.sh
tail -f logs/person4_h3_viz_<jobid>.out
```

**Expected outputs:**
```
outputs/h3_analysis.json           — FP/FN statistics
outputs/h3_manual_review.json      — 50 error cases per model for manual review
outputs/figures/intervention_gap.png
outputs/figures/pope_comparison.png
outputs/figures/h2_scale_curve.png
outputs/figures/h3_fp_fn.png
outputs/figures/qualitative_grid.png
```

**Download figures to your laptop:**
```bash
scp <gtuser>@login-ice.pace.gatech.edu:~/scratch/vlm_hallucination/outputs/figures/*.png ~/Desktop/vlm_figures/
```

**Manual H3 review:** Open `outputs/h3_manual_review.json` and inspect the `fp_cases` and `fn_cases` for each model. For each case, note whether:
- `error_type: "FP"` — model hallucinated an absent object (bad, what CT-DPO should fix)
- `error_type: "FN"` — model missed a present object (more conservative, acceptable)

The hypothesis predicts CT-DPO's `fp_over_fn` ratio will be lower than Vanilla's.

---

## Running Experiments Manually (Interactive)

For quick debugging or partial runs, use an interactive session:

```bash
salloc -N1 --gres=gpu:A40:1 -c8 --mem=64G -t 4:00:00 -q inferno
cd ~/scratch/vlm_hallucination
source vlm_env/bin/activate
export HF_HOME="$PWD/hf_cache"
export NLTK_DATA="$PWD/nltk_data"

# Quick CT-DPO train on 1k pairs (for debugging):
python experiments/run_ct_dpo.py \
    --config configs/config.yaml \
    --pairs_file outputs/ct_pairs_20000.json \
    --skip_baselines

# Manual H2 scale run (single size):
python experiments/run_h2_scale.py \
    --pairs_file outputs/ct_pairs_20000.json \
    --sizes 5000

# H3 analysis on just vanilla + ct_dpo:
python experiments/run_h3_analysis.py --n_samples 20

# Visualize whatever results you have so far:
python visualization/plot_results.py

# Generate CT pairs without LLaMA (fast test):
python scripts/generate_ct_pairs.py --n_pairs 500 --no_llama
```

---

## New CLI Commands

The `main.py` CLI now supports:

```bash
# H1: CT-DPO training + evaluation
python main.py --mode ct_dpo --pairs_file outputs/ct_pairs_10000.json

# H2: Scale experiment
python main.py --mode h2_scale --pairs_file outputs/ct_pairs_20000.json --sizes 5000 10000 20000

# H3: FP/FN analysis
python main.py --mode h3_analysis --n_samples 50

# Generate all figures
python main.py --mode visualize
```

---

## New Files Added (Phase 2)

```
vlm_hallucination/
│
├── models/
│   └── ct_negative_gen.py        # LLaMA-3-8B CT negative generator
│
├── scripts/
│   └── generate_ct_pairs.py      # Offline 20k CT pair generation
│
├── experiments/
│   ├── run_ct_dpo.py             # H1: CT-DPO training + eval
│   ├── run_h2_scale.py           # H2: Dataset scale experiment
│   └── run_h3_analysis.py        # H3: FP/FN behavioral shift
│
├── visualization/
│   └── plot_results.py           # All paper figures
│
├── slurm/
│   ├── job_person1_generate_pairs.sh   # Person 1
│   ├── job_person1_nollama.sh          # Person 1 (fast fallback)
│   ├── job_person2_h1_ct_dpo.sh        # Person 2
│   ├── job_person3_h2_scale.sh         # Person 3
│   └── job_person4_h3_viz.sh           # Person 4
│
└── EXPERIMENTS.md                # This file
```

**Changed files:**
- `models/dpo_trainer.py` — CT negative fallback implemented; `precomputed_pairs` wired in
- `configs/config.yaml` — added `ct_dpo` and `ct_pair_gen` sections
- `main.py` — added `ct_dpo`, `h2_scale`, `h3_analysis`, `visualize` modes

---

## Expected Results (Targets)

Based on the baseline trend (Vanilla → SFT → Random DPO shows improvement), we expect:

### H1 (POPE-Adversarial)

| Model | Accuracy | F1 | ΔH (Gap) |
|:---|:---|:---|:---|
| Vanilla LLaVA | 83.2% | 84.0% | 38.0% |
| SFT (LoRA) | 85.6% | 85.6% | 26.2% |
| Random DPO | 87.0% | 87.0% | 20.6% |
| **CT-DPO (Ours)** | **> 87%** | **> 87%** | **< 20%** |

### H2 (Scale)

| Pairs | Expected F1 |
|:---|:---|
| 5k | ~87.5% |
| 10k | ~88.5% |
| 20k | ~89.5% |

### H3 (FP/FN Ratio)

| Model | Expected FP/FN |
|:---|:---|
| Vanilla LLaVA | > 2.0 (many hallucinations) |
| Random DPO | ~1.5 |
| **CT-DPO** | **< 1.0** (more conservative) |

---

## Troubleshooting

**Out of GPU memory during training:**
```bash
# Reduce batch size in config:
# configs/config.yaml → ct_dpo.batch_size: 1
# configs/config.yaml → ct_dpo.gradient_accumulation_steps: 32
```

**LLaMA-3 access denied (gated model):**
```bash
# Option 1: Request access at huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct
# Option 2: Use the no-LLaMA fallback (job_person1_nollama.sh)
```

**POPE file not found:**
```bash
# Re-download:
wget -q https://raw.githubusercontent.com/AoiDragon/POPE/main/output/coco/coco_pope_adversarial.json -P data/pope/
```

**Job killed before completing H2 (all 3 scales):**
```bash
# Run remaining scales individually:
python experiments/run_h2_scale.py --sizes 10000  # just the missing size
# Then manually merge results into h2_scale_results.json
```

**Checkpoint exists, skip training:**
```bash
# run_ct_dpo.py automatically detects and loads existing checkpoints:
# If checkpoints/ct_dpo/final/ exists → skips training, runs eval only.
```
