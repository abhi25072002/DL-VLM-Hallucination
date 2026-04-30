#!/bin/bash
# =============================================================================
# PERSON 2 — H1: CT-DPO Training + Full Evaluation (Abhishek)
# Task: Train CT-DPO on 10k pairs, then evaluate all models on POPE-Adversarial
#       and custom intervention test to test H1.
#
# PREREQUISITE: outputs/ct_pairs_20000.json must exist (from Person 1).
#               Copy it here before submitting:
#               cp /path/to/shared/ct_pairs_20000.json outputs/
#
# Expected runtime: ~8-10 hours (CT-DPO training ~6h + evaluation ~2h)
# GPU requirement:  1x A40/RTX6000 48GB
# Output:
#   checkpoints/ct_dpo/final/    — CT-DPO adapter weights
#   outputs/h1_results.json      — H1 comparison table
#   outputs/results.json         — all results (appended)
#
# Submit: sbatch slurm/job_person2_h1_ct_dpo.sh
# =============================================================================

#SBATCH -J vlm_p2_h1_ctdpo
#SBATCH -N 1
#SBATCH --gres=gpu:A40:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -q coc-ice
#SBATCH -o logs/person2_h1_%j.out
#SBATCH -e logs/person2_h1_%j.err

set -e
echo "=== Person 2: H1 — CT-DPO Training + Evaluation ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURMD_NODENAME"
echo "GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader)"
date

# ── Environment ───────────────────────────────────────────────────────────────
module purge
module load anaconda3/2023.03
module load cuda/11.8.0

cd ~/scratch/vlm_hallucinations_dl
source venv/bin/activate

export HF_HOME="$PWD/hf_cache"
export NLTK_DATA="$PWD/nltk_data"
export TRANSFORMERS_CACHE="$PWD/hf_cache"

mkdir -p logs outputs checkpoints

# ── Prerequisite check ────────────────────────────────────────────────────────
PAIRS_FILE="outputs/ct_pairs_20000.json"
if [ ! -f "$PAIRS_FILE" ]; then
    echo "ERROR: $PAIRS_FILE not found."
    echo "Ask Person 1 (Aaditya) to share ct_pairs_20000.json before submitting."
    exit 1
fi

# Use 10k pairs for H1 (subsample from 20k pool happens inside run_ct_dpo.py)
# If you want exactly 10k, pre-generate: python scripts/generate_ct_pairs.py --n_pairs 10000
PAIRS_10K="outputs/ct_pairs_10000.json"
if [ ! -f "$PAIRS_10K" ]; then
    echo "Subsampling 10k pairs from $PAIRS_FILE..."
    python -c "
import json, random
random.seed(42)
with open('$PAIRS_FILE') as f: all_p = json.load(f)
subset = random.sample(all_p, 10000)
with open('$PAIRS_10K', 'w') as f: json.dump(subset, f, indent=2)
print(f'Saved {len(subset)} pairs to $PAIRS_10K')
"
fi

# ── H1: Train CT-DPO + Evaluate all models ────────────────────────────────────
echo ""
echo "--- H1: CT-DPO training on 10k pairs + full evaluation ---"
python main.py \
    --mode ct_dpo \
    --config configs/config.yaml \
    --pairs_file "$PAIRS_10K" \
    --split adversarial

# ── POPE all splits for completeness ─────────────────────────────────────────
echo ""
echo "--- Running POPE on all splits for CT-DPO ---"
for SPLIT in adversarial popular random; do
    python main.py \
        --mode pope \
        --config configs/config.yaml \
        --model ct_dpo \
        --adapter checkpoints/ct_dpo/final \
        --split "$SPLIT"
done

echo ""
echo "=== H1 Complete ==="
echo "Results: outputs/h1_results.json"
echo "Checkpoint: checkpoints/ct_dpo/final/"
date
