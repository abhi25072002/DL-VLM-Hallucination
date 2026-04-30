#!/bin/bash
# =============================================================================
# PERSON 3 — H2: Dataset Scale Experiment (Mani)
# Task: Train CT-DPO on 5k, 10k, 20k pairs and compare POPE-Adversarial F1
#       to test H2 (monotone improvement with dataset size).
#
# PREREQUISITE: outputs/ct_pairs_20000.json must exist (from Person 1).
#
# NOTE: This job trains 3 models sequentially on one GPU. It is the longest
#       job (~15-20h). Request a 24h slot. Alternatively split into 3
#       separate jobs (one per scale) using the array variant below.
#
# Expected runtime: ~18-20 hours total (3 × ~6h CT-DPO training runs)
# GPU requirement:  1x A40/RTX6000 48GB
# Output:
#   checkpoints/h2_ct_dpo_5k/final/
#   checkpoints/h2_ct_dpo_10k/final/
#   checkpoints/h2_ct_dpo_20k/final/
#   outputs/h2_scale_results.json
#
# Submit: sbatch slurm/job_person3_h2_scale.sh
# =============================================================================

#SBATCH -J vlm_p3_h2_scale
#SBATCH -N 1
#SBATCH --gres=gpu:A40:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -q coc-ice
#SBATCH -o logs/person3_h2_%j.out
#SBATCH -e logs/person3_h2_%j.err

set -e
echo "=== Person 3: H2 — Dataset Scale Experiment ==="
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
    echo "ERROR: $PAIRS_FILE not found. Get it from Person 1 (Aaditya)."
    exit 1
fi

# ── H2: Train on 5k, 10k, 20k pairs ─────────────────────────────────────────
echo ""
echo "--- H2: Testing 3 dataset scales: 5k, 10k, 20k pairs ---"
python main.py \
    --mode h2_scale \
    --config configs/config.yaml \
    --pairs_file "$PAIRS_FILE" \
    --sizes 5000 10000 20000

echo ""
echo "=== H2 Complete ==="
echo "Results: outputs/h2_scale_results.json"
echo "Review the F1 values — should increase monotonically with dataset size."
date

# =============================================================================
# ALTERNATIVE: Run each scale as a separate SLURM array job (faster if cluster
# is busy — each job runs independently on its own node).
#
# To use array mode, comment out the python call above and use:
#
# #SBATCH --array=0-2
# SIZES=(5000 10000 20000)
# SIZE=${SIZES[$SLURM_ARRAY_TASK_ID]}
# python experiments/run_h2_scale.py \
#     --config configs/config.yaml \
#     --pairs_file "$PAIRS_FILE" \
#     --sizes $SIZE
#
# Then collect results manually with:
# python -c "
# import json, glob
# # merge per-size result files into h2_scale_results.json
# "
# =============================================================================
