#!/bin/bash
# =============================================================================
# PERSON 4 — H3 Analysis + All Visualizations (Siddhesh)
# Task: Run FP/FN error analysis across all models, then generate all paper
#       figures from the experiment outputs.
#
# PREREQUISITES (in order):
#   1. outputs/results.json exists (from baseline + CT-DPO evaluations)
#   2. checkpoints/ct_dpo/final/ exists (from Person 2)
#   3. outputs/h2_scale_results.json exists (from Person 3, for H2 figure)
#
# Expected runtime: ~3-4 hours (H3 analysis) + ~5 minutes (visualization)
# GPU requirement:  1x any GPU (inference only, no training)
# Output:
#   outputs/h3_analysis.json        — FP/FN statistics per model
#   outputs/h3_manual_review.json   — error cases for manual review (H3)
#   outputs/figures/*.png           — all paper figures
#
# Submit: sbatch slurm/job_person4_h3_viz.sh
# =============================================================================

#SBATCH -J vlm_p4_h3_viz
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -q coc-ice
#SBATCH -o logs/person4_h3_viz_%j.out
#SBATCH -e logs/person4_h3_viz_%j.err

set -e
echo "=== Person 4: H3 Analysis + Visualizations ==="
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

mkdir -p logs outputs outputs/figures

# ── Install matplotlib if not already present ─────────────────────────────────
pip install matplotlib Pillow --quiet

# ── Step 1: H3 FP/FN Analysis ─────────────────────────────────────────────────
echo ""
echo "--- Step 1: H3 FP/FN behavioral shift analysis ---"
echo "This evaluates 50 POPE questions per model and classifies each error."
python main.py \
    --mode h3_analysis \
    --config configs/config.yaml \
    --n_samples 50

echo ""
echo "H3 analysis complete. Saved to outputs/h3_analysis.json"

# ── Step 2: Generate all figures ──────────────────────────────────────────────
echo ""
echo "--- Step 2: Generating paper figures ---"
python main.py \
    --mode visualize \
    --config configs/config.yaml

# ── Step 3: Print figure list ─────────────────────────────────────────────────
echo ""
echo "=== Figures generated ==="
ls -lh outputs/figures/*.png 2>/dev/null || echo "No figures found — check errors above."

echo ""
echo "=== Person 4 Complete ==="
echo "H3 results:    outputs/h3_analysis.json"
echo "Manual review: outputs/h3_manual_review.json (review the FP/FN cases)"
echo "Figures:       outputs/figures/"
echo "Copy figures to your local machine:"
echo "  scp <user>@login-ice.pace.gatech.edu:~/scratch/vlm_hallucination/outputs/figures/*.png ."
date
