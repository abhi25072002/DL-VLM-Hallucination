#!/bin/bash
# =============================================================================
# PERSON 1 — Data Generation WITHOUT LLaMA-3 (faster fallback)
# Use this if LLaMA-3 access is unavailable or you need pairs quickly.
# Rule-based injection is ~10x faster but produces lower-quality negatives.
#
# Expected runtime: ~30-60 minutes
# GPU requirement:  1x any GPU (no LLaMA-3 needed)
# =============================================================================

#SBATCH -J vlm_p1_datagen_fast
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -q coc-ice
#SBATCH -o logs/person1_datagen_fast_%j.out
#SBATCH -e logs/person1_datagen_fast_%j.err

set -e
module purge
module load anaconda3/2023.03
module load cuda/11.8.0

cd ~/scratch/vlm_hallucinations_dl
source venv/bin/activate

export HF_HOME="$PWD/hf_cache"
export NLTK_DATA="$PWD/nltk_data"

mkdir -p logs outputs

echo "=== Fast CT Pair Generation (rule-based injection, no LLaMA) ==="
date

python scripts/generate_ct_pairs.py \
    --config configs/config.yaml \
    --n_pairs 20000 \
    --min_npmi 0.10 \
    --output outputs/ct_pairs_20000.json \
    --no_llama

echo "Done: outputs/ct_pairs_20000.json"
date
