#!/bin/bash
# =============================================================================
# PERSON 1 — Data Generation (Aaditya)
# Task: Generate the 20k CT-DPO preference pairs using LLaMA-3-8B.
#       This produces the shared dataset all other experiments depend on.
#
# Expected runtime: ~4-6 hours (LLaMA-3 inference on 20k captions)
# GPU requirement:  1x A40/A100 48GB  (LLaVA-1.5 + LLaMA-3 both fit in 4-bit)
# Output:           outputs/ct_pairs_20000.json  (SHARE THIS with the team)
#
# Submit: sbatch slurm/job_person1_generate_pairs.sh
# Monitor: tail -f logs/person1_datagen_<jobid>.out
# =============================================================================

#SBATCH -J vlm_p1_datagen
#SBATCH -N 1
#SBATCH --gres=gpu:A40:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -q coc-ice
#SBATCH -o logs/person1_datagen_%j.out
#SBATCH -e logs/person1_datagen_%j.err

set -e
echo "=== Person 1: CT Pair Generation ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURMD_NODENAME"
echo "GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader)"
date

# ── Environment Setup ─────────────────────────────────────────────────────────
module purge
module load anaconda3/2023.03
module load cuda/11.8.0

cd ~/scratch/vlm_hallucinations_dl
source venv/bin/activate

export HF_HOME="$PWD/hf_cache"
export NLTK_DATA="$PWD/nltk_data"
export TRANSFORMERS_CACHE="$PWD/hf_cache"
export HF_TOKEN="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"

mkdir -p logs outputs

# ── Step 1: Compute PMI scores (if not cached) ────────────────────────────────
echo ""
echo "--- Step 1: Computing NPMI scores from COCO captions ---"
if [ ! -f "outputs/pmi_cache.json" ]; then
    python -c "
import sys; sys.path.insert(0, '.')
from data.coco_loader import COCODataset
from data.pmi import compute_npmi, save_pmi_cache
import yaml, logging
logging.basicConfig(level=logging.INFO)
with open('configs/config.yaml') as f:
    import yaml; cfg = yaml.safe_load(f)
coco = COCODataset(cfg['paths']['coco_train_images'],
                   cfg['paths']['coco_train_annotations'],
                   cfg['paths']['coco_train_captions'])
npmi = compute_npmi(coco, min_count=5)
save_pmi_cache(npmi, 'outputs/pmi_cache.json')
print(f'Saved NPMI for {len(npmi)} pairs to outputs/pmi_cache.json')
"
    echo "PMI computation complete."
else
    echo "PMI cache already exists, skipping."
fi

# ── Step 2: Generate 20k CT pairs with LLaMA-3-8B ────────────────────────────
echo ""
echo "--- Step 2: Generating 20,000 CT-DPO preference pairs (LLaMA-3) ---"
python scripts/generate_ct_pairs.py \
    --config configs/config.yaml \
    --n_pairs 20000 \
    --min_npmi 0.10 \
    --output outputs/ct_pairs_20000.json \
    --llama_model "meta-llama/Meta-Llama-3-8B-Instruct"

echo ""
echo "=== Generation complete ==="
echo "Output: outputs/ct_pairs_20000.json"
echo "Share this file with all team members via PACE shared storage."
echo "Suggested: cp outputs/ct_pairs_20000.json /storage/pace-ice/shared/vlm_ct_pairs/"
date
