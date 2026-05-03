#!/bin/bash
#SBATCH -J vlm_h2_20k_pope
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -q coc-ice
#SBATCH -o logs/h2_20k_pope_%j.out
#SBATCH -e logs/h2_20k_pope_%j.err

set -e
echo "=== H2 20k: POPE evaluation only (resume from checkpoint) ==="
date

module purge
module load anaconda3/2023.03
module load cuda/11.8.0

cd ~/scratch/vlm_hallucinations_dl
source venv/bin/activate

export HF_HOME="$PWD/hf_cache"
export NLTK_DATA="$PWD/nltk_data"
export TRANSFORMERS_CACHE="$PWD/hf_cache"

mkdir -p logs outputs

python experiments/run_pope.py \
    --config configs/config.yaml \
    --model ct_dpo_20k \
    --adapter checkpoints/h2_ct_dpo_20k/final \
    --split adversarial

echo "Done: outputs/h2_20k_results.json"
date
