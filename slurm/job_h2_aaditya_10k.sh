#!/bin/bash
#SBATCH -J vlm_h2_10k
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -q coc-ice
#SBATCH -o logs/h2_10k_%j.out
#SBATCH -e logs/h2_10k_%j.err

set -e
echo "=== H2: 10k pairs ==="
date

module purge
module load anaconda3/2023.03
module load cuda/11.8.0

cd ~/scratch/vlm_hallucinations_dl
source venv/bin/activate

export HF_HOME="$PWD/hf_cache"
export NLTK_DATA="$PWD/nltk_data"
export TRANSFORMERS_CACHE="$PWD/hf_cache"

mkdir -p logs outputs checkpoints

python experiments/run_h2_scale.py \
    --config configs/config.yaml \
    --pairs_file outputs/ct_pairs_20000.json \
    --sizes 10000 \
    --output outputs/h2_10k_results.json

echo "Done: outputs/h2_10k_results.json"
date
