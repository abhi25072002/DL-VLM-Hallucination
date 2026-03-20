# Running VLM Hallucination on PACE (Georgia Tech)

This guide provides exactly what you need to request a GPU on the PACE cluster, set up your environment, and run the code.

---

## Step 1: Log in to PACE
SSH into the PACE interactive login node from your terminal:
```bash
ssh <your_gatech_username>@login-ice.pace.gatech.edu
```

*Note: You must be connected to the campus VPN if you are off-campus.*

---

## Step 2: Request an Interactive GPU Session
You need to request a compute node with an NVIDIA GPU. 
Run this SLURM command to request an interactive session with 1 GPU (preferably an `A40`, `RTX6000`, or `A100`), 32GB of RAM, and 4 CPU cores for 4 hours:

```bash
salloc -N 1 --gres=gpu:1 -c 4 --mem=32G -t 4:00:00 -q inferno
```

Wait until you see that you have been granted a node (your command prompt will change from `login-ice` to something like `ice123`).

---

## Step 3: Load Necessary Modules
PACE uses a module system. You need to load Python (Anaconda) and CUDA so the GPU can talk to PyTorch.

```bash
# Clear any loaded modules
module purge

# Load Anaconda and CUDA
module load anaconda3/2023.03
module load cuda/11.8.0
```

*Optional but recommended: Verify your GPU works by running `nvidia-smi`.*

---

## Step 4: Clone Your Project and Set Up the Environment
Now navigate to your scratch or home directory and clone the project you just pushed to GitHub:

```bash
# Go to your scratch directory (has more space and is faster)
cd ~/scratch

# Clone your repo
git clone git@github.gatech.edu:<YOUR_USERNAME>/vlm_hallucination.git
cd vlm_hallucination

# Create a virtual environment
python -m venv vlm_env
source vlm_env/bin/activate

# Install requirements
pip install --upgrade pip
pip install -r requirements.txt

# --- CRITICAL: AVOID HOME DIRECTORY QUOTA CRASHES ---
# Tell HuggingFace and NLTK to use your scratch folder, not your tiny home folder
export HF_HOME="$PWD/hf_cache"
export NLTK_DATA="$PWD/nltk_data"

mkdir -p "$HF_HOME"
mkdir -p "$NLTK_DATA"

# Download NLTK data to the safe directory
python -c "import nltk; import os; nltk.download('punkt', download_dir=os.environ['NLTK_DATA']); nltk.download('punkt_tab', download_dir=os.environ['NLTK_DATA']); nltk.download('averaged_perceptron_tagger', download_dir=os.environ['NLTK_DATA']); nltk.download('averaged_perceptron_tagger_eng', download_dir=os.environ['NLTK_DATA'])"
```

---

## Step 5: Download the Datasets
Because you are on a PACE compute node, you have blazing fast internet. You can download the COCO datasets directly to the cluster in a few minutes.

```bash
# Create directories
mkdir -p data/coco/annotations
mkdir -p data/pope

# Download COCO Train (18GB)
wget http://images.cocodataset.org/zips/train2017.zip
unzip -q train2017.zip -d data/coco/
rm train2017.zip

# Download COCO Val (6GB)
wget http://images.cocodataset.org/zips/val2014.zip
unzip -q val2014.zip -d data/coco/
rm val2014.zip

# Download COCO Annotations
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -q annotations_trainval2017.zip -d data/coco/
rm annotations_trainval2017.zip

wget http://images.cocodataset.org/annotations/annotations_trainval2014.zip
unzip -q annotations_trainval2014.zip -d data/coco/
rm annotations_trainval2014.zip

# Download POPE Datasets
wget https://raw.githubusercontent.com/AoiDragon/POPE/refs/heads/main/output/coco/coco_pope_adversarial.json -P data/pope/
wget https://raw.githubusercontent.com/AoiDragon/POPE/refs/heads/main/output/coco/coco_pope_popular.json -P data/pope/
wget https://raw.githubusercontent.com/AoiDragon/POPE/refs/heads/main/output/coco/coco_pope_random.json -P data/pope/
```

---

## Step 6: Create an `sbatch` Script (For Long Runs)
While you can run commands directly in your interactive `salloc` shell, training SFT or DPO can take hours. If your SSH connection drops, your run will die. It is highly recommended to use an `sbatch` script.

Create a file named `run_experiments.sh`:
```bash
nano run_experiments.sh
```

Paste the following into the file:
```bash
#!/bin/bash
#SBATCH -J vlm_eval
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -q inferno
#SBATCH -o logs/vlm_run_%j.out

# Load modules
module purge
module load anaconda3/2023.03
module load cuda/11.8.0

# Activate environment
source ~/scratch/vlm_hallucination/vlm_env/bin/activate
cd ~/scratch/vlm_hallucination

# Set storage overrides to avoid quota crashes
export HF_HOME="$PWD/hf_cache"
export NLTK_DATA="$PWD/nltk_data"

echo "Starting Vanilla Evaluation..."
python main.py --mode baseline --config configs/config.yaml

echo "Starting POPE Evaluation..."
python main.py --mode pope --split adversarial

echo "Done!"
```

Save and exit (`Ctrl+O`, `Enter`, `Ctrl+X`).

Make the logs folder and submit the job:
```bash
mkdir -p logs
sbatch run_experiments.sh
```

You can check on the status of your run with:
```bash
squeue -u <your_gatech_username>
```
To watch the live log output as it runs:
```bash
tail -f logs/vlm_run_<job_id>.out
```
