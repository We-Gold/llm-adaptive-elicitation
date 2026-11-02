#!/bin/bash
# Training. RTX PRO 6000 is excluded: the pinned torch 2.5.1 predates it.
#   meta-trained:  sbatch -A cs541 -p long slurm/train.sbatch
#   ICT baseline:  sbatch -A cs541 -p long --export=ALL,EXTRA=--ict slurm/train.sbatch
#   smoke test:    sbatch -A cs541 -p short --time=0:30:00 --export=ALL,EXTRA="--epochs=400",OUT=ckpts_smoke slurm/train.sbatch
# Stop by hand once val stops improving: the best checkpoint is already on disk, and train.py can't resume.
#SBATCH --job-name=ae-train
#SBATCH --gres=gpu:1
#SBATCH --constraint="A100|L40S|H200"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/train_%j.out
set -uo pipefail
. .venv/bin/activate
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "train on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
python -u scripts/finetune/run_finetune.py --dataset=twentyq_noobj --split=entities --model_name=Llama-3.1-8B \
  --save_dir=${OUT:-ckpts} --device=cuda:0 ${EXTRA:-}
