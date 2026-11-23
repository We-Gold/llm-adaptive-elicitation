#!/bin/bash
# Training, submitted by slurm/submit.sh. EXTRA carries --ict, --patience and --gradient_checkpointing.
# train.py can't resume, but it saves every new best, so hitting the 2-day limit only ends training early.
#SBATCH --job-name=ae-train
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --gres=gpu:1
#SBATCH --constraint=A30
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/train_%j.out
set -uo pipefail
. .venv/bin/activate
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "train on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
python -u scripts/finetune/run_finetune.py --dataset=twentyq_noobj --split=entities --model_name=Llama-3.1-8B \
  --save_dir=${OUT:-ckpts} --device=cuda:0 ${EXTRA:-}
