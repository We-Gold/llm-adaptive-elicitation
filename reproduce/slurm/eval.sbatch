#!/bin/bash
# One line of slurm/eval_tasks.txt per array task, from slurm/make_eval_tasks.py.
#   sbatch -A cs541 -p short --array=0-$(($(wc -l < slurm/eval_tasks.txt) - 1))%12 slurm/eval.sbatch
#SBATCH --job-name=ae-eval
#SBATCH --gres=gpu:1
#SBATCH --constraint="A100|L40S|H200"
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/eval_%A_%a.out
set -uo pipefail
. .venv/bin/activate
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
read -r NAME ARGS <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" ${TASKS:-slurm/eval_tasks.txt})"
echo "task $SLURM_ARRAY_TASK_ID: $NAME ($ARGS) on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
python -u scripts/active/run_eval.py --model_name=Llama-3.1-8B --dataset=twentyq_noobj --split=test --split_type=entities \
  --n_designs=20 --n_targets=5 --device=cuda:0 --save_dir=results/$NAME $ARGS
