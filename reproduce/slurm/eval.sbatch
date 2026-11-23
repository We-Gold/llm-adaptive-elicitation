#!/bin/bash
#SBATCH --job-name=ae-eval
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --gres=gpu:1
#SBATCH --constraint=A30
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/eval_%A_%a.out
set -uo pipefail
. .venv/bin/activate
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Read this array task's line of $TASKS (a slurm/eval_tasks_*.txt from make_eval_tasks.py)
read -r NAME ARGS <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $TASKS)"
echo "task $SLURM_ARRAY_TASK_ID: $NAME ($ARGS) on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

# Run the evaluation, saving results under results/$NAME
python -u scripts/active/run_eval.py --model_name=Llama-3.1-8B --dataset=twentyq_noobj --split=test --split_type=entities \
  --n_designs=20 --n_targets=5 --device=cuda:0 --save_dir=results/$NAME $ARGS
