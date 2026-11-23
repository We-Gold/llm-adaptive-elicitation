#!/bin/bash
set -euo pipefail
python3 slurm/make_eval_tasks.py

# Submit one model's eval tasks as an array (2 at a time) that starts once job $2 ends
eval_array() {
  local tasks=slurm/eval_tasks_$1.txt
  sbatch --parsable --dependency=afterany:$2 --array=0-$(($(wc -l < $tasks) - 1))%2 --export=ALL,TASKS=$tasks slurm/eval.sbatch
}

# Train both models, then evaluate. afterany lets a run stopped by the time limit still use its best checkpoint
OURS=$(sbatch --parsable --export=ALL,"EXTRA=--gradient_checkpointing --patience=20000" slurm/train.sbatch)
ICT=$(sbatch --parsable --export=ALL,"EXTRA=--ict --patience=20000" slurm/train.sbatch)
echo "train ours $OURS, ict $ICT"
echo "eval base $(eval_array base $ICT), ict $(eval_array ict $ICT), ours $(eval_array ours $OURS)"
