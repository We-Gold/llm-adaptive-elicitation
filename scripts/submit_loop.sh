#!/bin/bash
cd "$(dirname "$0")/.."
until uv run --group experiments python -m experiments.pipeline "$1" --slurm 2>&1 | tee -a "logs/$1_submit.log" \
      | grep -q "submitted the report"; do
  sleep 600
done
echo "$(date): all runs of $1 submitted" >> "logs/$1_submit.log"
