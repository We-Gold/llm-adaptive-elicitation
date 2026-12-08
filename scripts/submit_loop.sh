#!/bin/bash
# Resubmit an experiment every 10 minutes until every run is queued (Slurm allows 100 queued jobs per user).
# Usage: scripts/submit_loop.sh <experiment>; stop it with: pkill -f "submit_loop.sh $1"
cd "$(dirname "$0")/.."
until uv run --group experiments python -m experiments.pipeline "$1" --slurm 2>&1 | tee -a "logs/$1_submit.log" \
      | grep -q "submitted the report"; do
  sleep 600
done
echo "$(date): all runs of $1 submitted" >> "logs/$1_submit.log"
