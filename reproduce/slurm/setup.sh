#!/bin/bash
# One-time setup on the Turing LOGIN node (compute nodes have no internet). From ~/projects/dl-final-project/reproduce:
#   bash slurm/setup.sh
set -euo pipefail
~/.local/bin/uv venv -q --allow-existing --python 3.12 .venv
. .venv/bin/activate
~/.local/bin/uv pip install -q -r requirements.txt pyyaml pytest sentence-transformers gdown
~/.local/bin/uv pip install -q -e .

if [ ! -f data/raw/twentyq/general_answers.csv ]; then
  gdown --folder "https://drive.google.com/drive/folders/1WKtcH6Eu6StEB5Pi1ttZJj7bEEhdDGp7" -O /tmp/ae_drive_$USER
  find /tmp/ae_drive_$USER -name "*_answers.csv" -exec cp {} data/raw/twentyq/ \;
fi
python scripts/generate_data.py --dataset twentyq

python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Alibaba-NLP/gte-large-en-v1.5")
snapshot_download("Alibaba-NLP/new-impl")
# last: needs the accepted license and a token (hf auth login)
snapshot_download("meta-llama/Llama-3.1-8B", allow_patterns=["*.json", "*.safetensors", "*.model"])
PY
mkdir -p logs
echo "setup done"
