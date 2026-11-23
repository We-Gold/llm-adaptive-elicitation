#!/bin/bash
set -euo pipefail

# Create the environment (run on a login node: compute nodes have no internet)
~/.local/bin/uv venv -q --allow-existing --python 3.12 .venv
. .venv/bin/activate
~/.local/bin/uv pip install -q -r requirements.txt pyyaml pytest sentence-transformers gdown
~/.local/bin/uv pip install -q -e .

# Download the Twenty Questions answers once, then generate the dataset
if [ ! -f data/raw/twentyq/general_answers.csv ]; then
  gdown --folder "https://drive.google.com/drive/folders/1WKtcH6Eu6StEB5Pi1ttZJj7bEEhdDGp7" -O /tmp/ae_drive_$USER
  find /tmp/ae_drive_$USER -name "*_answers.csv" -exec cp {} data/raw/twentyq/ \;
fi
python scripts/generate_data.py --dataset twentyq

# Cache the embedding and language models for offline use on compute nodes
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Alibaba-NLP/gte-large-en-v1.5")
snapshot_download("Alibaba-NLP/new-impl")
# last: needs the accepted license and a token (hf auth login)
snapshot_download("meta-llama/Llama-3.1-8B", allow_patterns=["*.json", "*.safetensors", "*.model"])
PY
mkdir -p logs
echo "setup done"
