# `make` lists every target. Experiments are designed in conf/experiment/<name>.yaml; see docs/experiments.md.
SHELL := /bin/bash
-include local.mk

# Find uv where its installer puts it, which may not be on PATH in a non-login shell on Turing
export PATH := $(HOME)/.local/bin:$(PATH)

EXP ?= smoke
SLURM ?=
HF_MODEL ?= meta-llama/Llama-3.2-1B

# Copying results back from Turing: set TURING_USER in local.mk if it differs from your local user name
TURING_USER ?= $(USER)
TURING_DIR ?= projects/dl-final-project
TURING := $(TURING_USER)@turing.wpi.edu
comma := ,

UV := uv run --group experiments
PY := $(UV) python -m experiments
COUNTRIES := data/data_scripts/countries

# Print the Hugging Face cache location
SHOW_HF_CACHE := $(UV) python -c "from huggingface_hub import constants; \
	print('Hugging Face cache:', constants.HF_HUB_CACHE)"

.DEFAULT_GOAL := help
.PHONY: help uv setup login-hf login-wandb info download-model test smoke data fetch-countries build-countries \
	sample-examples experiment plan runs report play-live figures figures-export jobs wandb-sync turing-pull

help: # list targets
	@grep -E '^[a-z-]+:.*# ' $(firstword $(MAKEFILE_LIST)) | awk -F':.*# ' '{printf "  make %-18s %s\n", $$1, $$2}'

# --- Setup and checks ---

uv: # install uv if it's missing
	@command -v uv >/dev/null && echo "uv already installed: $$(uv --version)" || \
		curl -LsSf https://astral.sh/uv/install.sh | sh

setup: uv # install uv and the experiment dependencies
	uv sync --group experiments

login-hf: # Save the Hugging Face token for downloading Llama models
	$(UV) huggingface-cli login
	@$(SHOW_HF_CACHE)

login-wandb: # Save the W&B key (optional)
	$(UV) wandb login

info: # show the device and GPU a run here would use
	@$(UV) python -c "import torch; from experiments.common import pick_device; d = pick_device('auto'); \
		print('device', d, torch.cuda.get_device_name(0) if d.startswith('cuda') else '')"

download-model: # cache a Hugging Face model, on the login node: make download-model HF_MODEL=meta-llama/Llama-3.1-8B
	$(UV) huggingface-cli download $(HF_MODEL)
	@$(SHOW_HF_CACHE)

test: # run the tests
	$(UV) pytest tests reproduce/tests -q

smoke: # run conf/experiment/smoke.yaml from scratch: every program end to end on CPU in a few minutes
	rm -rf outputs/smoke
	$(PY).pipeline smoke

# --- Data (on the login node: compute nodes have no internet) ---

data: # export countries as Q/A text for the trial-based eval
	$(PY).data.countries

sample-examples: # write a sample of training examples to inspect; training generates its own
	OMP_NUM_THREADS=1 $(PY).histories

fetch-countries: # download every raw source again (slow: the World Bank API often fails and retries)
	for source in wikidata worldbank factbook un_m49; do uv run $(COUNTRIES)/fetch_$$source.py || exit 1; done

build-countries: # rebuild the processed countries dataset from raw and curated data
	uv run $(COUNTRIES)/build_features.py
	uv run $(COUNTRIES)/build_questions.py

# --- Experiments ---

experiment: # run conf/experiment/$(EXP).yaml here, or as Slurm jobs with SLURM=1: make experiment EXP=compare SLURM=1
	$(PY).pipeline $(EXP) $(if $(SLURM),--slurm)

plan: # print what make experiment would run, without running it: make plan EXP=compare SLURM=1
	@$(PY).pipeline $(EXP) $(if $(SLURM),--slurm) --dry-run

runs: # rebuild runs.csv from every run folder and show the latest
	@$(PY).index

report: # write results/<exp>/ (CSVs and REPORT.md) from the run folders: make report EXP=tune; all but smoke without EXP
	@$(PY).report $(if $(filter command line environment,$(origin EXP)),$(subst $(comma), ,$(EXP)))

play-live: # play the trained models in the browser, served from a Slurm GPU node: make play-live [HOURS=2]
	@notebooks/serve.sh notebooks/play_live.py $(or $(HOURS),2) $(TURING)

figures: # open the figures dashboard (figures/, agentfigs; installs it on first use)
	@[ -d figures/node_modules ] || (cd figures && npm install --no-fund --no-audit && npm run --silent setup)
	cd figures && npm run dashboard

figures-export: # export every figure to figures/exports/
	@[ -d figures/node_modules ] || (cd figures && npm install --no-fund --no-audit && npm run --silent setup)
	cd figures && npm run export

jobs: # your Slurm jobs, and the end of the newest log
	@squeue -u $$USER
	@log=$$(find logs -name "*.out" -print0 2>/dev/null | xargs -0 ls -t 2>/dev/null | head -1); \
		[ -n "$$log" ] && { echo; echo "== $$log"; tail -n 15 "$$log"; }; true

wandb-sync: # upload W&B runs logged offline on compute nodes
	find outputs -type d -name "offline-run-*" | xargs -r $(UV) wandb sync

turing-pull: # copy run folders back from Turing (run on your own machine) and rebuild runs.csv
	rsync -az $(TURING):$(TURING_DIR)/outputs ./
	@$(MAKE) --no-print-directory runs
	@$(MAKE) --no-print-directory report
