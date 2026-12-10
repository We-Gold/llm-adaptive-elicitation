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
.PHONY: help bundle uv setup login-hf login-wandb info download-model test smoke data fetch-countries build-countries \
	sample-examples experiment plan graph resolve runs report play-live figures figures-results figures-export jobs wandb-sync turing-pull

help: # list targets
	@grep -E '^[a-z-]+:.*# ' $(firstword $(MAKEFILE_LIST)) | awk -F':.*# ' '{printf "  make %-18s %s\n", $$1, $$2}'

# --- Setup and checks ---

uv: # install uv if it's missing
	@command -v uv >/dev/null && echo "uv already installed: $$(uv --version)" || \
		curl -LsSf https://astral.sh/uv/install.sh | sh

setup: uv # install uv and the experiment dependencies
	uv sync --locked --group experiments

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

TESTS := $(UV) pytest tests reproduce/tests -q

test: # run the tests here, or with SLURM=1 on a compute node (waits and prints the result)
ifdef SLURM
	@mkdir -p logs; job=$$(sbatch --parsable --wait --job-name=tests --partition=short --time=00:30:00 --mem=16G \
		--cpus-per-task=4 --output=logs/tests-%j.out --wrap '$(TESTS)'); status=$$?; \
		tail -n 25 logs/tests-$$job.out; exit $$status
else
	$(TESTS)
endif

smoke: # run conf/experiment/smoke.yaml from scratch: every program end to end on gpt2 in a few minutes (SLURM=1 on Turing)
	rm -rf outputs/smoke
	$(PY).pipeline smoke $(if $(SLURM),--slurm)

# --- Data (on the login node: compute nodes have no internet) ---

data: # export countries as Q/A text for the trial-based eval of the paper's setup (experiments/paper)
	$(PY).paper.countries

sample-examples: # write a sample of training examples to inspect; training generates its own
	OMP_NUM_THREADS=1 $(PY).histories

fetch-countries: # download every raw source again (slow: the World Bank API often fails and retries)
	for source in wikidata worldbank factbook un_m49; do uv run $(COUNTRIES)/fetch_$$source.py || exit 1; done

build-countries: # rebuild the processed countries dataset from raw and curated data
	uv run $(COUNTRIES)/build_features.py
	uv run $(COUNTRIES)/build_questions.py

# --- Experiments ---

experiment: # run conf/experiment/$(EXP).yaml here, or as Slurm jobs with SLURM=1: make experiment EXP=main SLURM=1
	$(PY).pipeline $(EXP) $(if $(SLURM),--slurm)

plan: # print what make experiment would run, without running it: make plan EXP=main SLURM=1
	@$(PY).pipeline $(EXP) $(if $(SLURM),--slurm) --dry-run

graph: # every experiment after those it depends on: its question, runs done, and what it has decided
	@$(PY).status graph

resolve: # the values an experiment's training runs read from other experiments, and where each is written
	@$(PY).status resolve $(EXP)

runs: # rebuild runs.csv from every run folder and show the latest
	@$(PY).index

report: # write results/<exp>/ (CSVs and REPORT.md) from the run folders: make report EXP=main; all but smoke without EXP
	@$(PY).report $(if $(filter command line environment,$(origin EXP)),$(subst $(comma), ,$(EXP)))

bundle: report # one zip of the results to share: README with figures and tables, example games, reports, raw runs, data
	@$(PY).bundle

play-live: # play the trained models in the browser, served from a Slurm GPU node: make play-live [HOURS=2]
	@notebooks/serve.sh notebooks/play_live.py $(or $(HOURS),2) $(TURING)

figures: # open the figures dashboard (figures/, agentfigs; installs it on first use)
	@[ -d figures/node_modules ] || (cd figures && npm install --no-fund --no-audit && npm run --silent setup)
	cd figures && npm run dashboard

figures-results: report # copy the presentation notebook's charts and tables into figures/src/ (also done by make bundle)
	@$(PY).bundle --workspace

figures-export: # export every figure to figures/exports/ (PDFs for LaTeX)
	@[ -d figures/node_modules ] || (cd figures && npm install --no-fund --no-audit && npm run --silent setup)
	cd figures && npm run export

jobs: # each experiment's queued jobs: runs done, running runs' progress, and an estimate of the time left
	@$(PY).status jobs

wandb-sync: # upload W&B runs logged offline on compute nodes
	find outputs -type d -name "offline-run-*" | xargs -r $(UV) wandb sync

turing-pull: # copy run folders back from Turing (run on your own machine) and rebuild runs.csv
	rsync -az $(TURING):$(TURING_DIR)/outputs ./
	@$(MAKE) --no-print-directory runs
	@$(MAKE) --no-print-directory report
