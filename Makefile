# Experiment shortcuts. `make` lists them. Set your Turing username once in local.mk: TURING_USER = yourname
SHELL := /bin/bash
-include local.mk

MODEL ?= gpt2
DATA ?= countries
N ?= 20
EXP ?=
ARGS ?=
TURING_USER ?= $(USER)
TURING_DIR ?= projects/dl-final-project
TURING := $(TURING_USER)@turing.wpi.edu

UV := uv run --group experiments
RUN := $(UV) python -m experiments.run
POINT := $(if $(EXP),+experiment=$(EXP),model=$(MODEL) dataset=$(DATA) n_trials=$(N))
STAMP := $(shell date +%Y%m%d-%H%M%S)

.DEFAULT_GOAL := help
.PHONY: help setup test smoke run sweep runs slurm turing-push turing-setup turing-sweep turing-status \
	turing-pull turing-wandb-sync turing-shell

help: ## list targets
	@grep -E '^[a-z-]+:.*## ' $(firstword $(MAKEFILE_LIST)) | awk -F':.*## ' '{printf "  make %-18s %s\n", $$1, $$2}'
	@echo; echo "  variables: MODEL=$(MODEL) DATA=$(DATA) N=$(N) EXP=$(EXP) ARGS=$(ARGS) TURING_USER=$(TURING_USER)"

setup: ## install the experiment dependencies
	uv sync --group experiments

test: ## run the tests
	$(UV) pytest tests -q

smoke: ## check the pipeline on a laptop: gpt2, countries, 3 trials, no W&B
	$(RUN) model=gpt2 dataset=countries n_trials=3 wandb.enabled=false

run: ## one local run: make run MODEL=metatrained DATA=countries N=200 ARGS='proportion=0.3'
	$(RUN) model=$(MODEL) dataset=$(DATA) n_trials=$(N) $(ARGS)

sweep: ## local sweep: make sweep EXP=countries_transfer, or MODEL=base,metatrained seeds via ARGS='seed=0,1'
	$(RUN) -m $(POINT) $(ARGS)

runs: ## rebuild runs.csv from every run folder and show the latest
	@$(UV) python -m experiments.index

slurm: # on the Turing login node: submit the sweep as Slurm jobs (turing-sweep calls this)
	$(RUN) -m $(POINT) hydra/launcher=turing $(ARGS)

turing-push: ## copy the code to Turing, stamped with the current git commit
	@echo "$$(git rev-parse HEAD) $$([ -z "$$(git status --porcelain)" ] && echo clean || echo dirty)" > GIT_COMMIT
	rsync -az --exclude .venv --exclude __pycache__ --exclude data/processed_data/countries/elicit \
		experiments conf data tests docs pyproject.toml uv.lock .python-version Makefile README.md GIT_COMMIT \
		$(TURING):$(TURING_DIR)/

turing-setup: ## once, after turing-push: install uv and dependencies on Turing, build the countries data
	ssh $(TURING) 'export PATH=$$HOME/.local/bin:$$PATH; command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; \
		cd $(TURING_DIR) && uv sync --group experiments && uv run --group experiments python -m experiments.data.countries'

turing-sweep: ## start a sweep on Turing in tmux: make turing-sweep EXP=countries_transfer (or MODEL/DATA/N)
	printf '%s\n' 'cd $(TURING_DIR)' 'export PATH=$$HOME/.local/bin:$$PATH' \
		"make slurm EXP='$(EXP)' MODEL='$(MODEL)' DATA='$(DATA)' N='$(N)' ARGS='$(ARGS)' 2>&1 | tee sweeps/$(STAMP).log" \
		| ssh $(TURING) 'mkdir -p $(TURING_DIR)/sweeps && cat > $(TURING_DIR)/sweeps/$(STAMP).sh && \
		tmux new-session -d -s sweep-$(STAMP) "bash $(TURING_DIR)/sweeps/$(STAMP).sh"'
	@echo "started tmux session sweep-$(STAMP) on Turing; check it with: make turing-status"

turing-status: ## your Slurm jobs, and the end of the latest sweep's log
	@ssh $(TURING) 'squeue -u $$USER; cd $(TURING_DIR); f=$$(ls -t sweeps/*.log 2>/dev/null | head -1); \
		[ -n "$$f" ] && { echo; echo "== $$f"; tail -n 15 "$$f"; }; true'

turing-pull: ## copy run folders back from Turing and rebuild runs.csv
	@for d in $$(ssh $(TURING) 'cd $(TURING_DIR) && ls -d outputs multirun 2>/dev/null'); do \
		rsync -az $(TURING):$(TURING_DIR)/$$d ./ || exit 1; done
	@$(MAKE) --no-print-directory runs

turing-wandb-sync: ## upload W&B runs logged offline on Turing's compute nodes
	ssh $(TURING) 'cd $(TURING_DIR) && export PATH=$$HOME/.local/bin:$$PATH && \
		find outputs multirun -type d -name "offline-run-*" 2>/dev/null | xargs -r uv run --group experiments wandb sync'

turing-shell: ## open a shell on Turing in the project folder
	ssh -t $(TURING) 'cd $(TURING_DIR); exec $$SHELL -l'
