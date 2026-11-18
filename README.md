# dl-final-project

Python environment is managed with [uv](https://docs.astral.sh/uv/).

Run `uv sync` to set up the venv (add `--group experiments` for the model code).

## Layout

- `data/raw_data/`: untouched downloads from each source
- `data/curated_data/`: hand- or agent-made inputs (entity lists, corrections, agent-scored answers)
- `data/processed_data/`: outputs, fully rebuilt by the build scripts
- `data/data_scripts/`: fetch and build scripts, plus the shared `qbank` package
- `docs/`: dataset documentation
- `notebooks/`: marimo notebooks
- `experiments/`, `conf/`: evaluation harness configured with Hydra, see [docs/experiments.md](./docs/experiments.md)
- `reproduce/`: the authors' code, with fixes for running it

## Running experiments

The Hydra harness in `experiments/` scores a model on a dataset: each trial hides one entity, asks
questions about it one at a time, and after each answer predicts 5 held-out questions about it. Every
run gets its own folder with its config, results and metrics, and is logged (see below). Details and
all options: [docs/experiments.md](./docs/experiments.md).

`make` lists every shortcut. The common ones:

```bash
make setup                                    # install (uv sync --group experiments)
make smoke                                    # gpt2 on countries, 3 trials: checks everything works
make run MODEL=metatrained DATA=countries N=200 ARGS='proportion=0.3'
make sweep EXP=countries_transfer             # a preset sweep from conf/experiment/
make runs                                     # table of every run so far (also saved as runs.csv)
```

`MODEL` is one of `gpt2`, `base`, `metatrained`, `ict`, `ours`; `DATA` one of `countries`,
`countries_split`, `twentyq_noobj`. Any other Hydra setting goes in `ARGS`.

### On Turing

The 8B models need a GPU with about 16 GB. Turing has them, plus the trained adapters
(`reproduce/ckpts/...`) and Llama-3.1-8B already downloaded.

The `turing-*` commands connect with `ssh <username>@turing.wpi.edu`, so first tell the Makefile your
Turing username. Each person creates their own `local.mk` file next to the `Makefile`, with one line:

```make
TURING_USER = yourname
```

The Makefile reads it if it exists. It's listed in `.gitignore`, so everyone keeps their own and it is
never committed. Without it the Makefile uses your computer's login name, which usually isn't your Turing
username. For a single command you can pass it directly instead: `make turing-status TURING_USER=yourname`.

Then:

```bash
make turing-push                              # copy the code over (after every change)
make turing-setup                             # once: install dependencies, build the countries data
make turing-sweep EXP=countries_transfer      # submit it as Slurm jobs, from a tmux session on Turing
make turing-status                            # your jobs and the sweep's log
make turing-pull                              # copy the run folders back, update runs.csv
make turing-wandb-sync                        # upload the W&B logs (compute nodes are offline)
```

### Without Turing

You need a CUDA GPU with about 16 GB (or a Mac with 32 GB+, slowly), access to the gated
Llama-3.1-8B (`uv run --group experiments huggingface-cli login`), and the adapter copied from Turing:
`rsync -av <user>@turing.wpi.edu:~/projects/dl-final-project/reproduce/ckpts reproduce/`.

### Logging

- Every run folder gets a `run_info.json`. It records the status, git commit, host, GPU, duration and settings.
- `make runs` collects every run into `runs.csv`.
- If you've run `wandb login`, each run is also logged to Weights & Biases (project `dl-final-project`), with accuracy, NLL, Brier and ECE plotted against questions asked.
- Set `wandb.entity` in `conf/config.yaml` to the team's W&B name, so that everyone's runs land in one place.
- `ARGS=wandb.enabled=false` turns W&B off for a run.

## Countries Dataset

See [here](./docs/countries-dataset.md) for more information.

## Notebooks

[marimo](https://marimo.io) notebooks live in `notebooks/`. Open one with
`uv run marimo edit notebooks/<name>.py` (or `marimo run` for a read-only app).

- `countries_eig_demo.py`: pick questions and answers, see which countries are still possible and
  which follow-up questions have the highest expected information gain.
