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

On Windows, use [WSL](https://learn.microsoft.com/windows/wsl/install) (Ubuntu): the Makefile needs bash,
`make`, `ssh` and `rsync`, which WSL has. Without WSL, call the underlying commands directly, e.g.
`uv run --group experiments python -m experiments.run model=gpt2 dataset=countries n_trials=20`.

### `make run` parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `MODEL` | `gpt2` | `gpt2`: tiny model for testing. `base`: Llama-3.1-8B, no fine-tuning. `metatrained`: the paper's model we trained. `ict`: the In-Context Tuning baseline. `ours`: our model (stub for now). |
| `DATA` | `countries` | `countries`: all 195 countries as test entities. `countries_split`: only the held-out 15%. `twentyq_noobj`: the paper's Twenty Questions (on Turing only). |
| `N` | `20` | Number of trials. Each hides one entity and plays one round of question-asking. |
| `ARGS` | empty | Any other setting, as space-separated Hydra `key=value` pairs (below). |

Settings for `ARGS` (defaults in `conf/config.yaml`):

| Setting | Default | Meaning |
| --- | --- | --- |
| `methods` | `[random,info_gain]` | How questions are chosen: `random`, `info_gain` (highest expected information gain), `mcts` (simulates future answers; slow, LLMs only), `similarity` (the ICT baseline's rule). All listed methods run on the same trials. |
| `proportion` | `null` | Only trials whose target answers are rare: `0.5` is the paper's "medium", `0.3` "hard". Rare on countries, so slow to sample. |
| `seed` | `0` | Random seed; the same seed draws the same entities and questions. |
| `trial_length` | `5` | Predictions are recorded after 0 to `trial_length - 1` questions asked. |
| `n_designs` | `20` | Candidate questions to choose from (the paper's N). |
| `n_targets` | `5` | Target questions predicted at each step (the paper's K). |
| `device` | `auto` | `cuda`, `mps`, `cpu`, or `auto` to pick the best available. |
| `wandb.enabled` | `true` | `false` skips W&B for this run. |

```bash
make run                                                   # gpt2, countries, 20 trials
make run MODEL=metatrained N=500
make run MODEL=metatrained ARGS='proportion=0.5 seed=1'
make run MODEL=base ARGS="'methods=[random,info_gain,mcts]' trial_length=4"
```

A list value needs its own quotes inside `ARGS`, as in the last line, or the shell mangles the brackets.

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
