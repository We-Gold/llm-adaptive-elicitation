# dl-final-project

Choosing yes/no questions that identify a hidden country, with LLMs that estimate information gain.

```bash
make setup        # install dependencies (uv, Python 3.12)
make smoke        # train and evaluate everything on gpt2 in a few minutes (conf/experiment/smoke.yaml)
make test         # the tests
make              # list every target
```

## Layout

| Folder | Contents |
|---|---|
| `data/` | the countries dataset: raw downloads, curated inputs, build scripts, processed CSVs ([docs](docs/countries-dataset.md)) |
| `experiments/`, `conf/` | our models, training, the countries game and the trial-based eval, configured with Hydra ([docs](docs/experiments.md)) |
| `reproduce/` | the Wang et al. (2025) code, with our fixes and replication report |
| `notebooks/` | marimo notebooks: `uv run marimo edit notebooks/countries_eig_demo.py`; play against the trained models with `uv run --group experiments marimo run notebooks/play_live.py`; project run times from the measured runs with `uv run marimo run notebooks/inference_time_scaling.py` |
| `figures/` | the paper's figures and diagrams, made with agentfigs: `make figures` opens the dashboard ([docs](figures/README.md)) |
| `tests/` | `make test` |

## Running experiments

An experiment is a file in `conf/experiment/`: the question it answers, the experiments it depends on, what it
trains and evaluates, and what it decides for the experiments after it
([docs](docs/experiments.md#questions-and-experiments)).

```bash
make graph                     # every experiment in order: runs done, and what it has decided
make resolve EXP=main          # the values its runs read from other experiments, and where each is written
make plan EXP=main             # the commands it would run
make experiment EXP=main       # run them here; results in outputs/main/, the report in results/main/
make report EXP=main           # rebuild the report (CSVs and REPORT.md) from the run folders
```

Rerunning an experiment skips finished runs and resumes unfinished training. An experiment that decides by
judgment needs its `conclusion:` written in its file after its report, before the experiments that depend on it
can be planned. For a one-off run, call a program directly with Hydra settings:
`uv run --group experiments python -m experiments.train approach=implicit approach.format=transcript
approach.lr=1e-4 approach.label_smoothing=0 backbone=gpt2 optim.max_steps=50`.

## On Turing

Connect with VS Code (Remote SSH), clone the repo, and run on the login node:

```bash
make setup data
make login-hf                                          # save your HF token in ~; prints the model cache
make download-model HF_MODEL=meta-llama/Llama-3.2-1B   # compute nodes are offline
make test SLURM=1                                      # the tests, on a compute node
make smoke SLURM=1                                     # everything end to end on gpt2, as Slurm jobs
make experiment EXP=main SLURM=1                       # one job per run, each waiting for the runs it uses
make jobs                                              # progress and time left, per experiment (logs/<experiment>/)
make wandb-sync                                        # upload runs logged offline
```

Slurm resources are in `conf/slurm.yaml`; an experiment file overrides them with `slurm:`. To copy results to
your own machine, run `make turing-pull` there (set `TURING_USER = yourname` in `local.mk` if needed).

## Weights & Biases

Runs always log locally (`run_info.json`, `metrics.*` in each run folder). To also log to W&B:

1. `make login-wandb`, with the key from [wandb.ai/authorize](https://wandb.ai/authorize). It's saved in your
   home folder; never put it in a repo file.
2. Set the team once in `conf/common/run.yaml`: `wandb.entity: <team name>`.

Run `make login-wandb` on Turing's login node too. Jobs there log offline, and `make wandb-sync` uploads them.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `zsh: no matches found: methods=[...]` | quote list values on the command line: `'methods=[random,model_ig]'` |
| `ModuleNotFoundError: torch` | `make setup` (a plain `uv sync` removes the experiment packages) |
| `401` or "gated repo" loading Llama | accept the licence on the model's Hugging Face page, then `make login-hf` |
| `reproduce/ckpts/...` not found | the baseline adapters are only on Turing |
| `CUDA out of memory` | the 8B models need ~16 GB; use `backbone: llama1b` or `gpt2` |
| `sbatch: command not found` | `SLURM=1` only works on Turing |
