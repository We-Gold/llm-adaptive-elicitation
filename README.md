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
questions about it one at a time, and after each answer predicts 5 held-out questions about it. Details
and all options: [docs/experiments.md](./docs/experiments.md).

Install with `uv sync --group experiments`, and pass `--group experiments` to every `uv run` (plain
`uv run` removes the group's packages again).

### Example: the paper's meta-trained model on countries, on Turing

Turing already has the trained adapter (`reproduce/ckpts/twentyq_noobj/entities/Llama-3.1-8B`) and
Llama-3.1-8B in its Hugging Face cache.

1. Copy the code over, from the repo root on your machine (`reproduce/` on Turing is left alone):

   ```bash
   rsync -av --exclude .venv --exclude '__pycache__' --exclude outputs --exclude multirun \
     experiments conf data pyproject.toml uv.lock .python-version README.md \
     <user>@turing.wpi.edu:~/projects/dl-final-project/
   ```

2. Install, once, on the login node (compute nodes have no internet):

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   cd ~/projects/dl-final-project
   uv sync --group experiments
   uv run --group experiments python -m experiments.data.countries   # build the countries JSON once
   ```

3. Submit a small test job, then the full comparison. Each sweep point is one Slurm job (one A30, at
   most 2 at once). Hydra waits for the jobs, so run it inside `tmux`.

   ```bash
   uv run --group experiments python -m experiments.run -m model=metatrained dataset=countries n_trials=20 hydra/launcher=turing
   uv run --group experiments python -m experiments.run -m +experiment=countries_transfer hydra/launcher=turing
   ```

   `countries_transfer` runs `base`, `ict` and `metatrained` on countries, random vs EIG selection,
   over several seeds. Check jobs with `squeue -u <user>`.

4. Copy the results back. Each run folder has a `metrics.csv` (accuracy, NLL, Brier, ECE after each
   question):

   ```bash
   rsync -av <user>@turing.wpi.edu:~/projects/dl-final-project/multirun ./
   ```

### Without Turing

The 8B models need a CUDA GPU with about 16 GB, or a Mac with 32 GB+ (slow). You also need access to
the gated Llama-3.1-8B (`uv run --group experiments huggingface-cli login`) and a copy of the adapter
from Turing at the same path:

```bash
rsync -av <user>@turing.wpi.edu:~/projects/dl-final-project/reproduce/ckpts reproduce/
uv run --group experiments python -m experiments.run model=metatrained dataset=countries n_trials=20
```

On a laptop, `model=gpt2` checks the pipeline end to end (its scores mean nothing).

## Countries Dataset

See [here](./docs/countries-dataset.md) for more information.

## Notebooks

[marimo](https://marimo.io) notebooks live in `notebooks/`. Open one with
`uv run marimo edit notebooks/<name>.py` (or `marimo run` for a read-only app).

- `countries_eig_demo.py`: pick questions and answers, see which countries are still possible and
  which follow-up questions have the highest expected information gain.
