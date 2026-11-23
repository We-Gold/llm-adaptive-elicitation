# Experiments

`experiments/` runs the paper's evaluation (pick questions one at a time, score predictions on held-out
target questions) on any model and dataset, configured with [Hydra](https://hydra.cc). It imports the
authors' code from `reproduce/src/` rather than copying it, and does not change it.

## Setup

```bash
uv sync --group experiments   # torch, transformers, peft, hydra; Python 3.12 (pinned in .python-version)
uv run --group experiments pytest tests
```

Llama-3.1-8B is gated: accept the licence on Hugging Face, then `uv run --group experiments huggingface-cli login`.

## Running

The `Makefile` wraps these (`make` lists its targets); underneath, every run is one of:

```bash
# one run (cheap laptop check: gpt2, a few trials)
uv run --group experiments python -m experiments.run dataset=countries n_trials=3

# one run with the paper's model
uv run --group experiments python -m experiments.run model=metatrained dataset=countries n_trials=500 'methods=[random,info_gain]'

# a sweep: -m runs every combination
uv run --group experiments python -m experiments.run -m model=base,metatrained proportion=null,0.3 seed=0,1

# a preset sweep (conf/experiment/)
uv run --group experiments python -m experiments.run -m +experiment=countries_transfer
```

Every run writes to its own folder (`outputs/<date>/<time>_<model>_<dataset>/`, or `multirun/...` for
sweeps). Each folder holds:

- `.hydra/config.yaml`: the exact config the run used
- `results.json`: per-trial probabilities, in the same format as `reproduce/scripts/active/run_eval.py`
- `metrics.csv`: accuracy, NLL, Brier and ECE per method and number of questions asked
- `run_info.json`: status (`running`, `done`, `failed`), git commit, host, GPU, duration, W&B link
- `run.log`

To pool seeds, pass their folders to `reproduce/scripts/metrics.py`.

## Config groups (`conf/`)

| Key | Options | Meaning |
|---|---|---|
| `model` | `gpt2`, `base`, `metatrained`, `ict`, `ours` | which model class (`_target_`) and its settings; the first four are a base LLM plus an optional LoRA adapter (small trained weight matrices added on top of the frozen model) |
| `dataset` | `twentyq_noobj`, `countries`, `countries_split` | which entities and questions, and the answer options |
| `methods` | list of `random`, `info_gain`, `mcts`, `similarity` | question-selection policies, run on the same trials so they're paired |
| `proportion` | `null`, `0.5`, `0.3` | the paper's all / medium / hard targets |
| `wandb.enabled`, `wandb.entity` | `true` / `false`, team name | Weights & Biases logging |
| `hydra/launcher` | (default local), `turing` | where runs execute |

`n_designs` (candidate questions, the paper's N=20), `n_targets` (K=5), `trial_length`, `n_trials`,
`seed` and `device` are top-level keys in `conf/config.yaml`.

Presets in `conf/experiment/`: `fig4` and `fig5` re-run the paper's figures on Twenty Questions, and
`countries_transfer` runs the three Twenty Questions models, unchanged, on countries.

## Where it runs

- **Any machine:** the default launcher runs in the current process. `device=auto` picks CUDA, then
  Apple's GPU (MPS), then CPU. The 8B model needs about 16 GB of GPU memory in fp16.
- **Turing:** add `hydra/launcher=turing` to a `-m` command. It submits one Slurm job per sweep point
  (`conf/hydra/launcher/turing.yaml`). Run it from the login node after `uv sync --group experiments`
  and after downloading the models there, since compute nodes have no internet.

## Logging

- **Locally:** `make runs` (`python -m experiments.index`) scans every `run_info.json` under `outputs/` and
  `multirun/` and rebuilds `runs.csv`, with one row per run and method: settings, status, accuracy at the start
  and the end, ECE₂, commit and the run folder. It is rebuilt rather than appended to, so parallel Slurm jobs and
  folders copied back from Turing never clash.
- **Weights & Biases:** on whenever a key is available (`wandb login`), unless `wandb.enabled=false`.
  - Each run logs its full config and `run_info`, then every metric per method against `questions_asked`, so
    curves from different runs overlay.
  - `results.json` and `metrics.csv` are saved as an artifact.
  - Sweeps are grouped by their sweep folder.
  - Turing's compute nodes have no internet, so the Turing launcher sets `WANDB_MODE=offline` and
    `make turing-wandb-sync` uploads the runs from the login node.
- **Code version:** on Turing there is no `.git`, so `make turing-push` writes the commit (and whether there
  were uncommitted changes) to `GIT_COMMIT`, which runs read instead.

## Adding a model

`run.py` and the selectors only use `ElicitationModel` (`experiments/models/base.py`). Each step of a trial
they hand it a `Trial`: the Q/A pairs asked so far as tokens and as `(question id, answer)` pairs, plus the
candidate and target question ids.

- `predict(trial)` returns `[n_targets, n_answers]` probabilities. Every model needs it.
- `eig(trial)` returns a score per candidate question, and is used by method `info_gain`.
- `mcts` needs a language model to simulate answers, so it only works with `PaperModel`.

Our model is the stub `OurModel` in `experiments/models/ours.py` (config `conf/model/ours.yaml`). Fill in
`predict` and `eig`, then `make run MODEL=ours`. Until then it fails with "not implemented yet". For a
different model, add a class and a `conf/model/<name>.yaml` whose `_target_` points at it; the other keys are
passed to its constructor, along with `device`.

## Using the trained adapter elsewhere

`model.adapter` is a folder relative to the repo, or a Hugging Face Hub id. Two ways to use the
Turing-trained adapter elsewhere:

- copy `reproduce/ckpts/twentyq_noobj/entities/Llama-3.1-8B/` to the same path on your machine
- upload it to a private Hub repo and run with `model.adapter=<user>/<repo>`

## Countries data

`experiments/data/countries.py` converts `data/processed_data/countries/` into the authors' format. A
run builds it on first use, or you can build it with `uv run --group experiments python -m experiments.data.countries`.

- Unknown answers are left out per country, so `env.QidEnv` records real question ids. Upstream treats a
  question's position as its id, which would be wrong here.
- Answers are Yes/No. The Twenty Questions models were trained on No/Sometimes/Often/Yes, so on
  countries their probabilities are renormalised over Yes and No only.
- Countries questions are lopsided: the median target answer is shared by about 84% of countries.
  Only about 0.8% of random trials count as medium (`proportion=0.5`) and about 0.015% as hard (`0.3`).
  The filter redraws until a trial qualifies, so a hard trial takes about 7 s just to sample on a laptop.

## Twenty Questions data

Its raw files aren't in git. Download them and build the data the same way `reproduce/slurm/setup.sh`
does, then run `python scripts/generate_data.py --dataset twentyq` from `reproduce/`.
