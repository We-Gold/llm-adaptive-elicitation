# dl-final-project

Python environment is managed with [uv](https://docs.astral.sh/uv/).

Run `uv sync` to set up the venv. For the experiments, run `make setup` (`uv sync --group experiments`)
instead: a plain `uv sync` uninstalls the experiment packages (PyTorch etc.) if they're installed.

## Layout

- `data/raw_data/`: untouched downloads from each source
- `data/curated_data/`: hand- or agent-made inputs (entity lists, corrections, agent-scored answers)
- `data/processed_data/`: outputs, fully rebuilt by the build scripts
- `data/data_scripts/`: fetch and build scripts, plus the shared `qbank` package
- `docs/`: dataset documentation
- `notebooks/`: marimo notebooks
- `experiments/`, `conf/`: the experiment harness ([Experiments](#experiments) below; internals in [docs/experiments.md](./docs/experiments.md))
- `reproduce/`: the authors' code, with fixes for running it

## Experiments

`experiments/` tests how well a model learns about a hidden thing (a country, an object) by asking
questions about it. It reproduces the evaluation from the paper we build on (Wang et al. 2025,
*Adaptive Elicitation of Latent Information Using Natural Language*). It runs any model on any dataset,
on your laptop or on Turing. Internals and every option: [docs/experiments.md](./docs/experiments.md).

### How an experiment works

An experiment is many **trials**. One trial on the countries dataset, with Japan as the hidden country:

1. **Hide an entity.** The *entity* is the thing being asked about: here a country, Japan. The model is
   never told which it is.
2. **Pick 5 target questions** whose answers the model must predict, e.g. *Is it in Europe?* (No) and
   *Does it have more than 10,000 km of coastline?* (Yes).
3. **Pick 20 candidate questions** it may ask, e.g. *Is it in Asia?* and *Is it an island country?*.
4. **Ask one random candidate first**, e.g. *Is it landlocked?* → No. The paper does this so the model
   never starts from nothing.
5. **Predict, then ask, repeatedly.** The model gives a probability for each target's answer, which is
   scored against the truth. Then a **method** chooses one more candidate to ask, its true answer is
   added to what the model knows, and the model predicts again. This repeats 4 times.

So each trial produces predictions after 0, 1, 2, 3 and 4 chosen questions. Averaged over many trials,
the results answer three questions:

- **Does the model learn from answers?** Accuracy should rise as more questions are asked.
- **Does asking smart questions help?** Compare the methods on the same trials:
  - `random` picks any candidate.
  - `info_gain` picks the candidate with the highest **expected information gain** (EIG): the one the
    model expects to reduce its uncertainty about the targets the most. It is much slower, because it
    simulates every candidate's possible answers.
  - `mcts` and `similarity` are the paper's other methods (a tree search, and the ICT baseline's rule).
- **Can its probabilities be trusted?** If it says 80%, is it right 80% of the time (calibration)?

Other terms you'll see:

- **Seed:** fixes the randomness, so the same seed draws the same entities and questions.
- **Medium / hard targets** (`proportion=0.5` / `0.3`): only trials whose target answers are rare,
  shared by under 50% / 30% of entities. Rare answers are where asking well should matter most.
- **Run:** one call with fixed settings. **Sweep:** many runs over combinations of settings, e.g. 3
  models × 3 seeds.

### Reading the results

Every run prints a table like this and saves it as `metrics.csv` in its run folder:

```
   method  n_selected  n_predictions  accuracy    nll  brier    ece   ece2  confidence
   random           0             15    0.7333 0.5000 0.1720 0.1490 0.2055      0.8447
   ...
info_gain           4             15    0.8667 0.4611 0.1253 0.0829 0.0948      0.9167
```

| Column | Meaning | Better |
| --- | --- | --- |
| `n_selected` | questions chosen by the method so far (the random first question isn't counted) | |
| `n_predictions` | trials × 5 targets, the number of predictions averaged over | more is more reliable |
| `accuracy` | share of targets where the most likely answer was the true one | higher |
| `nll` | negative log-likelihood: the average of −log(probability given to the true answer). The paper calls it perplexity. | lower |
| `brier` | squared error between the predicted probabilities and the true answer | lower |
| `ece`, `ece2` | expected calibration error: the gap between confidence and accuracy. Predictions are grouped into 10 confidence bins; `ece2` squares the gaps. | lower |
| `confidence` | average probability of the model's top answer | close to accuracy |

At `n_selected` 0 all methods are identical, since nothing has been chosen yet. What matters is how
fast each method's accuracy climbs afterwards. With few trials the numbers are noise: use a few hundred
trials and several seeds before drawing conclusions (the paper used thousands).

### Quick start

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from the repo folder:

   ```bash
   make setup     # installs PyTorch, transformers, Hydra etc. (a few GB, once)
   make smoke     # tiny model, 3 trials, about 30 s: checks everything works
   ```

2. Look at the output folder `make smoke` printed (`outputs/<date>/<time>_gpt2_countries/`), then run
   `make runs` to see it listed.
3. Set up W&B ([below](#logging-and-weights--biases)) so your runs are shared with the team.

On Windows, use [WSL](https://learn.microsoft.com/windows/wsl/install) (Ubuntu): the Makefile needs bash,
`make`, `ssh` and `rsync`, which WSL has. Without WSL, call the underlying commands directly, e.g.
`uv run --group experiments python -m experiments.run model=gpt2 dataset=countries n_trials=20`.

### Running experiments

`make` lists every shortcut. The common ones:

```bash
make run MODEL=metatrained DATA=countries N=200 ARGS='proportion=0.3'   # one run
make sweep MODEL=base,metatrained ARGS='seed=0,1,2'                     # 2 models × 3 seeds = 6 runs
make sweep EXP=countries_transfer                                       # a preset from conf/experiment/
make runs                                                               # table of every run so far
```

Results go to `outputs/<date>/<time>_<model>_<dataset>/` for a run, and
`multirun/<date>/<time>/<n>_<settings>/` for each run of a sweep.

#### Models

| `MODEL` | What it is | Needs |
| --- | --- | --- |
| `gpt2` | a tiny language model, untrained for this task: its scores mean nothing, it's for testing | any laptop |
| `base` | Llama-3.1-8B with no fine-tuning: the paper's weakest baseline | GPU with ~16 GB |
| `metatrained` | Llama-3.1-8B plus the LoRA adapter we trained on Twenty Questions: the paper's model | GPU + adapter (on Turing) |
| `ict` | Llama-3.1-8B plus the In-Context Tuning baseline's adapter | GPU + adapter (on Turing) |
| `ours` | our model; a stub until we implement it ([how](./docs/experiments.md#adding-a-model)) | |

The Llama models were trained on Twenty Questions, so on countries they're tested on data they never
saw. On countries their answer probabilities are renormalised over Yes/No.

#### `make run` parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `MODEL` | `gpt2` | see the table above |
| `DATA` | `countries` | `countries`: all 195 countries. `countries_split`: only the held-out 15%. `twentyq_noobj`: the paper's Twenty Questions (on Turing only). |
| `N` | `20` | number of trials |
| `ARGS` | empty | any other setting, as space-separated `key=value` pairs (below) |

Settings for `ARGS` (defaults in `conf/config.yaml`):

| Setting | Default | Meaning |
| --- | --- | --- |
| `methods` | `[random,info_gain]` | how questions are chosen: `random`, `info_gain`, `mcts` (slow; language models only), `similarity`. All listed methods run on the same trials. |
| `proportion` | `null` | `0.5` medium or `0.3` hard targets only. Hard trials are rare on countries, so slow to sample. |
| `seed` | `0` | random seed |
| `trial_length` | `5` | predictions are recorded after 0 to `trial_length - 1` chosen questions |
| `n_designs` | `20` | candidate questions per trial (the paper's N) |
| `n_targets` | `5` | target questions per trial (the paper's K) |
| `device` | `auto` | `cuda`, `mps`, `cpu`, or `auto` to pick the best available |
| `wandb.enabled` | `true` | `false` skips W&B for this run |

```bash
make run                                                   # gpt2, countries, 20 trials
make run MODEL=metatrained N=500
make run MODEL=metatrained ARGS='proportion=0.5 seed=1'
make run MODEL=base ARGS="'methods=[random,info_gain,mcts]' trial_length=4"
```

A list value needs its own quotes inside `ARGS`, as in the last line, or the shell mangles the brackets.

**How long things take.** `gpt2` on a laptop takes about 7 s per trial with `random` and `info_gain`. An
8B model on one of Turing's A30 GPUs takes about 20 s per trial, almost all of it in `info_gain`. The
`countries_transfer` preset is 27 runs of 400 trials, roughly 30 hours with Turing's limit of 2 GPUs at
once (an estimate from our Twenty Questions runs).

### Logging and Weights & Biases

Every run is logged in two places:

- **Locally, always.** Each run folder gets a `run_info.json`: status (`running`, `done`, `failed`, with
  the error), git commit, machine, GPU, duration and settings. `make runs` collects every run into
  `runs.csv`, one row per run and method.
- **[Weights & Biases](https://wandb.ai) (W&B), once you've logged in.** A website where each run gets a
  page with its settings and charts, and the team sees everyone's runs in one place.

Setting up W&B:

1. Create an account at [wandb.ai](https://wandb.ai). It's free for academic use.
2. Log in from the repo folder (after `make setup`):

   ```bash
   uv run --group experiments wandb login
   ```

   It asks for your API key, from [wandb.ai/authorize](https://wandb.ai/authorize). The key is saved in
   your home folder (`~/.netrc`, or `%USERPROFILE%\_netrc` on Windows), outside the repo. **Never put the
   key in a repo file**: anything committed is visible to everyone with access to the repo.
3. Join the team. One person creates a team on wandb.ai and invites everyone. Then set its name once in
   `conf/config.yaml` and commit it:

   ```yaml
   wandb:
     entity: <team name>   # null sends runs to your personal account instead
   ```

4. Check it works: `make run N=3`. The output ends with a "View run at" link, also saved as `wandb_url`
   in the run's `run_info.json`.

What gets logged: the full settings, then each method's accuracy, NLL, Brier, ECE, ECE₂ and confidence
against `questions_asked`. Runs overlay on one chart, so you can plot `random/accuracy` against
`info_gain/accuracy`, or one model against another. `results.json` and `metrics.csv` are saved with
each run, and runs from one sweep are grouped. Tags (model, dataset, methods) let you filter.

If you're not logged in, runs still work and log only locally. To skip W&B for one run, add
`ARGS=wandb.enabled=false`.

On Turing, log in once on the login node too: `make turing-shell`, then the same `wandb login` command.
Turing's compute nodes have no internet, so jobs there log to W&B offline, and `make turing-wandb-sync`
uploads them afterwards.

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

`turing-sweep` takes the same `MODEL`, `DATA`, `N` and `ARGS` as `make sweep`. Each run becomes one Slurm
job on one A30 GPU, at most 2 at once. The sweep is started inside tmux on Turing, so you can close your
laptop while it runs.

### Without Turing

You need a CUDA GPU with about 16 GB (or a Mac with 32 GB+, slowly), access to the gated
Llama-3.1-8B, and the adapters copied from Turing:

1. Accept Meta's licence on the [Llama-3.1-8B page](https://huggingface.co/meta-llama/Llama-3.1-8B), then
   run `uv run --group experiments huggingface-cli login`.
2. Copy the adapters:
   `rsync -av <user>@turing.wpi.edu:~/projects/dl-final-project/reproduce/ckpts reproduce/`.

### Troubleshooting

| Problem | Fix |
| --- | --- |
| `zsh: no matches found: methods=[...]` | quote list values: `ARGS="'methods=[random,info_gain]'"` |
| `ModuleNotFoundError: torch` | the experiment packages aren't installed. Run `make setup`. A plain `uv sync` uninstalls them, so use `uv sync --group experiments` |
| `401` or "gated repo" when loading Llama | accept the licence on Hugging Face and log in (above) |
| adapter or `reproduce/ckpts/...` not found | the adapters are only on Turing; copy them (above) |
| `CUDA out of memory` | the 8B models need ~16 GB of GPU memory; use Turing, or `MODEL=gpt2` for testing |
| `proportion=0.3` on countries is very slow | expected: hard trials are rare, and the sampler redraws until one qualifies |
| run not on W&B, and `wandb_url` is `null` in `run_info.json` | not logged in; run `wandb login` (above) |
| `turing-*` asks for a password or says permission denied | check `TURING_USER` in `local.mk` |

## Countries Dataset

See [here](./docs/countries-dataset.md) for more information.

## Notebooks

[marimo](https://marimo.io) notebooks live in `notebooks/`. Open one with
`uv run marimo edit notebooks/<name>.py` (or `marimo run` for a read-only app).

- `countries_eig_demo.py`: pick questions and answers, see which countries are still possible and
  which follow-up questions have the highest expected information gain.
