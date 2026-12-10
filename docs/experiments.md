# Running experiments

An experiment is a file in `conf/experiment/`. It states a question, the experiments it depends on, and grids of
what it trains and evaluates.

```bash
make graph                       # every experiment in order, its runs done and what it decided
make plan EXP=main               # the commands it would run
make experiment EXP=main         # run them here
make experiment EXP=main SLURM=1 # or as Slurm jobs, each waiting for the runs it uses
make report EXP=main             # rebuild results/main/ from the run folders
```

Rerunning an experiment skips finished runs and resumes unfinished training. Delete a run's folder to run it again.

## The experiments

In the paper's order:

| Experiment | Question | Evaluates on |
|---|---|---|
| `training_format` | Do implicit and sequence learn better from transcripts than from single answers? | val |
| `tune_lr` | Which learning rate for each approach and backbone? | val loss |
| `label_smoothing` | Does label smoothing help the models choose questions? | val |
| `main` | Which approach elicits best, at what cost, and does it hold at scale? | test |
| `rule` | Does Wang et al.'s target rule beat country information gain? | test |
| `smoke` | Does every program run end to end? | val |
| `paper/*` | Wang et al.'s setup ([Baseline reproduction](baseline.md)) | |

```
training_format ─> tune_lr ─> label_smoothing ─> main ─> rule
```

## Experiment files

```yaml
question: Which approach elicits best, at what cost, and does it hold at scale?
depends_on: [training_format, tune_lr, label_smoothing]
train:
  backbone: [llama1b, llama8b]
  approach: [explicit, implicit, sequence]
  seed: {llama1b: [0, 1, 2], llama8b: [0, 1, 2]}
evaluate:
  references: [exact]
  eval_split: test
  setting: [new_questions, new_countries]
  rule: {explicit: [country_ig], implicit: [country_ig], sequence: [country_ig, target_ig], exact: [country_ig]}
  play: {choosers: [model, random, exact]}
  context: {rule: country_ig}
```

| Key | Meaning |
|---|---|
| `train` | a grid of training settings: a list varies, a scalar is fixed, a mapping gives values per value of an earlier key |
| `evaluate` | every trained model and reference, in every combination, by each program listed (`play`, `context`) |
| `decide` | a rule that chooses a value from the runs, e.g. `{lr: lowest_val_loss}` |
| `conclusion` | a choice we write after reading the report, with its `reason` |
| `slurm` | job resources, overriding `conf/slurm.yaml` |

## Decisions

A config reads a value another experiment decided by naming it:

```yaml
lr: ${decision:tune_lr,${backbone.name},implicit,lr}
```

The value comes from that experiment's `conclusion`, or from `results/<experiment>/decisions.yaml` written by its
`decide` rule. A run may only read decisions of experiments it depends on.

```bash
make resolve EXP=main            # every decided value main reads, and where it is written
```

A training run identical to a finished run of an upstream experiment reuses that model.

## Slurm

```bash
make jobs                        # progress and time left for each experiment's queued jobs
scripts/submit_loop.sh main      # resubmit every 10 minutes while over Slurm's 100-job limit
pkill -f "submit_loop.sh main"
make test SLURM=1                # the tests on a compute node
```

Logs go to `logs/<experiment>/`. Copy results to your own machine with `make turing-pull`; set
`TURING_USER = <name>` in `local.mk` if your user names differ.

## Run folders

```
outputs/main/train/llama1b/explicit/seed0/
  config.yaml          the resolved config
  run_info.json        status, decisions read, git commit, host, GPU, Slurm job, costs
  metrics.jsonl        train and val metrics by step
  progress.json        steps done, for make jobs
  checkpoints/         last/, best_new_questions/, best_new_countries/
outputs/main/play/llama1b/explicit/seed0/new_questions/country_ig/
  metrics.csv          one row per chooser and number of questions asked
  results.jsonl        every step of every trial
```

```bash
make runs                        # collect every run folder into runs.csv
```

## Results

```
results/README.md              index of the reports, and every CSV column
results/main/
  REPORT.md                    tables for reading, one section per kind of run
  runs.csv  training.csv  training_curves.csv  context.csv  context_summary.csv  play.csv  costs.csv
  decisions.yaml               what the decide rules chose
```

Every number comes from `experiments/results.py`, with 95% bootstrap intervals over trials. The notebooks use it too.

```python
from experiments import results

runs = results.find_runs("main")
per_length, overall = results.context_summary(runs[0])
```

## Weights & Biases

Runs always log to their run folder. To also log to W&B, set `wandb.entity` in `conf/common/run.yaml` and run:

```bash
make login-wandb
make wandb-sync                  # on Turing: upload runs logged offline on compute nodes
```

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `zsh: no matches found: methods=[...]` | quote list values: `'methods=[random,info_gain]'` |
| `ModuleNotFoundError: torch` | `make setup` (a plain `uv sync` removes the experiment packages) |
| `401` or "gated repo" loading Llama | accept the licence on the model's Hugging Face page, then `make login-hf` |
| `reproduce/ckpts/...` not found | the baseline adapters are only on Turing |
| `CUDA out of memory` | the 8B models need ~16 GB; use `backbone=llama1b` or `gpt2` |
| `sbatch: command not found` | `SLURM=1` only works on Turing |
