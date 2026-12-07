# Experiments

Four programs share one dataset (`experiments/bank.py`), one question split, and one run-folder layout:

| Program | In an experiment file | Config |
|---|---|---|
| `experiments.train` | `run: train` | `conf/train.yaml` + `task/`, `backbone/`, `split/` |
| `experiments.play` | `run: play` | `conf/play.yaml` + `elicitor/`, `split/` |
| `experiments.context` | `run: context` | `conf/context.yaml` + `elicitor/`, `split/` |
| `experiments.paper.run` | `run: eval` | `conf/paper/eval.yaml` + `conf/paper/model/`, `conf/paper/dataset/` |

All three include `conf/common/run.yaml` (seed, device, W&B, run folders).

## Experiment files

`conf/experiment/<name>.yaml` lists steps; `experiments/pipeline.py` runs them (`make experiment EXP=<name>`,
`SLURM=1` for Slurm jobs, `make plan` to print the commands). Each step runs one program, in its own folder
`outputs/<name>/<step>/`. Everything in a step except the keys below is a Hydra setting of that program.

With `SLURM=1`, each submitted job's id is written to its run folder (`slurm_job`). Submitting again skips
finished runs and runs whose job is still queued, and new runs wait for queued ones they depend on. Slurm allows
100 queued jobs per user: at that limit the pipeline stops and says how many runs are left, and
`scripts/submit_loop.sh <name>` resubmits every 10 minutes until all are in (stop it with
`pkill -f "submit_loop.sh <name>"`).

```yaml
shared:                                  # settings for every step of a program
  train: {backbone: llama1b, optim: {max_steps: 1000}}
slurm: {time: "12:00:00"}                # job resources for every step (defaults: conf/slurm.yaml)
steps:
  train_explicit: {run: train, task: explicit}
  play_explicit: {run: play, elicitor: explicit, model_from: train_explicit}
  play_oracle: {run: play, elicitor: oracle, slurm: {gpus: 0}}
  eval: {run: eval, sweep: {model: [base, metatrained], seed: [0, 1]}}
```

| Key | Meaning |
|---|---|
| `run` | `train`, `play`, `context` or `eval` |
| `model_from` | an earlier train step whose model a play or context step uses; with Slurm, its job waits for that one. If that step is swept, this step runs once per trained model, in folders named after both sweep points |
| `sweep` | run once per combination, in subfolders like `eval/model-base_seed-0/` |
| `slurm` | this step's job resources |

Steps run in file order. A step whose folder holds a finished run is skipped, and training in a folder with a
checkpoint resumes, so rerunning an experiment after a failure or a Slurm time limit picks up where it
stopped. Delete a step's folder to run it again. `make test` composes every run of every experiment file, so a
misspelled setting fails there rather than in a job.

| File | What it runs |
|---|---|
| `smoke.yaml` | every program on gpt2, a few steps and trials (`make smoke`) |
| `compare.yaml` | explicit, implicit and sequence models on Llama-3.2-1B, then the game with each and the oracle, and each by context length |
| `final_tune_1b.yaml` | the final comparison's tuning on llama1b, split both: lr x label smoothing per model in its final format, selected per setting by val loss (`smoke_final.yaml` checks the pieces on gpt2) |
| `sequence_full.yaml` | the sequence model trained on whole transcripts (`task=sequence_full`) vs the prompt change alone, on the by-country split (`smoke_sequence_full.yaml` checks it on gpt2) |
| `paper/fig4.yaml`, `paper/fig5.yaml` | the replication's Twenty Questions evals (`make experiment EXP=paper/fig4`) |
| `paper/countries_transfer.yaml` | the Twenty Questions baseline models on countries |

## Run folders

```
outputs/compare/train_explicit/
  config.yaml          the resolved config, written once; play and resume rebuild the run from it
  run_info.json        status, kind, git commit (+ dirty), host, GPU, Slurm job, W&B link
  metrics.jsonl        training: train/* and val/* by step
  checkpoints/last/    adapter, head.pt, state.pt (optimizer, scheduler, RNG, step)
  checkpoints/best/    adapter and head at the best validation loss
outputs/compare/play_explicit/
  metrics.csv          one row per method and number of questions asked
  results.jsonl        every step of every trial
```

`make runs` collects every folder under `outputs/` into `runs.csv`, with an `experiment` column; W&B groups
runs by experiment too. A program run outside an experiment writes to `outputs/<date>/<time>_<run name>/`.

## Results

`make report EXP=<name>` (several: `EXP=compare,tune`; every experiment but smoke: `make report`) summarizes an
experiment's run folders into `results/<name>/`, for sharing. `make experiment` writes it at the end, and with
`SLURM=1` a last CPU job does once every other job has ended. Like `outputs/`, `results/` is not committed:
rebuild it after `make turing-pull` (which does so).

```
results/README.md              index of the reports, and what every CSV column means
results/compare/
  REPORT.md                    tables for reading: a section per kind of run, and the planned runs not finished
  runs.csv                     one row per run: kind, model, backbone, split, settings, host, timing
  training.csv                 per training run: best val loss and the val metrics at that step
  training_curves.csv          per training run and step: train/* and val/*
  context.csv                  per context run and length: ig_ratio, spearman, ... with 95% intervals
  context_summary.csv          per context run: the same averaged over lengths 0-10
  play.csv                     per play run, method and question: countries left, identified, ... with intervals
  costs.csv                    per play run and method: seconds per game, setup
```

Every number comes from `experiments/results.py`, which the presentation notebook uses too, so they agree. It
recomputes from each run's `results.jsonl`, with 95% percentile-bootstrap intervals over trials (2000 resamples,
seeded). The CSVs are long (one row per run and step) and join to `runs.csv` on `run`. A step that ran more than
once (a sweep) gets a ranked table in the report instead of rows in the main context tables.

## Split

`split/by_group.yaml` holds out questions: every model knows all 195 countries, and the test is questions it
never trained on. It keeps each feature group in one split (all `population_*` thresholds together), except groups
over 40 questions (`land_border`), which are split by question. `split/by_country.yaml` holds out countries instead,
as Wang et al. hold out entities.

`split/both.yaml` holds out both at once (each 70 / 15 / 15). Training sees only training countries x training
questions, and one trained model is scored in three settings, picked in play and context with `eval_countries` and
`eval_questions` (both default to `eval_split`):

|  | training questions | held-out questions |
|---|---|---|
| **training countries** | (training data) | **A**: new questions about known countries (`eval_countries=train eval_questions=test`) |
| **held-out countries** | **B**: new countries, known questions (`eval_countries=test eval_questions=train`) | **C**: both new (`eval_countries=test eval_questions=test`) |

Every game still uses all 195 countries as the hypothesis space; a setting only decides which countries can be
hidden and which questions are asked and used as targets. Training validates on each setting's val block (A-val,
B-val, C-val; `bank.eval_blocks`), logs `val/loss_A` etc. and their mean `val/loss`, and keeps a checkpoint per
setting (`best_A`, `best_B`, `best_C`) next to `best`, each with every val example's loss (`val_losses.json`).
Play and context pick one with `elicitor.checkpoint=best_A`.

The settings offer different numbers of questions (B asks from the ~450 training questions, A and C from ~100
held-out ones). `max_questions` (play and context, default no limit) samples at most that many of the hidden
country's known questions per trial, so `max_questions=100` gives every setting about the same choice and keeps
the target rule's cost (it scores every candidate against every target) the same across settings.

```python
bank = CountryBank.load()
split = bank.split(unit="group", seed=0, split_groups_over=40)   # {"train": [...], "val": [...], "test": [...]}
bank.answers[:, split["test"]]                                   # [195, ~100]: 1 yes, 0 no, NaN unknown
```

## Our models

| | Prompt | Head | Trained on |
|---|---|---|---|
| explicit | `Country: Japan / Question: ... / Answer:` | `yes_prob` | each known (country, train question) cell |
| implicit | the history's Q/A pairs, then the candidate | `yes_prob` or `regression` | `HistorySampler` examples (`experiments/histories.py`) |
| sequence | same as implicit (`task.prompt=sequence`: the transcript format below) | `yes_prob` | the hidden country's actual answer, after a random history |
| sequence_full | transcript: `Q: ... / A: Yes` lines, the candidate as the last `Q:` with `A:` open | `yes_prob` | whole transcripts of a training country's answers, a loss on every answer |
| implicit_full | transcript, as sequence_full | `yes_prob` | whole transcripts, the exact soft P\*(yes \| answers before, question) at every answer |

- `yes_prob` reads the Yes/No logits: P(yes) = sigmoid(logit Yes − logit No). For the implicit model it learns
  P\*(yes | history, question), and IG = H_b(P(yes)), which is exact for 0/1 answers (Eq. 8).
- `regression` is a linear layer on the last hidden state, IG = ln2 · sigmoid(·), trained with MSE (Eq. 9). It
  can't predict target answers.
- The explicit model predicts the 195 × question matrix once at eval (cached in its checkpoint folder), then
  does exact Bayes.
- The sequence model is the paper's approach in our setting: it learns P(answer | history, question) from
  transcripts, and its elicitor (`elicitors/sequence.py`) scores a candidate by how much its simulated answers
  reduce the entropy of the target predictions. That costs n_targets + n_candidates · (1 + 2 · n_targets)
  forward passes per question asked, about 1,000 on the test split, against about 100 for the implicit model.
- `sequence_full` trains the same model as Wang et al. meta-train theirs: one example is a training country's
  answers to up to 64 shuffled known questions (`TranscriptSampler`), cut to `backbone.max_length` tokens, and
  one pass scores every answer given the ones before it (about 40 per transcript, against 1 for `sequence`).
  A prompt is the start of a transcript, so inference sees the training format; elicitors read the format from
  the run's `task.prompt`. Validation is the `sequence` task's single-answer examples, so val metrics compare.
- `implicit_full` is the implicit model trained the same way, on soft labels: one pass teaches every history
  length of the transcript.
- Every model predicts P(yes), so each can choose questions by either rule: country IG (`elicitor=explicit`,
  `elicitor=implicit`) or the target-directed rule (`elicitor=explicit_target`, `elicitor=sequence`). The
  implicit and sequence elicitors take either kind of trained run.
- Backbones: `gpt2` (smoke tests), `llama1b` (iteration), `llama8b` (the baseline's LoRA settings).

Training examples are generated with exact targets, so there is no dataset file. To freeze a sample:
`make sample-examples` writes `explicit_train.jsonl` and `implicit_train.jsonl` to `data/processed_data/countries/elicit/`:

```json
{"country": 98, "history": [[340, 0], [556, 0], [71, 1], [266, 1], [132, 0], [214, 0]], "question": 195, "p_yes": 0.107, "info_gain": 0.340}
```

## The countries game

Each trial hides one country, draws 5 target questions from the test split, and offers the rest as candidates.
Methods choose the next question: `random`, `model_ig` (the elicitor's estimate), `oracle_ig` (exact, from the
dataset).

```
python -m experiments.play elicitor=oracle n_trials=30          (row for 8 questions asked)
   method  n_selected  n_consistent  identified  oracle_ig  true_rank  top1  accuracy
   random           8        29.967         0.1      0.178     15.483   0.1      0.92
oracle_ig           8         1.000         1.0      0.000      1.000   1.0      1.00
```

`n_consistent`: countries matching every answer. `oracle_ig`: true IG of the chosen question (selection
quality, independent of the model's beliefs). `true_rank`, `top1`: the hidden country under the elicitor's
posterior. `accuracy`, `nll`, `brier`, `ece2`: target predictions, defined in `reproduce/scripts/metrics.py`.

To add an elicitor, subclass `Elicitor` (`experiments/elicitors/base.py`) and add `conf/elicitor/<name>.yaml`
with its `_target_`. Implement `scores` (the IG estimate behind `model_ig`; it also receives the trial's
targets, for elicitors that aim at them). Set `predicts_answers` and
implement `p_yes` to get the target metrics. Set `has_posterior` and implement `log_posterior` to get
`true_rank` and `top1`. The game skips the metrics an elicitor doesn't declare.

To add a method, write a function that takes a `SelectionState` and returns a question id (the
`QuestionSelector` protocol in `experiments/play.py`), and register it in `METHODS`.

## Context length

In the game, the questions already asked are the method's own choices, so the number asked and how well they
were chosen move together. `experiments.context` separates them: each trial builds one context of answered
questions (`context_policy: random`, or `oracle` for greedy exact-IG choices), and at each length in
`context_lengths` the elicitor scores every remaining candidate. The same seed gives every elicitor the same
trials and contexts, so the `context_*` runs of one experiment compare row by row.

```
python -m experiments.context elicitor=implicit elicitor.run_dir=outputs/compare/train_implicit
```

`metrics.csv` has one row per `n_context`. Against the exact IG of the remaining candidates: `ig_ratio`, the
share of the best question's IG the elicitor's choice gets, pooled over trials (summed chosen IG over summed best
IG; `random_ratio`: a random choice's); `regret`, best
minus chosen IG in nats; `top1`, how often it picks a best question (both left out once one country remains and no question gains); `spearman`, the rank correlation of its
scores with the exact IG. `accuracy`, `nll`, `brier` score its target predictions given the context. The implicit
and sequence models trained on histories of up to 10 questions, so longer contexts test extrapolation.

## Tuning

`conf/experiment/tune.yaml` trains each model on llama1b over a learning rate x label smoothing grid, and scores
every trained model with a context run on the **val** split, so test stays untouched. Explicit also sweeps `eps`,
the smoothing of its predictions inside the posterior, which needs no retraining. `make report EXP=tune` ranks the
runs of each swept step by mean `ig_ratio` over context lengths 0-10, in `results/tune/REPORT.md` (every value in
`results/tune/context_summary.csv`).

Label smoothing (`task.label_smoothing`) changes the training targets only: val loss is always against the true
answers, so it compares across smoothing values and picks the `best` checkpoint the same way. `history.max_len` is
not tuned: it decides which histories implicit and sequence learn from, so it is set to 15 to cover every context
length scored.

For the final comparison, `final_tune_1b.yaml` tunes each model in its final format on split `both`. Label
smoothing is a **variant**, not a setting to select: it raises val loss against the true answers by construction,
so each smoothing value is reported on its own and compared in the game (`final_tune_1b_smoothing.yaml` showed it
helps explicit choose questions in settings A and C and hurts in B). Within a variant, the learning rate and
checkpoint are selected **per setting by val loss**, not by a game metric: each setting (A, B, C) picks its config and checkpoint on its
own val block. The shared config has the lowest val loss averaged over the settings; a setting uses another config
only if it is better there by more than noise (the 95% paired bootstrap interval of the difference in val loss over
the setting's val examples excludes 0). `make report` writes the choice to `selection.csv` and to the report's
"Model selection per setting" section (`results.select_per_setting`).

`final_1b.yaml` is the final comparison on llama1b (generated from `results/final_tune_1b/selection.csv`): each model
x smoothing variant x setting, from the setting's checkpoint, by play under both selection rules (country IG and
target-directed) and by context under the country-IG rule (in context every model gets the same random histories, so
its target predictions don't depend on the rule), all with `max_questions=100`. Seed 0 reuses the tune's models;
seeds 1 and 2 retrain on their own split seed. `final_8b.yaml` does the same on llama8b with seed 0 only.

## The trial-based eval (Wang et al.'s setup)

This is kept apart from our experiments, in `experiments/paper/`, `conf/paper/` and `conf/experiment/paper/`: it
runs Wang et al.'s trained models in their own protocol, while our experiments train and score our models.

`experiments/paper/run.py` hides an entity, draws 5 target and 20 candidate questions from its own questions, and
lets each method ask questions one at a time, scoring the target predictions after each. It runs any
`conf/paper/model/` on any `conf/paper/dataset/`, using the environment and scoring code in `reproduce/src/` unchanged.

- Models: `gpt2` (testing), `base`, `metatrained`, `ict` (Llama-3.1-8B, adapters on Turing).
- Methods: `random`, `info_gain`, `mcts` (language models only), `similarity`. Each is a `PaperSelector` in
  `experiments/paper/selectors.py`, registered in `SELECTORS`.
- `proportion=0.5` / `0.3` keeps only medium / hard trials. On countries these are rare (0.8% and 0.015% of
  draws), so sampling them is slow.
- Countries are exported as Q/A text by `experiments/paper/countries.py` (`make data`), with real question ids
  (`env.QidEnv`), since unknown answers are left out. The baseline models were trained on
  No/Sometimes/Often/Yes, so on countries their probabilities are renormalised over Yes and No.
- An 8B model took about 20 s per trial in the replication, almost all of it in `info_gain`.
