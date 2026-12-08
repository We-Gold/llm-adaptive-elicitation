# Experiments

Four programs share one dataset (`experiments/bank.py`), one question split, and one run-folder layout:

| Program | In an experiment file | Config |
|---|---|---|
| `experiments.train` | `train:` grid | `conf/train.yaml` + `approach/`, `backbone/`, `split/` |
| `experiments.play` | `evaluate:` grid, `play:` | `conf/play.yaml` + `split/` |
| `experiments.context` | `evaluate:` grid, `context:` | `conf/context.yaml` + `split/` |
| `experiments.paper.run` | `run: eval` step | `conf/paper/eval.yaml` + `conf/paper/model/`, `conf/paper/dataset/` |

All of them include `conf/common/run.yaml` (seed, device, W&B, run folders). One `seed` sets the split, the
training initialization and the trials, so seed 1 also holds out different countries and questions.

## Questions and experiments

This section is the map of what we run and why. The sections after it describe how experiment files, the programs
and the results work.

### The questions

| experiment | question | depends on | evaluates on | decides |
|---|---|---|---|---|
| `training_format` | Do implicit and sequence learn better from full transcripts than from single answers? | – | val | `format` of implicit and sequence |
| `tune_lr` | Which learning rate for each approach and backbone? | `training_format` | val loss | `lr` per approach and backbone |
| `label_smoothing` | Does label smoothing help the models choose questions? | `tune_lr` | val | `label_smoothing` |
| `main` | Which approach elicits best, at what cost, and does it hold at scale? | `training_format`, `tune_lr`, `label_smoothing` | test | – |
| `rule` | Does Wang et al.'s target-directed rule beat country IG? | `main` | test | – |

```
training_format ─> tune_lr ─> label_smoothing ─> main ─> rule
```

An experiment that decides something evaluates only on val; only `main` and `rule` see test. An experiment uses
another's models or decisions only if it lists it under `depends_on`.

### What each experiment varies

| experiment | backbone | approaches | varied | seeds | settings | evaluations |
|---|---|---|---|---|---|---|
| `training_format` | llama1b | implicit, sequence | format {single, transcript} x lr {1e-4, 3e-4, 1e-3} | 0 | new_questions, new_countries | context |
| `tune_lr` | llama1b, llama8b | explicit, implicit, sequence | lr: llama1b {1e-4, 3e-4, 1e-3}, llama8b {3e-5, 1e-4, 3e-4} | 0 | (val loss, mean over settings) | – |
| `label_smoothing` | llama1b | explicit, implicit, sequence | label smoothing {0, 0.1} | 0 | new_questions, new_countries | context |
| `main` | llama1b, llama8b | explicit, implicit, sequence + exact | – | llama1b 0, 1, 2; llama8b 0 | new_questions, new_countries | play, context; choosers model, random, exact |
| `rule` | llama1b | explicit, implicit, sequence + exact | rule {country_ig, target_ig} | 0 | new_questions | play |

- In `training_format`, both formats get the same budget (3000 steps of 16 examples, early stopping) and each
  uses its own best lr by val loss. The formats are compared on val game metrics, not val loss, because their
  val examples differ. Labels seen are reported alongside.
- The 1B lr grid brackets the optimum found before (3e-4 for every approach). The 8B grid sits lower, because
  1e-4 won at the bottom of the earlier 8B grid.
- `tune_lr` reuses `training_format`'s llama1b runs of the chosen format instead of retraining them.

### Vocabulary

| term | values | meaning |
|---|---|---|
| approach | `explicit` | learns P(yes \| country, question) for every cell; chooses by exact Bayes over its table |
| | `implicit` | learns P*(yes \| answers so far, question), the exact posterior predictive |
| | `sequence` | learns the next answer given the answers so far (Wang et al.) |
| | `exact` | no model: exact Bayes over the dataset (the reference) |
| format | `single`, `transcript` | implicit and sequence: one answer per example, or every answer of a transcript in one pass |
| setting | `new_questions` | known countries, held-out questions (our premise: a fixed, known set of countries) |
| | `new_countries` | held-out countries, known questions (Wang et al.'s premise) |
| | `new_both` | both held out (defined, not in any experiment) |
| rule | `country_ig` | ask the question with the most information about which country it is |
| | `target_ig` | ask the question with the most information about the target answers (Wang et al.) |
| chooser | `model`, `random`, `exact` | in play, who picks the questions: the approach under its rule, random, or exact IG |

```
                          training questions (~453)        held-out questions (~98)
                        +--------------------------------+--------------------------------+
  training countries    |   training data                |  new_questions                 |
  (136)                 |                                |                                |
                        +--------------------------------+--------------------------------+
  held-out countries    |  new_countries                 |  new_both                      |
  (30 test)             |                                |                                |
                        +--------------------------------+--------------------------------+
```

### Where every fixed value comes from

**Decided by an experiment** (looked up by name, never copied):

| value | decided by | how |
|---|---|---|
| format of implicit and sequence | `training_format` | judgment, recorded with its reason |
| lr per approach and backbone | `tune_lr` | lowest val loss, mean over new_questions and new_countries |
| label smoothing | `label_smoothing` | judgment, recorded with its reason |
| checkpoint per setting | each training run | lowest val loss on that setting's val block |

Format and label smoothing are decided on llama1b and used for llama8b too. That's an assumption, made because 8B
runs cost about 10x more.

**From the paper** (Wang et al., ICML 2025):

| value | |
|---|---|
| 5 target questions per trial | their K = 5 |
| transcript order random | how they train |
| the target-directed rule | their selection rule |
| LoRA r = 8, alpha = 24, on q_proj and v_proj | their Llama-3.1-8B setup (`reproduce/scripts/finetune/model_args/`) |
| Llama-3.1-8B | their backbone |

**Design choices:**

| value | reason |
|---|---|
| one model scored in every setting (split `countries_and_questions`) | a difference between settings is then about the setting, not the training |
| countries and questions split 70 / 15 / 15 | enough val for decisions and test for results |
| question groups kept in one split, unless over 40 questions | related questions (all `population_*` thresholds) would leak across splits |
| every game uses all 195 countries as hypotheses | our premise: the set of countries is fixed and known |
| at most 100 questions per trial | every setting offers about the same choice (~98 held-out questions; new_countries would offer ~450) |
| 10 questions per game | exact IG identifies the country within 10 (1.0 left on average) |
| 100 trials per evaluation | 95% intervals of about ±0.04 on ig_ratio |
| context lengths 0–15 | covers the game's 10 questions and a little beyond |
| Llama-3.2-1B | cheap enough for 3 seeds and the supporting experiments |
| explicit: up to 12000 steps of 16 cells (~3 epochs); implicit, sequence: up to 3000 steps of 16 examples (histories or transcripts); early stopping after 6 evals without a better val loss | caps, with early stopping deciding; some new_countries best steps came near the cap in tuning |
| llama8b transcripts: batch 8 x 2 accumulation steps | memory; the same effective batch of 16 |
| weight decay 0.1, 50 warmup steps, cosine decay, gradient norm 1.0 | common defaults, not tuned |
| explicit's posterior uses its table as is (eps 0) | not tuned |
| single-answer histories: up to 15 answers, half random questions and half chosen by exact IG (temperature 0.05) | the game asks IG-chosen questions, so the model must see such histories; random ones keep it general. 15 covers the context lengths |
| implicit asks about any question, sequence only about known answers | implicit's target P\* exists for every question; sequence's target is the country's actual answer |
| transcripts of up to 64 answers, cut to 768 tokens | not tuned: the cut (for memory) leaves about 40 answers, well past the game's 10 questions |
| no label smoothing in `training_format` | it runs before `label_smoothing` decides, and 0 is the unsmoothed default |

### Metrics

- **Choosing (context):**
  - `ig_ratio`: the share of the best question's exact IG that the chosen question gets;
  - Spearman: rank agreement of the model's question scores with the exact IG.
- **Identifying (play):** countries still consistent after n questions, and how often exactly one is left.
- **Predicting:** target NLL and accuracy after n questions.
- **Cost:** training time, and seconds per question in play.

## Experiment files

`conf/experiment/<name>.yaml` is one experiment; `experiments/pipeline.py` runs it (`make experiment EXP=<name>`,
`SLURM=1` for Slurm jobs, `make plan EXP=<name>` to print the commands).

```yaml
question: Which approach elicits best, at what cost, and does it hold at scale?
depends_on: [training_format, tune_lr, label_smoothing]
train:
  backbone: [llama1b, llama8b]
  approach: [explicit, implicit, sequence]
  seed: {llama1b: [0, 1, 2], llama8b: [0]}
evaluate:
  references: [exact]
  eval_split: test
  setting: [new_questions, new_countries]
  rule: [country_ig]
  play: {choosers: [model, random, exact]}
  context: {}
```

| Key | Meaning |
|---|---|
| `question` | what the experiment answers; the report's heading |
| `depends_on` | the experiments whose decisions or models it uses |
| `train` | a grid of training settings: a list varies, a scalar is fixed, and a mapping gives the list for each value of an earlier factor (`seed` above). Keys are the training program's Hydra keys (`approach.lr`) |
| `evaluate` | every trained model, and each of `references`, evaluated in every combination of the lists (`setting`, `rule`), by each program listed (`play`, `context`, with their own settings). A mapping may be keyed by the model's factors (`rule: {sequence: [country_ig, target_ig], ...}`), and a program's setting that is also an `evaluate` factor keeps only those points (`context: {rule: country_ig}`) |
| `decide` | a rule choosing a value among the varied training runs, e.g. `{lr: lowest_val_loss}` |
| `conclusion` | a judgment, written by us after reading the results, with its `reason` |
| `slurm` | job resources for every run (defaults: `conf/slurm.yaml`) |

**Decisions.** A config reads a decided value by naming the experiment that decides it, e.g. in
`conf/approach/implicit.yaml`:

```yaml
lr: ${decision:tune_lr,${backbone.name},implicit,lr}
```

It comes from `tune_lr`'s `conclusion`, or else from `results/tune_lr/decisions.yaml`, which the report writes by
applying `tune_lr`'s `decide` rule to each group of runs once all of the group's runs are finished: llama1b's lrs
are decided while llama8b still trains, so `make report EXP=tune_lr` mid-way lets llama1b experiments start. A run may only read decisions of experiments its own experiment depends on, and an
experiment that decides something must evaluate on val. Every run records the decisions it read in
`run_info.json`, with where each was written. An experiment whose upstream decisions don't exist yet can't be planned,
and says which is missing. `make graph` lists every experiment after those it depends on, with its runs done, the
configs that read its decisions and what it has decided; `make resolve EXP=<name>` lists each of its training
runs' decided values and where each is written.
An experiment that runs before a decision exists sets the value itself (`training_format` sets
`approach.label_smoothing: 0.0`).

**Reuse.** A training run whose resolved config is identical to a finished training run of an experiment it depends
on (directly or through others) uses that model instead of training again; the report lists it under its own
experiment.

Runs go in `outputs/<name>/<kind>/<varied values>/`, e.g. `outputs/main/play/llama1b/implicit/seed0/new_questions/
country_ig`. A finished run is skipped and training with a checkpoint resumes, so rerunning an experiment after a
failure or a Slurm time limit picks up where it stopped. Delete a run's folder to run it again. `make test` plans
and composes every run of every experiment file (given stand-in upstream decisions), so a misspelled setting fails
there rather than in a job.

With `SLURM=1`, each submitted job's id is written to its run folder (`slurm_job`). `make jobs` shows, for each
experiment with queued jobs, its runs done, each running run's progress (from its `progress.json`) and the time the
queued runs need: a running run's at its measured rate, a pending run's the median duration of finished runs of
its kind (program, approach, format, backbone, rule, and steps or trials), and runs like no finished run are left
out and counted. The total is spread over the GPUs one user may hold at once, and excludes waiting behind other
users' jobs. Submitting again skips
finished runs and runs whose job is still queued, and new runs wait for queued ones they depend on. Slurm allows
100 queued jobs per user: at that limit the pipeline stops and says how many runs are left, and
`scripts/submit_loop.sh <name>` resubmits every 10 minutes until all are in (stop it with
`pkill -f "submit_loop.sh <name>"`).

| File | |
|---|---|
| `training_format`, `tune_lr`, `label_smoothing`, `main`, `rule` | the experiments above |
| `smoke` | every approach, format, setting and rule on gpt2, a few steps and trials (`make smoke`) |
| `paper/fig4`, `paper/fig5`, `paper/countries_transfer`, `paper/smoke` | Wang et al.'s setup, in the older steps format (`experiments/pipeline.py`) |

## Run folders

```
outputs/main/train/llama1b/explicit/seed0/
  config.yaml          the resolved config, written once; play and resume rebuild the run from it
  run_info.json        status, kind, decisions read, git commit (+ dirty), host, GPU, Slurm job, W&B link
  metrics.jsonl        training: train/* and val/* (per setting) by step
  progress.json        steps or trials done and in all, for `make jobs`
  checkpoints/last/    adapter, head.pt, state.pt (optimizer, scheduler, RNG, step)
  checkpoints/best_new_questions/   adapter and head at that setting's best val loss (one per setting, and best)
outputs/main/play/llama1b/explicit/seed0/new_questions/country_ig/
  metrics.csv          one row per chooser and number of questions asked
  results.jsonl        every step of every trial
```

`make runs` collects every folder under `outputs/` into `runs.csv`, with an `experiment` column; W&B groups
runs by experiment too. A program run outside an experiment writes to `outputs/<date>/<time>_<run name>/`.

## Results

`make report EXP=<name>` (several: `EXP=main,rule`; every experiment but smoke: `make report`) summarizes an
experiment's run folders into `results/<name>/`, for sharing. `make experiment` writes it at the end, and with
`SLURM=1` a last CPU job does once every other job has ended. Like `outputs/`, `results/` is not committed:
rebuild it after `make turing-pull` (which does so).

```
results/README.md              index of the reports, and what every CSV column means
results/main/
  REPORT.md                    tables for reading: a section per kind of run, and the planned runs not finished
  runs.csv                     one row per run: kind, model, backbone, split, settings, host, timing
  training.csv                 per training run: best val loss and the val metrics at that step
  training_curves.csv          per training run and step: train/* and val/*
  context.csv                  per context run and length: ig_ratio, spearman, ... with 95% intervals
  context_summary.csv          per context run: the same averaged over lengths 0-10
  play.csv                     per play run, chooser and question: countries left, identified, ... with intervals
  costs.csv                    per play run and chooser: seconds per game, setup
  decisions.yaml               what the experiment's `decide` rules chose (experiments that decide)
```

`REPORT.md` follows the experiment file: its question and the experiments it depends on, then a section per kind of
run (training, context, play, costs), each row named by the factors the experiment varies, and last what it
decided: its rules' results, its conclusion with the reason, or a note that a decision other configs read is still
to be concluded. Its runs are the planned ones, so trainings reused from upstream experiments are included. Random
and exact choosers' rows in play are shown once, as `(any)`, when every model's games give the same. A run records
its code version (`git_commit`, `git_dirty`); compute nodes have no git, so the pipeline passes it in `GIT_COMMIT`
when it submits the job.

Every number comes from `experiments/results.py`, which the presentation notebook uses too, so they agree. It
recomputes from each run's `results.jsonl`, with 95% percentile-bootstrap intervals over trials (2000 resamples,
seeded). The CSVs are long (one row per run and step) and join to `runs.csv` on `run`.

## Split

`split/countries_and_questions.yaml` holds out countries and question groups at once (each 70 / 15 / 15). Training
sees only training countries x training questions, and one trained model is scored in each setting
(`experiments/settings.py`), with `setting=` and `eval_split=` (val or test) in play and context. Question groups stay
in one split (all `population_*` thresholds together), except groups over 40 questions (`land_border`), which are
split by question. `split/by_group.yaml` and `split/by_country.yaml` hold out only questions or only countries.

Every game uses all 195 countries as the hypothesis space; a setting only decides which countries can be hidden and
which questions are asked and used as targets. Training validates on each setting in `val_settings`, logs
`val/loss_<setting>` and their mean `val/loss`, and keeps a checkpoint per setting (`best_<setting>`), with every val
example's loss (`val_losses.json`). Play and context load their setting's checkpoint.

`max_questions` (100) samples at most that many of the hidden country's known questions per trial, so every setting
offers about the same choice (new_countries would offer ~450, the others ~100).

```python
bank = CountryBank.load()
split = bank.split(unit="group", seed=0, split_groups_over=40)   # {"train": [...], "val": [...], "test": [...]}
bank.answers[:, split["test"]]                                   # [195, ~100]: 1 yes, 0 no, NaN unknown
```

## Our approaches

`conf/approach/<name>.yaml` holds what makes an approach: its training format, budget and the values decided for it.

| approach | format | prompt | trained on |
|---|---|---|---|
| explicit | `cells` | `Country: Japan / Question: ... / Answer:` | each known (training country, training question) cell, BCE |
| implicit | `single` | `Q: ... / A: Yes` lines, the question as the last `Q:` with `A:` open | one sampled history (`HistorySampler`) and the exact soft P\*(yes \| history, question) |
| implicit | `transcript` | the same | whole transcripts of a training country's answers, the exact P\* at every answer |
| sequence | `single` | the same | one sampled history and the country's actual 0/1 answer |
| sequence | `transcript` | the same | whole transcripts, the 0/1 answer at every answer (as Wang et al. meta-train) |

- The head reads the Yes/No logits: P(yes) = sigmoid(logit Yes − logit No). For implicit it learns P\*(yes |
  history, question), and IG = H_b(P(yes)), exact for 0/1 answers (Eq. 8).
- A transcript is a training country's answers to up to 64 shuffled known questions (`TranscriptSampler`), cut to
  `backbone.max_length` tokens; one pass scores every answer given the ones before it (about 40). Both formats use
  the same prompt, so a prompt is the start of a training transcript, and validation uses single-answer examples in
  both, so val metrics compare.
- Explicit predicts the 195 x question matrix once at eval (cached in its checkpoint folder), then does exact Bayes.
- Every approach predicts P(yes), so each chooses questions under either rule (`experiments/elicitors/__init__.py`):
  `country_ig` by information about the country, `target_ig` by the expected drop in the target predictions'
  entropy. For implicit and sequence, target_ig costs n_targets + n_candidates · (1 + 2 · n_targets) forward passes
  per question, about 1,000 with 100 questions, against about 100 for country_ig.
- `exact` is no model: exact Bayes over the dataset, the reference.
- Backbones: `gpt2` (smoke tests), `llama1b`, `llama8b` (the paper's LoRA settings). `micro_batch` in a backbone
  config splits a batch into smaller passes where it doesn't fit in memory, keeping the batch size.

Training examples are generated with exact targets, so there is no dataset file. To freeze a sample:
`make sample-examples` writes `explicit_train.jsonl` and `implicit_train.jsonl` to `data/processed_data/countries/elicit/`:

```json
{"country": 98, "history": [[340, 0], [556, 0], [71, 1], [266, 1], [132, 0], [214, 0]], "question": 195, "p_yes": 0.107, "info_gain": 0.340}
```

## The countries game

Each trial hides one of the setting's countries, draws 5 target questions from the trial's questions, and offers the
rest as candidates. Choosers pick the next question: `model` (the approach under its rule), `random`, `exact` (exact
information gain about the country).

```
python -m experiments.play n_trials=30          (the exact reference; row for 8 questions asked)
  chooser  n_selected  n_consistent  identified  exact_ig  true_rank  top1  accuracy
   random           8        29.967         0.1      0.178     15.483   0.1      0.92
    exact           8         1.000         1.0      0.000      1.000   1.0      1.00
```

`n_consistent`: countries matching every answer. `exact_ig`: true IG of the chosen question (selection
quality, independent of the model's beliefs; runs before December 2026 call it `oracle_ig`). `true_rank`, `top1`: the hidden country under the model's
posterior. `accuracy`, `nll`, `brier`, `ece2`: target predictions, defined in `reproduce/scripts/metrics.py`.

To add an elicitor, subclass `Elicitor` (`experiments/elicitors/base.py`) and map its (approach, rule) in
`build_elicitor`. Implement `scores` (the estimate behind the `model` chooser; it also receives the trial's targets,
for rules that aim at them). Set `predicts_answers` and implement `p_yes` to get the target metrics. Set
`has_posterior` and implement `log_posterior` to get `true_rank` and `top1`. The game skips the metrics an elicitor
doesn't declare.

## Context length

In the game, the questions already asked are the chooser's own picks, so the number asked and how well they
were chosen move together. `experiments.context` separates them: each trial builds one context of answered
questions (`context_policy: random`, or `exact` for greedy exact-IG choices), and at each length in
`context_lengths` the elicitor scores every remaining candidate. The same seed gives every elicitor the same
trials and contexts, so the `context_*` runs of one experiment compare row by row.

```
python -m experiments.context model_run=outputs/main/train/llama1b/implicit/seed0 setting=new_questions
```

`metrics.csv` has one row per `n_context`. Against the exact IG of the remaining candidates: `ig_ratio`, the
share of the best question's IG the elicitor's choice gets, pooled over trials (summed chosen IG over summed best
IG; `random_ratio`: a random choice's); `regret`, best
minus chosen IG in nats; `top1`, how often it picks a best question (both left out once one country remains and no question gains); `spearman`, the rank correlation of its
scores with the exact IG. `accuracy`, `nll`, `brier` score its target predictions given the context.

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
