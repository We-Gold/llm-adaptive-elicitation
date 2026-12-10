# Choosing questions with fine-tuned LLMs: results

{{built}}

## Research questions

A hidden country, yes/no questions: a model asks questions to narrow down the country, then predicts the answers
to 5 held-out *target* questions. We fine-tune Llama models in three ways and ask:

1. **Which approach chooses the most informative questions:** ours (explicit, implicit) or Wang et al.'s?
2. **At what cost?**
3. **Does it hold at scale?** Llama-3.2-1B against Llama-3.1-8B.
4. **Does Wang et al.'s target-directed rule help,** on any model?

| Model | Learns | Chooses the question that |
| --- | --- | --- |
| Explicit (ours) | P(yes \| country, question), then exact Bayes over its predicted country × question table | tells most about the country |
| Implicit (ours) | P(yes \| answered questions, question): the exact probability over the training countries; never sees the country | tells most about the country |
| Wang et al. | the same as implicit, but from each country's actual 0/1 answers (their meta-training) | most reduces uncertainty about the 5 targets (their rule) |
| Sequence | Wang et al.'s training | tells most about the country: a check of whether implicit's exact labels matter |
| Exact | no model: exact Bayes over the dataset (the best possible) | tells most about the country |

Every result is on the test split, in two settings: **new questions** (never seen in training) and **new
countries** (never seen in training). 195 countries; 100 games per run.

## Experiments

Each experiment answers one question and fixes something the next ones use.

```
training_format ──> tune_lr ──> label_smoothing ──> main ──> rule
   (format)          (lr)        (smoothing)       (RQ 1–3)  (RQ 4)
```

| Experiment | Question | Answer |
| --- | --- | --- |
| [training_format](experiments/training_format/REPORT.md) | Do implicit and sequence learn better from whole transcripts than single answers? | Yes: transcripts for both. |
| [tune_lr](experiments/tune_lr/REPORT.md) | Which learning rate for each approach and size? | The lowest validation loss (table below). |
| [label_smoothing](experiments/label_smoothing/REPORT.md) | Does label smoothing help the models choose? | Only explicit: 0.1 for explicit, none for the others. |
| [main](experiments/main/REPORT.md) | Which model chooses best, at what cost, at which size? | Explicit and implicit choose about equally well, and both beat Wang et al., which finds the country far less often. Explicit predicts the targets best and is cheapest with 195 countries; implicit becomes cheaper above about 2,400 (1B) to 3,600 (8B) countries. 8B beats 1B for every approach, most on new questions. |
| [rule](experiments/rule/REPORT.md) | Does the target-directed rule help any model? | For finding the country, no: it leaves 2–5× more countries. For predicting the targets, a little on new questions (+0.02–0.05 AUROC for sequence), not on new countries, and explicit with the country rule still does better. |

The first three are tuned on the validation split with Llama-3.2-1B (learning rate also with 8B). The settings
they chose:

{{table:setup}}

## Results

### 1. Question quality given the same answered questions

All models see the same histories of answered questions; **IG ratio** is the information gain of the chosen
question over the best one's (1 is best), **Spearman** how well they rank all candidates. Mean over 0–10 answered
questions, mean over seeds (range). Wang et al.'s rule doesn't aim at this, so they appear only in the games.

{{table:context}}

{{figure:fig_ig_ratio}}

### 2. Full games: each model asks 10 questions

{{table:play}}

{{figure:fig_play}}

Predicting the 5 targets: about 86% of answers are no, so AUROC (0.5 is chance, 1 is perfect) shows more than
accuracy. Knowing the country doesn't make predictions perfect: explicit's table at the true country reaches
0.85–0.96 AUROC, so the limit is what the models know about the answers. Wang et al. uses the sequence model, so it
differs only in its own questions.

{{table:targets}}

See [example games](examples/games.md) for what the models ask.

### 3. Cost

Seconds per game (100 games, setup included; mean over both settings and seeds), and LLM forward passes per game.

{{table:cost}}

{{figure:fig_entity_scaling}}

### 4. Wang et al.'s target-directed rule

Every approach under both rules (Llama-3.2-1B, seed 0, new questions); sequence with the target rule is Wang et al.'s method.

{{table:rule}}

### Caveats

- 3 seeds per model; at 1B the seeds differ about as much as the approaches do.
- Target accuracy uses 5 targets × 100 games, so it is good to about ±0.03.
- Every setting was tuned on the validation split with seed-0 models.

## Files

| Path | What |
| --- | --- |
| `README.md` | this summary |
| `examples/games.md` | example games: each model's questions, answers and target predictions |
| `figures/` | every figure and table as PNG and SVG, per setting (`*_new_questions`, `*_new_countries`); `notebook.html` shows them all |
| `experiments/<name>/` | each experiment's full report (`REPORT.md`), its tables as CSVs, and its definition (`experiment.yaml`); `experiments/README.md` describes every CSV column |
| `raw/<name>/` | every run's raw output: `results.jsonl` (every step of every game or history), `metrics.csv`, `config.yaml` (its full settings), `run_info.json` (timing, costs, versions). `experiments/<name>/runs.csv` lists each experiment's runs, including those it reuses from an earlier experiment |
| `data/` | the dataset: `questions.csv` and `answers.csv` (1 yes, 0 no, blank unknown) |
| `docs/` | detailed methods: the dataset, training, the evaluation and its metrics |
