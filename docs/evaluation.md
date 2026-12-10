# Evaluation

The `main` experiment trains every approach on both backbones with three seeds, and evaluates them on test in
both settings:

```bash
make experiment EXP=main SLURM=1
make report EXP=main             # results/main/REPORT.md and CSVs
```

Two programs evaluate a trained model: `experiments.context` for choosing questions, and `experiments.play` for
full games. Both read the model's config from its run folder.

## Choosing questions

Every model is given the same histories of answered questions and scores every remaining candidate question
against the exact information gain from the dataset.

```bash
uv run --group experiments python -m experiments.context \
    model_run=outputs/main/train/llama1b/implicit/seed0 setting=new_questions
```

`metrics.csv` has one row per number of answered questions (`context_lengths`, 0 to 15):

| Column | Meaning |
|---|---|
| `ig_ratio` | information gain of the chosen question divided by that of the best question |
| `spearman` | rank correlation between the model's scores and the exact information gain |
| `regret` | best minus chosen information gain, in nats |
| `top1` | how often the model picks a best question |
| `accuracy`, `nll`, `brier` | the model's predictions for the target questions |

The same seed gives every model the same trials and histories, so runs compare row by row.

## Full games

Each trial hides a country, draws 5 target questions, and offers up to 100 of the rest as candidates. A chooser
asks 10 questions and receives the country's true answers.

```bash
uv run --group experiments python -m experiments.play \
    model_run=outputs/main/train/llama1b/implicit/seed0 setting=new_questions
```

| Chooser | Picks |
|---|---|
| `model` | the model's highest-scoring question under its rule |
| `random` | a random question |
| `exact` | the question with the highest exact information gain |

`metrics.csv` has one row per chooser and number of questions asked:

| Column | Meaning |
|---|---|
| `n_consistent` | countries consistent with every answer |
| `identified` | share of games with exactly one country left |
| `exact_ig` | exact information gain of the chosen question |
| `true_rank`, `top1` | the hidden country under the model's posterior |
| `accuracy`, `nll`, `brier`, `ece2` | the model's predictions for the target questions |

## Selection rules

| Rule | Asks the question that |
|---|---|
| `country_ig` | gives the most information about the country |
| `target_ig` | most reduces the entropy of the target predictions (Wang et al.) |

`main` runs the sequence model under both rules. Sequence with `target_ig` is Wang et al.'s full method.

## Cost

Every play run records forward passes and seconds per selected question (`select_passes`, `select_s` in
`metrics.csv`), and its setup cost under `costs` in `run_info.json`. `make report` collects them in `costs.csv`.
The explicit model predicts every country and question once before play, and caches them in its checkpoint folder. The implicit and
sequence models need one forward pass per candidate under `country_ig`, and about 1,000 per question under
`target_ig`.

```bash
uv run marimo run notebooks/inference_time_scaling.py    # project the cost to more countries
```

## A new elicitor

Subclass `Elicitor` (`experiments/elicitors/base.py`) and map its approach and rule in `build_elicitor`
(`experiments/elicitors/__init__.py`).

```python
class MyElicitor(Elicitor):
    predicts_answers = True                    # report target metrics
    has_posterior = False                      # no true_rank or top1

    def scores(self, history, candidates, targets): ...
    def p_yes(self, history, questions): ...
```
