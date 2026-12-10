# Training

Train one model:

```bash
uv run --group experiments python -m experiments.train approach=implicit backbone=llama1b
```

Any setting can be overridden, for a quick run:

```bash
uv run --group experiments python -m experiments.train approach=implicit backbone=gpt2 \
    approach.format=transcript approach.lr=1e-4 approach.label_smoothing=0 approach.max_steps=50
```

The run goes to `outputs/<date>/<time>_<run name>/`. In an experiment, training runs come from its `train:` grid
([Running experiments](experiments.md)).

| Config | Contents |
|---|---|
| `conf/train.yaml` | optimizer, batch size, early stopping |
| `conf/approach/` | `explicit`, `implicit`, `sequence`: format, learning rate, label smoothing, steps |
| `conf/backbone/` | `gpt2` (smoke tests), `llama1b`, `llama8b`, with their LoRA settings |
| `conf/split/` | which countries and questions are held out |

## Data split

`split/countries_and_questions.yaml` splits the countries and the question groups each 70/15/15 into train, val and
test. Training sees only training countries' answers to training questions. One model is then scored in two
settings:

```
                       training questions (~450)     held-out questions (~100)
                     +-----------------------------+-----------------------------+
training countries   |  training data              |  new_questions              |
(136)                +-----------------------------+-----------------------------+
held-out countries   |  new_countries              |  new_both (unused)          |
(30)                 +-----------------------------+-----------------------------+
```

```python
split = bank.split(unit="group", seed=0, split_groups_over=40)   # {"train": [...], "val": [...], "test": [...]}
bank.answers[:, split["test"]]
```

Related questions (all `population_*` thresholds) stay in one set. Groups over 40 questions (`land_border`) are split
by question. `seed` sets the split, the initialization and the trials together.

## Approaches

Every approach predicts P(yes) = sigmoid(logit Yes − logit No).

| Approach | Format | Prompt | Target |
|---|---|---|---|
| explicit | `cells` | `Country: Japan / Question: ... / Answer:` | the country's answer |
| implicit | `transcript` | `Q: ... / A: Yes` lines | the split P\* at every answer |
| sequence | `transcript` | the same | the country's answer at every answer |

- A transcript is one training country's answers to up to 64 shuffled questions, cut to 768 tokens (about 40
  answers). One forward pass predicts every answer from the ones before it.
- The `single` format trains on one sampled history and question per example (`HistorySampler`).
- Validation always uses single examples, so val metrics compare across formats.
- Training keeps a checkpoint per setting at its lowest val loss (`best_new_questions`, `best_new_countries`).

To freeze a sample of training examples for inspection:

```bash
make sample-examples             # data/processed_data/countries/elicit/*.jsonl
```

```json
{"country": 98, "history": [[340, 0], [556, 0], [71, 1]], "question": 195, "p_yes": 0.107, "info_gain": 0.340}
```

## Settings

| | Explicit | Implicit, sequence |
|---|---|---|
| Learning rate (1B) | 1e-4 | 3e-4 |
| Learning rate (8B) | 1e-4 | 1e-4 |
| Label smoothing | 0.1 | 0 |
| Maximum steps | 12,000 | 3,000 |

Both use LoRA r = 8, α = 24 on the query and value projections, AdamW, batch size 16, weight decay 0.1, 50 warmup
steps with cosine decay, and early stopping after 6 validations without improvement.

## Choosing the settings

Three experiments choose the settings on val with Llama-3.2-1B, in order. Each reads the choices of the ones
before it.

```bash
make experiment EXP=training_format    # transcripts or single examples, for implicit and sequence
make experiment EXP=tune_lr            # learning rate per approach and backbone, by val loss
make experiment EXP=label_smoothing    # ε ∈ {0, 0.1}, by the quality of the chosen questions
```

`tune_lr` also runs Llama-3.1-8B. The other two choices carry over to it.
