# Direct Information Gain Estimation for Adaptive Elicitation with LLMs

In adaptive elicitation, a model asks questions to learn something hidden, choosing each question to maximize
the information it gains. In Twenty Questions, for example, the guesser asks yes/no questions to identify an entity
in as few questions as possible.

We play this game with a fixed set of entities, the 195 countries, which an LLM already knows from pre-training.
We fine-tune Llama-3.2-1B and Llama-3.1-8B to estimate the information gain of each candidate question in two ways:

- **Explicit:** the model predicts each country's answer to a question, and the information gain follows from a
  posterior over countries.
- **Implicit:** the model reads the answers so far and predicts how a question splits the remaining countries,
  with one prediction per candidate question.

We compare both against the meta-trained model and target rule of Wang et al. (2025).

## Run Locally

You need to ensure you have `make` installed. Then after you clone you can run:

```bash
make setup
```

We recommend not running experiments locally unless you have many GPUs, so for things other than inspecting data and figures, we recommend using Turing, as seen below:

## Run on Turing

On the login node:

```bash
make setup data
make login-hf
make download-model HF_MODEL=meta-llama/Llama-3.2-1B
make download-model HF_MODEL=meta-llama/Llama-3.1-8B
make smoke SLURM=1
make experiment EXP=main SLURM=1
make jobs
```

On your own machine:

```bash
make turing-pull             # copy outputs/ back and rebuild results/
make bundle                  # zip the results
```

## Docs

| Doc | Relevant Paper Sections |
|---|---|
| [Dataset](docs/dataset.md) | 3.1 Dataset Design |
| [Training](docs/training.md) | 3.2 Training, C Training Details |
| [Evaluation](docs/evaluation.md) | 4 Experiment, 5 Results |
| [Baseline reproduction](docs/baseline.md) | B Baseline Reproduction |
| [Running experiments](docs/experiments.md) | Experiment files, Slurm, results, W&B, troubleshooting |
| [Figures](figures/README.md) | All figures and tables |
