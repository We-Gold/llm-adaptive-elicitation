# Direct Information Gain Estimation for Adaptive Elicitation with LLMs

**Weaver Goldman, Damian Jadczak, Omid Mahdavi, Elizabeth Mastrangelo** · CS/DS 541 Deep Learning Final Project, Worcester Polytechnic Institute (Fall 2026)

**📄 [Final Report (PDF)](docs/Final_report.pdf)** · **📊 [Final Presentation (PDF)](docs/final_presentation.pdf)**

In adaptive elicitation, a model asks questions to learn something hidden, choosing each question to maximize the information it gains. In Twenty Questions, for example, the guesser asks yes/no questions to identify an entity in as few questions as possible.

We play this game with a fixed set of entities, the 195 countries, which an LLM already knows from pre-training.
We fine-tune Llama-3.2-1B and Llama-3.1-8B to estimate the information gain of each candidate question in two ways:

- **Explicit:** the model predicts each country's answer to a question, and the information gain follows from a posterior over countries.
- **Implicit:** the model reads the answers so far and predicts how a question splits the remaining countries, with one prediction per candidate question.

We compare both against the meta-trained model and target rule of Wang et al. (2025).

### Key Findings
After 10 questions with Llama-3.1-8B, our explicit and implicit models narrow it down to 1.6-2.4 countries versus 10.3 countries for Wang et al. Our explicit and implicit models correctly identify the hidden country in 38-64% of games, versus 10% for Wang et al. Per selected question, explicit is about 60-65 times faster than Wang et al. and implicit about 8-9 times faster.

![Countries remaining vs. questions asked for each method (new questions setting)](figures/src/fig-play-new-questions/figure.svg)

### Evaluation setup

We hold out part of the data during training and test the models in two ways:

- **New questions:** the hidden country was seen during training, but the questions are new. This is our main setting: the set of countries is fixed and known, and the model must work out how an unfamiliar question splits them.
- **New countries:** the questions were seen during training, but the hidden country is new. This is the setting Wang et al. (2025) uses.

We split countries and questions 70/15/15 into train, validation and test sets, keeping related questions (for example, all population thresholds) in the same set so they can't leak across sets. The test split has 30 countries and about 100 questions. In both settings, every game still considers all 195 countries as possible answers.

### Results

After 10 questions (100 games per setting, mean over 3 seeds):

| Model | Countries left (new questions) | Countries left (new countries) | Identified (new questions) | Identified (new countries) | Seconds per question |
|---------------|-----|-----|-----|-----|-----|
| Explicit (8B) | 2.4 | 1.7 | 45% | 64% | 0.11 |
| Implicit (8B) | 2.6 | 1.6 | 38% | 55% | 0.90 |
| Wang et al. (8B) | 14.3 | 10.3 | 10% | 10% | 7.2 |
| Random questions | 27.0 | 27.4 | 6% | 6% | – |
| Exact (best possible) | 1.0 | 1.0 | 99% | 100% | – |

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


## Acknowledgments

Experiments were run on WPI's Turing high-performance computing cluster. We thank Wang et al. (2025) for releasing the code we used to reproduce their baseline.
