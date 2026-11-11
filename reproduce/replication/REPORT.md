# Replication Report: Adaptive Elicitation

*November 9, 2026, Damian Jadczak*

We reproduced the main result of Wang et al. (ICML 2025) on Twenty Questions: the meta-trained Llama-3.1-8B
reaches 78.7% target accuracy after 4 questions, against about 79% in the paper. The effects of adaptive
selection point the same way as in the paper but are about half as large.

## Setup

We used the authors' code ([namkoong-lab/adaptive-elicitation](https://github.com/namkoong-lab/adaptive-elicitation),
commit 8bcda3b) with fixes to run it on WPI's Turing cluster. We only ran Twenty Questions (the version without
object-name questions), split by entity. Each trial draws one held-out object, 20 candidate questions and 5
target questions, and scores the target predictions after each question asked.

| | Paper | Ours |
| --- | --- | --- |
| Model | Llama-3.1-8B, LoRA r=8, α=24, fp16 | same |
| Training stop | "10,000 epochs", best validation loss | early stop after 20 evaluations without a new best: Ours at iteration 31,001 (val loss 0.472), ICT at 4,001 (0.724) |
| Learning rate | 1e-4 | 6e-4 peak with cosine decay (the code ignores the configured rate; kept as the authors ran it) |
| GPU | not stated | NVIDIA A30, 24 GB |
| Trials, Fig 2 | 10,000 per model | Ours 5,000; ICT and Base 10,000 (5 seeds each) |
| Trials, Fig 4 MCTS | not stated | 150 per subset (3 seeds) |
| Trials, Fig 5 | not stated | 2,000 per model and subset (5 seeds) |

± values below are the standard deviation across seeds. Paper values are read off its figures and are
approximate. Position 0 on the x-axis already has one random question in context, because the code asks one
before selection starts.

## Overall results (Fig 2 and 7)

The meta-trained model is within 0.5 points of the paper at every step. ICT is about 4 points low and Base
starts low but ends where the paper's does. The ordering Ours > ICT > Base holds throughout.

![Target accuracy vs questions asked, paper and replication](fig2.png)

The other two metrics agree. NLL is the negative log-likelihood of the true answer, which the paper labels
perplexity; Brier score is the squared error of the predicted probabilities. Both are shown at 0 and 4
questions, lower is better; the paper does not plot them for Base.

| Model | NLL, paper | NLL, ours | Brier, paper | Brier, ours |
| --- | --- | --- | --- | --- |
| Ours | 0.63 → 0.555 | 0.636 → 0.571 | 0.084 → 0.072 | 0.085 → 0.076 |
| ICT | 0.77 → 0.76 | 0.859 → 0.865 | 0.101 → 0.100 | 0.111 → 0.112 |
| Base | | 2.71 → 1.54 | | 0.203 → 0.138 |

## When adaptivity helps (Fig 4)

As in the paper, choosing questions by EIG helps most when the target answers are rare. On hard targets,
though, our gain is 12.6% against about 24% in the paper. Medium targets are those whose answers fewer than 50%
of objects give, hard fewer than 30%.

![Accuracy gain over random selection by target rarity, paper and replication](fig4.png)

Our MCTS runs have only 150 trials per subset, and their seed-to-seed spread is wider than the gap to EIG, so
this replication cannot say whether MCTS beats EIG.

## Training ablation (Fig 5)

Planning with EIG helps only the meta-trained model, and helps it more as targets get rarer, as in the paper.
The values below are target accuracy with EIG divided by accuracy with random selection, after 3 questions;
above 1 means planning helped.

| Model | Targets | Paper | Ours |
| --- | --- | --- | --- |
| Base | all | 0.98 | 0.977 ± 0.008 |
| Base | medium | 0.98 | 0.988 ± 0.004 |
| Base | hard | 0.87 | 1.022 ± 0.033 |
| ICT | all | 1.00 | 1.011 ± 0.009 |
| ICT | medium | 1.00 | 0.997 ± 0.015 |
| ICT | hard | 0.99 | 0.962 ± 0.043 |
| Ours | all | 1.02 | 1.014 ± 0.004 |
| Ours | medium | 1.08 | 1.059 ± 0.010 |
| Ours | hard | 1.24 | 1.133 ± 0.030 |

Two differences: the meta-trained model's gain on hard targets is about half the paper's, and Base does not
lose accuracy on hard targets (paper: -13%).

## Calibration (Fig 9)

Our model is close to calibrated but slightly overconfident, and the gap grows as EIG asks more questions.
ECE₂ is the expected calibration error with squared gaps (10 confidence bins); lower is better.

| Questions asked | Paper ECE₂ | Our ECE₂ | Our confidence | Our accuracy |
| --- | --- | --- | --- | --- |
| 1 | 0.0048 | 0.016 | 0.781 | 0.773 |
| 4 | 0.0070 | 0.021 | 0.802 | 0.787 |
| 8 | 0.0071 | 0.026 | 0.814 | 0.794 |

On the same trials with random selection, ECE₂ stays near 0.01 at every step. So the extra miscalibration comes
with EIG's choices: the questions it picks raise confidence faster than accuracy.

## What did not reproduce

- **MCTS beating EIG.** The paper finds MCTS ahead of EIG on every subset; our MCTS is behind, but its
  seed-to-seed spread (±3 to ±11 points) is far wider than the gap. The authors' code also simulates one future
  per candidate and scores every candidate, where the paper describes N futures for the top K candidates.
- **The size of the adaptivity gains.** EIG's gain on hard targets is 12.6% here against about 24% in the paper.
  Likely causes: the higher learning rate and earlier stop, and fewer trials.
- **ICT's level.** ICT is about 3 points below the paper and slowly gets worse as questions are added. Its
  validation loss was best at iteration 4,001 and worsened after, and the paper does not give the number of
  in-context examples, so ours samples 1 to 19.
- **Base hurt by planning on hard targets.** The paper reports a 13% loss; we see none.
- **Calibration.** Our ECE₂ is 3 to 4 times the paper's (Calibration above).
- **The paper's own baseline number.** Table 3 reports 73.8% after 4 questions, Fig 2 about 79%. Ours (78.7%)
  matches Fig 2, so cite that one.

Not run: OpinionQA, EEDI, the question-split setting and the ablations in Tables 1–3.

## Reproducing this report

From `reproduce/`, with the eval outputs in `results/` (on Turing, not in git):

```bash
python scripts/compare_paper.py results --out replication   # the CSVs
python scripts/plot_replication.py replication              # fig2.png, fig4.png (needs matplotlib)
```
