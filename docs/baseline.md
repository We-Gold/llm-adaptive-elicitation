# Baseline reproduction

`reproduce/` is the code of Wang et al. (2025), with our fixes for running it on Turing. The
[replication report](../reproduce/replication/REPORT.md) compares our results with theirs.

## Twenty Questions

On Turing, from `reproduce/`:

```bash
bash slurm/setup.sh              # environment, data and models, on the login node
bash slurm/submit.sh             # train the meta-trained and ICT models, then evaluate all three
```

To rebuild the report's tables and figures from the eval outputs in `reproduce/results/`:

```bash
python scripts/compare_paper.py results --out replication
python scripts/plot_replication.py replication
```

## Their models on countries

`experiments/paper/` runs their trained models in their own protocol: each trial hides an entity, draws 5 target and
20 candidate questions, and scores the target predictions after each question asked.

```bash
make data                        # export countries as Q/A text
uv run --group experiments python -m experiments.paper.run model=metatrained dataset=countries n_trials=500
make experiment EXP=paper/countries_transfer
```

| Option | Values |
|---|---|
| `model` | `gpt2` (testing), `base`, `metatrained`, `ict` (`conf/paper/model/`) |
| `dataset` | `countries`, `countries_split`, `twentyq_noobj` (`conf/paper/dataset/`) |
| `methods` | `random`, `info_gain`, `mcts`, `similarity` (`experiments/paper/selectors.py`) |
| `proportion` | `0.5` or `0.3` keeps only medium or hard trials |

The `paper/` experiment files use an older format of steps:

```yaml
shared:
  eval: {dataset: countries}
steps:
  eval: {run: eval, sweep: {model: [base, metatrained], seed: [0, 1]}}
```
