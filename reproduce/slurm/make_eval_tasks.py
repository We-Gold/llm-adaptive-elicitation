from dataclasses import dataclass

CKPT = "ckpts/twentyq_noobj/entities/Llama-3.1-8B"
MODELS = {"ours": f"--model_path={CKPT} --peft", "ict": f"--model_path={CKPT}-ict --peft",
          "base": "--model_path=meta-llama/Llama-3.1-8B"}
PROPORTIONS = {"all": "", "medium": "--proportion=0.5", "hard": "--proportion=0.3"}
SEEDS = range(5)
MCTS_SEEDS = range(3)
MCTS_SEED_OFFSET = 100  # so MCTS trials don't repeat the entities of the other runs

# Trials per task, reduced to fit 2 A30s: Ours EIG 5,000 per subset, Fig 5 Base/ICT 2,000, MCTS 150
OURS_TRIALS = 1000
BASELINE_TRIALS = 2000
FIG5_TRIALS = 400
MCTS_TRIALS = 50


@dataclass
class EvalTask:
    """One run_eval.py job: which model, selection methods, trial length, target subset, seed and trial count."""

    model: str
    name: str  # run name prefix, e.g. "t9"
    methods: str  # space-separated --sampling_list
    trial_length: int
    proportion: str  # a key of PROPORTIONS
    seed: int
    trials: int

    def line(self) -> str:
        """Format the task as its results folder followed by the run_eval.py arguments."""
        args = (f"{MODELS[self.model]} --sampling_list {self.methods} --trial_length={self.trial_length} "
                f"{PROPORTIONS[self.proportion]} --n_epochs={self.trials} --seed={self.seed}")
        return f"{self.model}/{self.name}_{self.proportion}/seed{self.seed} {' '.join(args.split())}"


def build_tasks() -> dict[str, list[str]]:
    """Build the eval task lines for each model, one per run and seed."""
    tasks = {"base": [], "ict": [], "ours": []}
    for seed in SEEDS:
        # Run ours with EIG on all targets (long trials) and on the rarer subsets
        tasks["ours"].append(EvalTask("ours", "t9", "random info_gain", 9, "all", seed, OURS_TRIALS).line())
        tasks["ours"] += [EvalTask("ours", "t5", "random info_gain", 5, proportion, seed, OURS_TRIALS).line()
                          for proportion in ("medium", "hard")]

        # Run base and ICT for their Fig 2 baselines, then EIG against random on every subset (Fig 5)
        tasks["base"].append(EvalTask("base", "t5", "random", 5, "all", seed, BASELINE_TRIALS).line())
        tasks["ict"].append(EvalTask("ict", "t5", "similarity", 5, "all", seed, BASELINE_TRIALS).line())
        for model in ("base", "ict"):
            tasks[model] += [EvalTask(model, "t4", "random info_gain", 4, proportion, seed, FIG5_TRIALS).line()
                             for proportion in PROPORTIONS]

    # Run MCTS on fresh seeds, with random and EIG included so the comparison is paired
    tasks["ours"] += [EvalTask("ours", "mcts", "random info_gain mcts", 5, proportion, MCTS_SEED_OFFSET + seed,
                               MCTS_TRIALS).line()
                      for seed in MCTS_SEEDS for proportion in PROPORTIONS]
    return tasks


def main() -> None:
    """Write slurm/eval_tasks_{base,ict,ours}.txt, one task per line, for eval.sbatch."""
    for model, lines in build_tasks().items():
        with open(f"slurm/eval_tasks_{model}.txt", "w") as file:
            file.write("\n".join(lines) + "\n")
        print(model, len(lines), "tasks")


if __name__ == "__main__":
    main()
