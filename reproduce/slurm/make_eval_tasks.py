"""Write slurm/eval_tasks.txt. 10,000 EIG trials = 5 seeds of 2,000, and 300 MCTS trials = 3 seeds of 100, to fit the 1-day limit."""
CKPT = "ckpts/twentyq_noobj/entities/Llama-3.1-8B"
MODELS = {"ours": f"--model_path={CKPT} --peft", "ict": f"--model_path={CKPT}-ict --peft",
          "base": "--model_path=meta-llama/Llama-3.1-8B"}
PROPORTIONS = {"all": "", "medium": "--proportion=0.5", "hard": "--proportion=0.3"}


def line(model, name, methods, trial_length, proportion, seed, trials):
    args = f"{MODELS[model]} --sampling_list {methods} --trial_length={trial_length} {PROPORTIONS[proportion]} --n_epochs={trials} --seed={seed}"
    return f"{model}/{name}_{proportion}/seed{seed} {' '.join(args.split())}"


lines = []
for seed in range(5):
    lines.append(line("ours", "t9", "random info_gain", 9, "all", seed, 2000))
    lines += [line("ours", "t5", "random info_gain", 5, p, seed, 2000) for p in ("medium", "hard")]
    lines.append(line("base", "t5", "random", 5, "all", seed, 2000))
    lines.append(line("ict", "t5", "similarity", 5, "all", seed, 2000))
    for model in ("base", "ict"):
        lines += [line(model, "t4", "random info_gain", 4, p, seed, 2000) for p in PROPORTIONS]
# seeds 100+ so these trials don't repeat the entities above; random and EIG are included so the comparison is paired
lines += [line("ours", "mcts", "random info_gain mcts", 5, p, 100 + seed, 100) for seed in range(3) for p in PROPORTIONS]

with open("slurm/eval_tasks.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print(len(lines), "tasks")
