"""Write slurm/eval_tasks_{base,ict,ours}.txt. Reduced to fit 2 A30s: Ours EIG 5,000 trials, Fig 5 Base/ICT 2,000, MCTS 150."""
CKPT = "ckpts/twentyq_noobj/entities/Llama-3.1-8B"
MODELS = {"ours": f"--model_path={CKPT} --peft", "ict": f"--model_path={CKPT}-ict --peft",
          "base": "--model_path=meta-llama/Llama-3.1-8B"}
PROPORTIONS = {"all": "", "medium": "--proportion=0.5", "hard": "--proportion=0.3"}
SEEDS = range(5)


def line(model, name, methods, trial_length, proportion, seed, trials):
    args = f"{MODELS[model]} --sampling_list {methods} --trial_length={trial_length} {PROPORTIONS[proportion]} --n_epochs={trials} --seed={seed}"
    return f"{model}/{name}_{proportion}/seed{seed} {' '.join(args.split())}"


tasks = {"base": [], "ict": [], "ours": []}
for seed in SEEDS:
    tasks["ours"].append(line("ours", "t9", "random info_gain", 9, "all", seed, 1000))
    tasks["ours"] += [line("ours", "t5", "random info_gain", 5, p, seed, 1000) for p in ("medium", "hard")]
    tasks["base"].append(line("base", "t5", "random", 5, "all", seed, 2000))
    tasks["ict"].append(line("ict", "t5", "similarity", 5, "all", seed, 2000))
    for model in ("base", "ict"):
        tasks[model] += [line(model, "t4", "random info_gain", 4, p, seed, 400) for p in PROPORTIONS]
# seeds 100+ so these trials don't repeat the entities above; random and EIG are included so the comparison is paired
tasks["ours"] += [line("ours", "mcts", "random info_gain mcts", 5, p, 100 + seed, 50) for seed in range(3) for p in PROPORTIONS]

for model, lines in tasks.items():
    with open(f"slurm/eval_tasks_{model}.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(model, len(lines), "tasks")
