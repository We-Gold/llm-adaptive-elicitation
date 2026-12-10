import argparse
import hashlib
import itertools
import json
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import InterpolationResolutionError

from experiments import decisions
from experiments.paths import ROOT
from experiments.tracking import git_commit

EXPERIMENTS = decisions.EXPERIMENTS
SLURM_DEFAULTS = ROOT / "conf" / "slurm.yaml"
PROGRAMS = {"train": "experiments.train", "play": "experiments.play", "context": "experiments.context",
            "eval": "experiments.paper.run"}
STEP_KEYS = ("run", "sweep", "slurm")   # step keys for the runner; the rest are Hydra settings
JOB_FILE = "slurm_job"   # in a run folder: the id of the Slurm job submitted for it
# Composed training configs, by their settings and the config files they were composed from (planning is mostly
# Hydra composition, so this makes `make jobs`, `make graph` and reports fast)
CONFIG_CACHE = ROOT / ".cache" / "configs.json"
# sbatch's error when the user's queue is full (a QOS limit on submitted jobs per user)
SUBMIT_LIMIT_ERROR = "QOSMaxSubmitJobPerUserLimit"


@dataclass
class Run:
    """One program run of a step: its folder, Hydra settings and the runs it waits for."""

    step: str
    program: str
    run_dir: Path      # relative to the repo root, so configs and logs stay valid on another machine
    settings: list[str]
    slurm: dict
    after: list["Run"] = field(default_factory=list)
    job_id: str | None = None
    point: str = ""    # its sweep point's folder name, empty without a sweep
    factors: dict = field(default_factory=dict)   # its values of the experiment's grid factors
    reused: bool = False                          # a finished run of an upstream experiment, not run again

    def command(self) -> list[str]:
        """Return the command that runs it, writing into its folder."""
        return [sys.executable, "-m", PROGRAMS[self.program], *self.settings, f"hydra.run.dir={self.run_dir}"]

    def is_done(self) -> bool:
        """Check whether an earlier attempt finished in its folder."""

        info = ROOT / self.run_dir / "run_info.json"

        return info.exists() and json.loads(info.read_text()).get("status") == "done"

    def queued_job(self, active_jobs: set[str]) -> str | None:
        """Return the Slurm job an earlier submission made for it, if that job is still pending or running."""

        path = ROOT / self.run_dir / JOB_FILE
        job_id = path.read_text().strip() if path.exists() else None

        return job_id if job_id in active_jobs else None

    def record_job(self) -> None:
        """Write its submitted job's id to its folder, so a later submission waits for it instead of submitting
        again."""

        (ROOT / self.run_dir).mkdir(parents=True, exist_ok=True)
        (ROOT / self.run_dir / JOB_FILE).write_text(f"{self.job_id}\n")


def active_jobs() -> set[str]:
    """Return the ids of this user's pending and running Slurm jobs."""

    result = subprocess.run(["squeue", "--me", "-h", "-o", "%i"], capture_output=True, text=True, check=True)

    return set(result.stdout.split())


def hydra_value(value) -> str:
    """Write a value as Hydra override syntax, quoting strings that Hydra would otherwise parse."""

    # Write null for a missing value
    if value is None:
        return "null"

    # Write booleans in lowercase, as Hydra reads them
    if isinstance(value, bool):
        return str(value).lower()

    # Write lists and tuples as Hydra lists, item by item
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(hydra_value(item) for item in value) + "]"

    text = str(value)

    return f"'{text}'" if any(char in text for char in " ,[]{}()='\":") else text


def hydra_settings(settings: dict, prefix="") -> list[str]:
    """Flatten nested settings into Hydra overrides: {optim: {lr: 1}} -> ["optim.lr=1"]."""

    overrides = []

    # Nest dict values under their key's prefix, and write the rest as overrides
    for key, value in settings.items():
        if isinstance(value, dict):
            overrides += hydra_settings(value, f"{prefix}{key}.")
        else:
            overrides.append(f"{prefix}{key}={hydra_value(value)}")

    return overrides


def sweep_points(sweep: dict) -> list[dict]:
    """Expand {key: [values]} into every combination, or [{}] without a sweep."""

    keys = list(sweep)

    return [dict(zip(keys, values)) for values in itertools.product(*(sweep[key] for key in keys))]


def point_name(point: dict) -> str:
    """Name a sweep point's folder, e.g. model-base_seed-0."""
    return "_".join(f"{key}-{value}" for key, value in point.items())


def plan(name: str, experiment: DictConfig, out_root=Path("outputs")) -> list[Run]:
    """Turn an experiment file into runs, in order, each knowing the runs it depends on."""

    # Read the experiment, with its Slurm resources over the defaults
    spec = OmegaConf.to_container(experiment, resolve=True)
    slurm = {**OmegaConf.to_container(OmegaConf.load(SLURM_DEFAULTS)), **(spec.get("slurm") or {})}

    # Plan experiments without steps from their train and evaluate grids
    if "steps" not in spec:
        return plan_grid(name, spec, out_root, slurm)

    return plan_steps(name, spec, out_root, slurm)


def plan_steps(name: str, spec: dict, out_root: Path, slurm: dict) -> list[Run]:
    """Turn an experiment in the older steps format (the paper's harness) into runs: each step once, or once per
    point of its sweep."""

    shared, runs = spec.get("shared") or {}, []

    # Plan each step's runs from its program and sweep
    for step, settings in spec["steps"].items():
        program = settings.get("run")

        # Reject a step whose program the runner doesn't know
        if program not in PROGRAMS:
            raise ValueError(f"step {step}: run must be one of {list(PROGRAMS)}, not {program!r}")

        # Combine the program's shared settings with the step's own, tagging every run with the experiment
        step_settings = {key: value for key, value in settings.items() if key not in STEP_KEYS}
        base = [*hydra_settings(shared.get(program) or {}), *hydra_settings(step_settings), f"experiment_name={name}"]

        # Add a run per sweep point, in its own folder
        for point in sweep_points(settings.get("sweep") or {}):
            folder = point_name(point)
            runs.append(Run(step, program, out_root / name / step / folder if folder else out_root / name / step,
                            base + hydra_settings(point), {**slurm, **(settings.get("slurm") or {})}, point=folder,
                            factors={"step": step, **point}))

    return runs


def expand(grid: dict, given: dict | None = None) -> tuple[list[dict], list[str]]:
    """Return every combination of a grid's factors, in order, and the factors that vary. A list varies, a scalar
    is fixed, and a mapping gives the list for each value of an earlier factor, or of a factor given (an evaluated
    model's, such as its approach), which the points don't include."""

    given = dict(given or {})
    points, varied = [given], []

    # Extend the points one factor at a time, noting the factors that vary
    for key, spec in grid.items():
        # Mark lists and mappings as varied factors
        if isinstance(spec, (list, dict)):
            varied.append(key)

        expanded = []

        # Add a point per value, looking up a mapping's values under this point's factors
        for point in points:
            values = spec

            # Look up the values under the earlier factor this mapping is keyed by
            if isinstance(spec, dict):
                by = next((factor for factor in point if point[factor] in spec), None)

                # Fail when no earlier factor keys the mapping
                if by is None:
                    raise ValueError(f"{key}: none of {list(spec)} is a value of an earlier factor")

                values = spec[point[by]]

            expanded += [{**point, key: value} for value in (values if isinstance(values, list) else [values])]

        points = expanded

    # Drop the given factors from the points
    return [{key: value for key, value in point.items() if key in grid} for point in points], varied


def folder(point: dict, varied: list[str]) -> Path:
    """Return a run's folder inside its kind, from its varied factors: names as they are, numbers after their
    factor (llama1b/implicit/lr0.0003/seed0)."""

    parts = [str(point[key]) if isinstance(point[key], str) else f"{decisions.short_name(key)}{point[key]}"
             for key in varied]

    return Path(*parts) if parts else Path(".")


def comparable(cfg: dict) -> str:
    """Return a training config as text to compare with others, without what names the run."""
    return json.dumps({key: value for key, value in cfg.items() if key not in ("experiment_name", "run_name")},
                      sort_keys=True)


def finished_training(experiments: list[str], out_root: Path) -> dict[str, Path]:
    """Return the finished training runs of these experiments, by their comparable config."""

    found = {}

    # Collect the finished training runs with a saved config under each experiment
    for experiment in experiments:
        for info in sorted((ROOT / out_root / experiment / "train").rglob("run_info.json")):
            if json.loads(info.read_text()).get("status") == "done" and (info.parent / "config.yaml").exists():
                cfg = OmegaConf.to_container(OmegaConf.load(info.parent / "config.yaml"))
                run_dir = info.parent
                found.setdefault(comparable(cfg), run_dir.relative_to(ROOT) if run_dir.is_relative_to(ROOT) else run_dir)

    return found


def composed_config(program: str, settings: list[str]) -> dict:
    """Compose and resolve a run's config as its program would, reading its decisions (so missing ones fail here),
    and return it."""
    with initialize_config_dir(config_dir=str(ROOT / "conf"), version_base=None):
        return OmegaConf.to_container(compose(program, overrides=list(settings)), resolve=True)


def training_config(settings: list[str]) -> dict:
    """Return the composed config of a training run with these settings."""
    return composed_config("train", settings)


def config_files_state() -> str:
    """Return a fingerprint of every file a training config is composed from: conf/ and the decisions it reads."""

    files = sorted({*(ROOT / "conf").rglob("*.yaml"), *decisions.EXPERIMENTS.rglob("*.yaml"),
                    *decisions.RESULTS.glob("*/decisions.yaml")})
    state = [(str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in files]

    return hashlib.sha1(json.dumps(state).encode()).hexdigest()


def cached_config(program: str, settings: list[str]) -> dict:
    """Return composed_config's result, caching it on disk until a config or decision file changes (which empties the
    cache)."""

    # Read the cache, empty if a config or decision file changed since it was written
    state, key = config_files_state(), json.dumps([program, list(settings)])
    cache_file = json.loads(CONFIG_CACHE.read_text()) if CONFIG_CACHE.exists() else {}
    configs = cache_file.get("configs", {}) if cache_file.get("state") == state else {}

    # Compose a config the cache lacks, and save it
    if key not in configs:
        configs[key] = composed_config(program, settings)
        CONFIG_CACHE.parent.mkdir(exist_ok=True)
        CONFIG_CACHE.write_text(json.dumps({"state": state, "configs": configs}))

    return configs[key]


def plan_grid(name: str, spec: dict, out_root=Path("outputs"), slurm: dict | None = None) -> list[Run]:
    """Turn an experiment's train and evaluate grids into runs, reusing identical upstream training runs."""

    slurm = slurm or {}
    evaluate = dict(spec.get("evaluate") or {})

    # Require experiments that decide values for others to evaluate on val
    if ("decide" in spec or "conclusion" in spec) and evaluate and evaluate.get("eval_split", "test") != "val":
        raise ValueError(f"{name} decides values for other experiments, so it must evaluate on val (eval_split: val)")

    # Find every experiment it depends on, directly or through others: where its models may come from
    depends_on = set(spec.get("depends_on") or [])

    # Add each dependency's own upstream experiments
    for dependency in list(depends_on):
        depends_on |= decisions.upstream(dependency)

    upstream = finished_training(sorted(depends_on), out_root)

    # Plan the training runs, or reuse the upstream runs they match
    train_points, train_varied = expand(spec["train"]) if spec.get("train") else ([], [])
    trained = []

    # Plan one training run per point, reusing a finished upstream run with the same config
    for point in train_points:
        settings = [*hydra_settings(point), f"experiment_name={name}"]
        run_dir = out_root / name / "train" / folder(point, train_varied)
        match = upstream.get(comparable(cached_config("train", settings)))
        trained.append(Run("train", "train", match or run_dir, settings, slurm, factors=point, reused=bool(match)))

    # List every model to evaluate: each trained model, and each reference per shared seed and split
    references, kinds = evaluate.pop("references", []), {kind: evaluate.pop(kind) for kind in ("play", "context")
                                                          if kind in evaluate}
    eval_varied = [key for key, value in evaluate.items() if isinstance(value, (list, dict))]
    shared_keys = [key for key in ("seed", "split") if key in (spec.get("train") or {})]
    models = [(model, model.factors, folder(model.factors, train_varied)) for model in trained]

    # Add each reference once per distinct seed and split of the training runs
    for reference in references:
        for shared in unique([{key: point[key] for key in shared_keys} for point in train_points]) or [{}]:
            models.append((None, {"approach": reference, **shared}, Path(reference) / folder(shared, shared_keys)))

    # Plan every evaluation of every model
    runs = list(trained)

    # Plan each model's evaluations, per kind and evaluate point
    for model, factors, model_folder in models:
        eval_points, _ = expand(evaluate, factors)   # a mapping may key the evaluation by the model's factors

        # Plan this model's runs of each evaluation kind
        for kind, kind_settings in kinds.items():
            kind_settings = dict(kind_settings or {})

            # Keep only the points with a program's own value of an evaluate factor
            only = {key: kind_settings.pop(key) for key in list(kind_settings) if key in evaluate}

            # Plan a run per evaluate point this kind keeps
            for point in eval_points:
                # Skip the points this kind leaves out
                if any(point[key] not in (value if isinstance(value, list) else [value]) for key, value in only.items()):
                    continue

                # Point the run at its model, give a reference no GPU, and wait for a model still to be trained
                settings = [*hydra_settings({**kind_settings, **point}),
                            *hydra_settings({key: factors[key] for key in shared_keys}), f"experiment_name={name}"]

                # Pass a trained model's folder; references have none
                if model is not None:
                    settings.append(f"model_run={model.run_dir}")

                resources = slurm if model is not None else {**slurm, "gpus": 0}
                runs.append(Run(kind, kind, out_root / name / kind / model_folder / folder(point, eval_varied),
                                settings, resources, [model] if model is not None and not model.reused else [],
                                factors={**factors, **point}))

    return runs


def training_runs(name: str) -> tuple[list[dict], list[str]]:
    """Return an experiment's training runs (its own and those it reuses), each {"factors", "info"} with info None
    until it finishes, and the factors its training varies: what its decision rules choose among."""

    spec = OmegaConf.to_container(decisions.load_experiment(name), resolve=True)
    _, varied = expand(spec.get("train") or {})
    trained = []

    # Keep the training runs, with their info once finished
    for run in plan(name, OmegaConf.create(spec)):
        if run.program == "train":
            info = json.loads((ROOT / run.run_dir / "run_info.json").read_text()) if run.is_done() else None
            trained.append({"factors": run.factors, "info": info})

    return trained, varied


def unique(items: list[dict]) -> list[dict]:
    """Return the distinct dicts, in their first order."""
    return [dict(item) for item in dict.fromkeys(tuple(item.items()) for item in items)]


@cache
def submitted_code() -> str:
    """Return the code version being submitted, as an export for tracking.git_commit on a compute node (which has
    no git): GIT_COMMIT=<commit>:dirty or clean."""

    git = git_commit()

    return f",GIT_COMMIT={git.commit}:{'dirty' if git.dirty else 'clean'}" if git.commit else ""


def sbatch(job_name: str, log: Path, resources: dict, command: list[str], waiting_on: list[str],
           dependency="afterok") -> list[str]:
    """Build an sbatch call running command (python ... without the interpreter) as a Slurm job, once the jobs
    waiting_on end (afterok: succeed; afterany: end either way)."""

    # Name the job, its log, its resources and its environment
    options = [f"--job-name={job_name}", f"--output={log}-%j.out", f"--chdir={ROOT}",
               f"--partition={resources['partition']}", f"--cpus-per-task={resources['cpus']}", f"--mem={resources['mem']}", f"--time={resources['time']}",
               f"--export=ALL,{resources['env']}{submitted_code()}"]

    # Charge the job to an account when one is set
    if resources.get("account"):
        options.append(f"--account={resources['account']}")

    # Request GPUs, of a constrained type when one is set
    if resources.get("gpus"):
        options.append(f"--gres=gpu:{resources['gpus']}")

        # Restrict the GPU type when one is set
        if resources.get("constraint"):
            options.append(f"--constraint={resources['constraint']}")

    # Wait for the jobs it depends on
    if waiting_on:
        options.append(f"--dependency={dependency}:{':'.join(waiting_on)}")

    # Run the program through uv, in the experiments dependency group
    command = ["uv", "run", "--group", "experiments", "python", *command]

    return ["sbatch", "--parsable", *options, "--wrap", shlex.join(command)]


def sbatch_command(run: Run, name: str) -> list[str]:
    """Build the sbatch call that runs it as a Slurm job, after the jobs it depends on succeed."""

    log = Path("logs") / name / run.run_dir.relative_to(Path("outputs") / name).as_posix().replace("/", "_")
    waiting_on = [dependency.job_id for dependency in run.after if dependency.job_id]

    return sbatch(f"{name}-{run.step}", log, run.slurm, run.command()[1:], waiting_on)


def report_command(runs: list[Run], name: str, slurm: bool) -> list[str]:
    """Build the command writing results/<name>/: as a small CPU job once every submitted job ends (so a report is
    written even if some fail), or to run here."""

    command = ["-m", "experiments.report", name]

    # Run the report here when nothing was submitted to Slurm
    if not slurm:
        return [sys.executable, *command]

    resources = {**runs[0].slurm, "gpus": 0, "cpus": 2, "mem": "8G", "time": "00:30:00"} if runs else {}
    waiting_on = [run.job_id for run in runs if run.job_id]

    return sbatch(f"{name}-report", Path("logs") / name / "report", resources, command, waiting_on, "afterany")


def main():
    """Run an experiment file's runs here, or submit them as Slurm jobs, then write its results report."""

    parser = argparse.ArgumentParser(description="Run an experiment file from conf/experiment/.")
    parser.add_argument("experiment", help="file name in conf/experiment/, without .yaml")
    parser.add_argument("--slurm", action="store_true", help="submit each run as a Slurm job instead")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args = parser.parse_args()

    # Read the experiment and plan its runs
    path = EXPERIMENTS / f"{args.experiment}.yaml"

    # Exit with the experiment names when the file doesn't exist
    if not path.exists():
        names = sorted(p.relative_to(EXPERIMENTS).with_suffix("").as_posix() for p in EXPERIMENTS.rglob("*.yaml"))
        sys.exit(f"no experiment {path.relative_to(ROOT)}; choose from {names}")

    try:
        runs = plan(args.experiment, OmegaConf.load(path))
    except (ValueError, InterpolationResolutionError) as error:
        sys.exit(f"can't plan {args.experiment}: {decisions.explain(error)}")

    # Make the log folder the Slurm jobs write to
    if args.slurm:
        (ROOT / "logs" / args.experiment).mkdir(parents=True, exist_ok=True)

    # Read the queue, to skip runs that an earlier attempt still has in it
    queue = active_jobs() if args.slurm and not args.dry_run else set()
    not_submitted = []

    # Handle each run in plan order, stopping at the queue limit
    for run in runs:
        label = run.run_dir

        # Skip runs reused from an upstream experiment
        if run.reused:
            print(f"reused: {label}")
            continue

        # Skip runs an earlier attempt finished
        if run.is_done():
            print(f"done already: {label}")
            continue

        # Skip runs whose earlier job is still queued, keeping its id for the runs that wait on it
        if run.queued_job(queue):
            run.job_id = run.queued_job(queue)
            print(f"queued already: {label} (job {run.job_id})")
            continue

        # Build the run's Slurm or local command
        command = sbatch_command(run, args.experiment) if args.slurm else run.command()

        # Print the command instead of running it on a dry run
        if args.dry_run:
            run.job_id = f"<{label}>"   # stands in for the job id, so dependencies show
            print(shlex.join(command))
            continue

        # Submit the run as a Slurm job, or run it here and wait
        if args.slurm:
            # Submit the job
            result = subprocess.run(command, capture_output=True, text=True)

            # Keep the rest of the runs for a later submission once the queue is full
            if SUBMIT_LIMIT_ERROR in result.stderr:
                not_submitted = runs[runs.index(run):]
                break

            # Fail on any other sbatch error
            if result.returncode != 0:
                raise RuntimeError(f"sbatch failed for {label}: {result.stderr.strip()}")

            # Record the job, so later runs and submissions wait for it
            run.job_id = result.stdout.strip()
            run.record_job()
            print(f"submitted {label} as job {run.job_id}")
        else:
            print(f"\n=== {label}", flush=True)
            subprocess.run(command, check=True, cwd=ROOT)

    # Stop before the report when some runs weren't submitted
    if not_submitted:
        print(f"\nSlurm's per-user queue limit reached: {len(not_submitted)} runs not submitted yet. Submit again "
              f"once jobs finish (`make experiment EXP={args.experiment} SLURM=1`): finished and queued runs are "
              "skipped, and new runs wait for the queued ones they depend on.")
        return

    # Write the results report: here, or as a job after the submitted ones (here if none were needed)
    submitted = args.slurm and any(run.job_id for run in runs)
    report = report_command(runs, args.experiment, submitted)

    # Print the report command on a dry run, submit it after the jobs, or run it here after reindexing
    if args.dry_run:
        print(shlex.join(report))
    elif submitted:
        job_id = subprocess.run(report, check=True, capture_output=True, text=True).stdout.strip()
        print(f"submitted the report (results/{args.experiment}/) as job {job_id}")
        print(f"\nlogs in logs/{args.experiment}/; `make jobs` shows progress, `scancel <job>` cancels one")
    else:
        subprocess.run([sys.executable, "-m", "experiments.index"], cwd=ROOT)
        subprocess.run(report, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
