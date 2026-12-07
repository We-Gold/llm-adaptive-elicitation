"""Run an experiment file from conf/experiment/: its steps in order here, or as dependent Slurm jobs.

    uv run --group experiments python -m experiments.pipeline compare [--slurm] [--dry-run]

An experiment file lists steps. Each step runs one program (train, play, context or eval) with Hydra settings, in its own
folder outputs/<experiment>/<step>; a step with a sweep runs once per combination, in subfolders. Steps that
already finished are skipped and unfinished training resumes, so rerunning an experiment picks up where it
stopped.

    shared:                  # settings for every step of a program
      train: {backbone: llama1b, optim: {max_steps: 1000}}
    slurm: {time: "08:00:00"}   # resources for every job (defaults in conf/slurm.yaml)
    steps:
      train_explicit: {run: train, task: explicit}
      play_explicit: {run: play, elicitor: explicit, model_from: train_explicit}
      eval_baselines: {run: eval, sweep: {model: [base, metatrained], seed: [0, 1]}}

model_from points a play or context step at an earlier training step's model; with --slurm its job waits for
that one. If the training step is swept, the step runs once per trained model (and per point of its own sweep),
in folders named after both points, e.g. context_explicit/optim.lr-0.0001_elicitor.eps-0.1.

After the runs, experiments/report.py writes results/<experiment>/ (CSVs and REPORT.md); with --slurm, as a last
job that waits for every submitted one.
"""
import argparse
import itertools
import json
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from experiments.paths import ROOT

EXPERIMENTS = ROOT / "conf" / "experiment"
SLURM_DEFAULTS = ROOT / "conf" / "slurm.yaml"
PROGRAMS = {"train": "experiments.train", "play": "experiments.play", "context": "experiments.context",
            "eval": "experiments.paper.run"}
STEP_KEYS = ("run", "model_from", "sweep", "slurm")   # step keys for the runner; the rest are Hydra settings
JOB_FILE = "slurm_job"   # in a run folder: the id of the Slurm job submitted for it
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

    def command(self) -> list[str]:
        """Return the command that runs it, writing into its folder."""
        return [sys.executable, "-m", PROGRAMS[self.program], *self.settings, f"hydra.run.dir={self.run_dir}"]

    def is_done(self) -> bool:
        """Check whether an earlier attempt finished in its folder."""
        info = ROOT / self.run_dir / "run_info.json"
        return info.exists() and json.loads(info.read_text()).get("status") == "done"

    def queued_job(self, active_jobs: set[str]) -> str | None:
        """The Slurm job an earlier submission made for it, if that job is still pending or running."""
        path = ROOT / self.run_dir / JOB_FILE
        job_id = path.read_text().strip() if path.exists() else None
        return job_id if job_id in active_jobs else None

    def record_job(self) -> None:
        """Note its submitted job in its folder, so a later submission waits for it instead of submitting again."""
        (ROOT / self.run_dir).mkdir(parents=True, exist_ok=True)
        (ROOT / self.run_dir / JOB_FILE).write_text(f"{self.job_id}\n")


def active_jobs() -> set[str]:
    """The ids of this user's pending and running Slurm jobs."""
    result = subprocess.run(["squeue", "--me", "-h", "-o", "%i"], capture_output=True, text=True, check=True)
    return set(result.stdout.split())


def hydra_value(value) -> str:
    """Write a value as Hydra override syntax, quoting strings that Hydra would otherwise parse."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(hydra_value(item) for item in value) + "]"
    text = str(value)
    return f"'{text}'" if any(char in text for char in " ,[]{}()='\":") else text


def hydra_settings(settings: dict, prefix="") -> list[str]:
    """Flatten nested settings into Hydra overrides: {optim: {lr: 1}} -> ["optim.lr=1"]."""
    overrides = []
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
    """Turn an experiment file into runs, in step order, each knowing the runs it depends on."""
    spec = OmegaConf.to_container(experiment, resolve=True)
    shared, slurm = spec.get("shared") or {}, {**OmegaConf.to_container(OmegaConf.load(SLURM_DEFAULTS)),
                                                **(spec.get("slurm") or {})}
    runs_by_step: dict[str, list[Run]] = {}
    for step, settings in spec["steps"].items():
        program = settings.get("run")
        if program not in PROGRAMS:
            raise ValueError(f"step {step}: run must be one of {list(PROGRAMS)}, not {program!r}")

        # Combine the program's shared settings with the step's own, tagging every run with the experiment
        step_settings = {key: value for key, value in settings.items() if key not in STEP_KEYS}
        base = [*hydra_settings(shared.get(program) or {}), *hydra_settings(step_settings), f"experiment_name={name}"]

        # Point the step at the model(s) trained by an earlier step, or at no model
        sources = [None]
        if "model_from" in settings:
            sources = runs_by_step.get(settings["model_from"])
            if sources is None or sources[0].program != "train":
                raise ValueError(f"step {step}: model_from must name an earlier train step")

        # Make one run per trained model and sweep point, each in its own folder
        runs_by_step[step] = []
        for source in sources:
            for point in sweep_points(settings.get("sweep") or {}):
                folder = "_".join(part for part in [source.point if source else "", point_name(point)] if part)
                model = [f"elicitor.run_dir={source.run_dir}"] if source else []
                runs_by_step[step].append(
                    Run(step, program, out_root / name / step / folder if folder else out_root / name / step,
                        base + model + hydra_settings(point), {**slurm, **(settings.get("slurm") or {})},
                        [source] if source else [], point=folder))
    return [run for runs in runs_by_step.values() for run in runs]


def sbatch(job_name: str, log: Path, resources: dict, command: list[str], waiting_on: list[str],
           dependency="afterok") -> list[str]:
    """Build an sbatch call running command (python ... without the interpreter) as a Slurm job, once the jobs
    waiting_on end (afterok: succeed; afterany: end either way)."""
    options = [f"--job-name={job_name}", f"--output={log}-%j.out", f"--chdir={ROOT}",
               f"--partition={resources['partition']}", f"--cpus-per-task={resources['cpus']}", f"--mem={resources['mem']}", f"--time={resources['time']}",
               f"--export=ALL,{resources['env']}"]
    if resources.get("account"):
        options.append(f"--account={resources['account']}")
    if resources.get("gpus"):
        options.append(f"--gres=gpu:{resources['gpus']}")
        if resources.get("constraint"):
            options.append(f"--constraint={resources['constraint']}")
    if waiting_on:
        options.append(f"--dependency={dependency}:{':'.join(waiting_on)}")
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
    if not slurm:
        return [sys.executable, *command]
    resources = {**runs[0].slurm, "gpus": 0, "cpus": 2, "mem": "8G", "time": "00:30:00"} if runs else {}
    waiting_on = [run.job_id for run in runs if run.job_id]
    return sbatch(f"{name}-report", Path("logs") / name / "report", resources, command, waiting_on, "afterany")


def main():
    parser = argparse.ArgumentParser(description="Run an experiment file from conf/experiment/.")
    parser.add_argument("experiment", help="file name in conf/experiment/, without .yaml")
    parser.add_argument("--slurm", action="store_true", help="submit each run as a Slurm job instead")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args = parser.parse_args()

    # Read the experiment and plan its runs
    path = EXPERIMENTS / f"{args.experiment}.yaml"
    if not path.exists():
        names = sorted(p.relative_to(EXPERIMENTS).with_suffix("").as_posix() for p in EXPERIMENTS.rglob("*.yaml"))
        sys.exit(f"no experiment {path.relative_to(ROOT)}; choose from {names}")
    runs = plan(args.experiment, OmegaConf.load(path))
    if args.slurm:
        (ROOT / "logs" / args.experiment).mkdir(parents=True, exist_ok=True)

    # Run or submit each run in order, skipping those an earlier attempt finished or still has in the queue
    queue = active_jobs() if args.slurm and not args.dry_run else set()
    not_submitted = []
    for run in runs:
        label = run.run_dir
        if run.is_done():
            print(f"done already: {label}")
            continue
        if run.queued_job(queue):
            run.job_id = run.queued_job(queue)
            print(f"queued already: {label} (job {run.job_id})")
            continue
        command = sbatch_command(run, args.experiment) if args.slurm else run.command()
        if args.dry_run:
            run.job_id = f"<{label}>"   # stands in for the job id, so dependencies show
            print(shlex.join(command))
            continue
        if args.slurm:
            # Stop at the per-user queue limit; a later submission continues from here
            result = subprocess.run(command, capture_output=True, text=True)
            if SUBMIT_LIMIT_ERROR in result.stderr:
                not_submitted = runs[runs.index(run):]
                break
            if result.returncode != 0:
                raise RuntimeError(f"sbatch failed for {label}: {result.stderr.strip()}")
            run.job_id = result.stdout.strip()
            run.record_job()
            print(f"submitted {label} as job {run.job_id}")
        else:
            print(f"\n=== {label}", flush=True)
            subprocess.run(command, check=True, cwd=ROOT)
    if not_submitted:
        print(f"\nSlurm's per-user queue limit reached: {len(not_submitted)} runs not submitted yet. Submit again "
              f"once jobs finish (`make experiment EXP={args.experiment} SLURM=1`): finished and queued runs are "
              "skipped, and new runs wait for the queued ones they depend on.")
        return

    # Write the results report: here, or as a job after the submitted ones (here if none were needed)
    submitted = args.slurm and any(run.job_id for run in runs)
    report = report_command(runs, args.experiment, submitted)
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
