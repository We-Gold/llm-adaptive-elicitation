import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from functools import cache

from omegaconf import OmegaConf
from omegaconf.errors import InterpolationResolutionError

from experiments import decisions
from experiments.pipeline import (SLURM_DEFAULTS, Run, cached_config, expand, folder, hydra_settings, plan,
                                  training_config)
from experiments.paths import PROGRESS_FILE, ROOT, RUN_CONFIG

DECISION_REFERENCE = re.compile(r"\$\{decision:(\w+),.*?(\w+)\}\s*$", re.MULTILINE)   # its experiment and last key


def experiment_names() -> list[str]:
    """Return the experiments in conf/experiment/ (not the paper's), each after those it depends on, and exit if
    their dependencies form a cycle."""

    names = sorted(path.stem for path in decisions.EXPERIMENTS.glob("*.yaml"))
    ordered: list[str] = []

    # Add the experiments whose dependencies are all placed, until every one is
    while len(ordered) < len(names):
        ready = [name for name in names if name not in ordered
                 and set(decisions.load_experiment(name).get("depends_on") or []) <= set(ordered)]

        # Exit when no experiment is ready, since the rest form a cycle
        if not ready:
            sys.exit(f"the experiments' depends_on form a cycle among {sorted(set(names) - set(ordered))}")

        ordered += ready

    return ordered


def readers() -> dict[str, list[str]]:
    """Find, for each deciding experiment, the configs that read its decisions and what they read."""

    found = defaultdict(list)

    # Collect the decision references in every config
    for path in sorted((ROOT / "conf").rglob("*.yaml")):
        for experiment, key in DECISION_REFERENCE.findall(path.read_text()):
            found[experiment].append(f"{path.relative_to(ROOT / 'conf')} ({key})")

    return found


def progress(name: str) -> str:
    """Describe how many of an experiment's runs are done, by kind, or why it can't be planned yet."""

    try:
        runs = plan(name, decisions.load_experiment(name))
    except (ValueError, InterpolationResolutionError) as error:
        return f"can't plan yet: {decisions.explain(error).split(':')[0]}"

    counts = defaultdict(lambda: [0, 0])

    # Tally the done and planned runs by program
    for run in runs:
        counts[run.program][0] += run.reused or run.is_done()
        counts[run.program][1] += 1

    reused = sum(run.reused for run in runs)

    return ", ".join(f"{kind} {done}/{total}" for kind, (done, total) in counts.items()) + " done" + \
        (f" ({reused} trainings reused)" if reused else "")


def decided(name: str) -> str | None:
    """Describe what an experiment has decided so far: its rules' results and its conclusion, or None."""

    spec = decisions.load_experiment(name)
    parts = []

    # Describe the rules' decisions and whether they are written
    if spec.get("decide"):
        written = decisions.decisions_path(name).exists()
        parts.append(f"{', '.join(spec.decide)} by rule ({'written' if written else 'not written yet'})")

    # Add the conclusion's reason
    if spec.get("conclusion"):
        parts.append(f"conclusion: {spec.conclusion.get('reason', 'no reason given')}")

    return "; ".join(parts) or None


def graph() -> None:
    """Print every experiment after those it depends on, with its progress, readers and decisions."""

    read_by = readers()

    # Print each experiment with its dependencies and progress
    for name in experiment_names():
        spec = decisions.load_experiment(name)
        print(f"{name}: {spec.get('question', '')}")
        print(f"  depends on  {', '.join(spec.get('depends_on') or []) or '-'}")
        print(f"  runs        {progress(name)}")

        # Show which configs read its decisions, if any
        if read_by.get(name):
            print(f"  read by     {', '.join(read_by[name])}")

        # Show what it has decided, if anything
        if decided(name):
            print(f"  decided     {decided(name)}")

        print()


def resolve(name: str) -> None:
    """Print each training run's decided values and where each comes from."""

    spec = OmegaConf.to_container(decisions.load_experiment(name), resolve=True)
    points, varied = expand(spec["train"]) if spec.get("train") else ([], [])

    # Say so when the experiment trains nothing
    if not points:
        print(f"{name} trains nothing")

    # Resolve each training run's decisions
    for point in points:
        # Compose the run's config, noting every decision it reads
        print(folder(point, varied))
        decisions.USED.clear()

        try:
            training_config([*hydra_settings(point), f"experiment_name={name}"])
        except (ValueError, InterpolationResolutionError) as error:
            print(f"  {decisions.explain(error)}")
        else:
            if not decisions.USED:
                print("  reads no decisions: the experiment sets every value itself")

        # Print each decision the run read and where it came from
        for key, used in decisions.USED.items():
            print(f"  {key.split('.')[-1]:<16} {used['value']!s:<12} {key}  from {used['from']}")


# --- Time left for the queued jobs ---

def queue() -> dict[str, tuple[str, str]]:
    """List this user's Slurm jobs: return each one's state (PENDING, RUNNING, ...) and name (<experiment>-<step>),
    by job id."""

    result = subprocess.run(["squeue", "--me", "-h", "-o", "%i %T %j"], capture_output=True, text=True, check=True)

    return {job: (state, name) for job, state, name in (line.split(maxsplit=2) for line in result.stdout.splitlines())}


def gpu_cap(partition: str) -> int | None:
    """Ask Slurm how many GPUs one user may hold at once in the partition (its QOS's per-user limit), and return
    it, or None if Slurm doesn't say."""

    result = subprocess.run(["sacctmgr", "-n", "-P", "show", "qos", partition, "format=maxtrespu"],
                            capture_output=True, text=True)
    found = re.search(r"gres/gpu=(\d+)", result.stdout)

    return int(found.group(1)) if found else None


@cache
def composed(program: str, settings: tuple[str, ...]) -> dict:
    """Compose a run's resolved config as its program would, caching it for repeated runs."""
    return cached_config(program, list(settings))


def kind_of(run: Run) -> tuple:
    """Return what a run's duration depends on: its program, model (approach, format, backbone), rule, and length
    (training steps or trials). Durations of finished runs of the same kind estimate a pending one's."""

    cfg = composed(run.program, tuple(run.settings))

    # Describe a training run by its model and steps
    if run.program == "train":
        return "train", cfg["approach"]["name"], cfg["approach"]["format"], cfg["backbone"]["name"], None, \
            cfg["optim"]["max_steps"]

    model = None

    # Find the model's training config: the saved one, or composed from the training run it waits for
    if cfg.get("model_run"):
        path = ROOT / cfg["model_run"] / RUN_CONFIG
        settings = next((tuple(other.settings) for other in run.after), None)
        model = OmegaConf.to_container(OmegaConf.load(path)) if path.exists() else composed("train", settings)

    # Describe a run without a model as exact
    if model is None:
        return run.program, "exact", None, None, cfg["rule"], cfg["n_trials"]

    return run.program, model["approach"]["name"], model["approach"]["format"], model["backbone"]["name"], \
        cfg["rule"], cfg["n_trials"]


def finished_durations() -> dict[tuple, list[float]]:
    """Collect the durations of every finished run under outputs/, by kind (as kind_of describes a run)."""

    durations = defaultdict(list)

    # Group the finished runs' durations by kind
    for path in (ROOT / "outputs").rglob("run_info.json"):
        info = json.loads(path.read_text())

        # Skip runs that didn't finish
        if info.get("status") != "done" or not info.get("duration_s"):
            continue

        # Describe the run's kind as kind_of does
        if info.get("kind") == "train":
            kind = ("train", info.get("approach"), info.get("format"), info.get("backbone"), None,
                    info.get("max_steps"))
        else:
            kind = (info.get("kind"), info.get("approach"), info.get("format"), info.get("backbone"),
                    info.get("rule"), info.get("n_trials"))

        durations[kind].append(info["duration_s"])

    return durations


def bar(done: float, total: float, width=24) -> str:
    """Draw a text progress bar of the given width."""

    filled = round(width * done / total) if total else 0

    return "[" + "#" * filled + "-" * (width - filled) + "]"


def hours(seconds: float) -> str:
    """Format a duration in hours, or in minutes when under an hour."""
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


def time_left(run: Run) -> float | None:
    """Estimate a running run's seconds left at its measured rate, from its progress.json, or None without a
    rate yet."""

    path = ROOT / run.run_dir / PROGRESS_FILE

    # Give no estimate before the run writes its progress
    if not path.exists():
        return None

    # Measure the rate since this attempt started
    progress = json.loads(path.read_text())
    counted, elapsed = progress["done"] - progress["done_at_start"], progress["updated"] - progress["started"]

    # Give no estimate before any unit is counted
    if counted <= 0 or elapsed <= 0:
        return None

    return (progress["total"] - progress["done"]) * elapsed / counted - (time.time() - progress["updated"])


def jobs() -> None:
    """Print, for each experiment with queued jobs, its finished runs, each running run's progress, and the time
    its queued runs need; then the time left over all of them."""

    jobs_queued, durations = queue(), finished_durations()
    states = {job: state for job, (state, _) in jobs_queued.items()}

    # Plan only the experiments with jobs in the queue: their jobs are named <experiment>-<step>
    active = {name.rpartition("-")[0] for _, name in jobs_queued.values()}

    def estimate(run: Run) -> float | None:
        """Estimate a run's time left: a running run's at its measured rate, else the median duration of finished
        runs of its kind."""

        left = time_left(run) if states.get(run.queued_job(set(states))) == "RUNNING" else None

        # Fall back to the median duration of finished runs of its kind
        if left is None and durations.get(kind_of(run)):
            left = statistics.median(durations[kind_of(run)])

        return max(left, 0) if left is not None else None

    left = {"gpu": [], "cpu": []}
    unknown, shown = 0, False

    # Report each experiment with queued jobs
    for name in experiment_names():
        # Skip experiments with nothing in the queue
        if name not in active:
            continue

        try:
            runs = plan(name, decisions.load_experiment(name))
        except (ValueError, InterpolationResolutionError):
            continue

        # Find the experiment's queued runs
        finished = [run.reused or run.is_done() for run in runs]
        queued = [run for run, done in zip(runs, finished) if not done and run.queued_job(set(states))]

        # Skip the experiment when none of its runs is queued
        if not queued:
            continue

        # Count its runs by state and print them with a progress bar
        shown = True
        done = sum(finished)
        running = [run for run in queued if states[run.queued_job(set(states))] == "RUNNING"]
        counts = [f"{done}/{len(runs)} runs done", f"{len(running)} running", f"{len(queued) - len(running)} pending"]

        # Count the runs not submitted yet
        if len(runs) - done - len(queued):
            counts.append(f"{len(runs) - done - len(queued)} not submitted")

        print(f"{name}  {bar(done, len(runs))} {', '.join(counts)}")

        # Estimate the time every queued run needs
        estimates = {id(run): estimate(run) for run in queued}

        # Print each running run's progress and estimated time left
        for run in running:
            path = ROOT / run.run_dir / PROGRESS_FILE
            progress = json.loads(path.read_text()) if path.exists() else None
            shown = f"{bar(progress['done'], progress['total'], 12)} {progress['done']}/{progress['total']}" \
                if progress else "starting"
            remaining = estimates[id(run)]
            bound = "at most " if run.program == "train" else ""   # early stopping may end training sooner
            print(f"  {str(run.run_dir.relative_to('outputs')):<58} {shown}  "
                  + (f"{bound}{hours(remaining)} left" if remaining is not None else ""))

        # Add the queued runs' estimates to the GPU or CPU total
        for run in queued:
            if estimates[id(run)] is not None:
                left["gpu" if run.slurm.get("gpus") else "cpu"].append(estimates[id(run)])

        # Print the experiment's total, counting the runs without an estimate
        missing = sum(value is None for value in estimates.values())
        unknown += missing
        known = sum(value for value in estimates.values() if value is not None)
        print(f"  queued runs need {hours(known)} of compute in all"
              + (f", plus {missing} without an estimate yet" if missing else ""))
        print()

    # Say so when no experiment has queued jobs
    if not shown:
        print("no experiment has queued jobs")
        return

    # Spread the GPU time over the GPUs one user may hold, but no sooner than the longest run ends
    cap = gpu_cap(OmegaConf.load(SLURM_DEFAULTS).partition)
    gpu_s = sum(left["gpu"])
    wall = f"{hours(max(gpu_s / cap, max(left['gpu'], default=0)))} with {cap} GPUs at once" if cap \
        else "GPU cap unknown"
    at_least = "at least " if unknown else ""
    print(f"left: {at_least}{hours(gpu_s)} of GPU time ({at_least}{wall}), {at_least}{hours(sum(left['cpu']))} of "
          f"CPU jobs" + (f". {unknown} runs have no estimate yet (none like them has finished), so they're left "
                         f"out" if unknown else "")
          + ". Excludes waiting behind other users' jobs.")


def main():
    """Show where the experiments stand: their graph, an experiment's decided values, or the queued jobs."""

    parser = argparse.ArgumentParser(description="Show where the experiments stand.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("graph", help="every experiment after those it depends on, with its progress")
    resolve_parser = commands.add_parser("resolve", help="the decided values an experiment's training runs read")
    resolve_parser.add_argument("experiment")
    commands.add_parser("jobs", help="time left for the queued jobs, by experiment")
    args = parser.parse_args()

    {"graph": graph, "jobs": jobs}.get(args.command, lambda: resolve(args.experiment))()


if __name__ == "__main__":
    main()
