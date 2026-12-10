import json
from pathlib import Path

import yaml
from omegaconf import DictConfig, OmegaConf

from experiments.paths import ROOT

EXPERIMENTS = ROOT / "conf" / "experiment"
RESULTS = ROOT / "results"
DECISIONS_FILE = "decisions.yaml"

# The decisions read in this process and where each came from, so a run can record them:
# {"tune_lr.llama1b.explicit.lr": {"value": 0.0003, "from": "results/tune_lr/decisions.yaml"}}
USED: dict[str, dict] = {}


def load_experiment(name: str) -> DictConfig:
    """Load an experiment's spec from conf/experiment/, raising if there is none."""

    path = EXPERIMENTS / f"{name}.yaml"

    # Reject experiments without a spec
    if not path.exists():
        raise ValueError(f"no experiment {path.relative_to(ROOT)}")

    return OmegaConf.load(path)


def upstream(name: str) -> set[str]:
    """Return every experiment this one depends on, directly or through others, raising if it depends on itself."""

    found, stack = set(), list(load_experiment(name).get("depends_on") or [])

    # Follow the dependencies until every one is found
    while stack:
        dependency = stack.pop()

        # Reject an experiment that depends on itself
        if dependency == name:
            raise ValueError(f"experiment {name} depends on itself")

        # Visit each dependency once, queueing its own dependencies
        if dependency not in found:
            found.add(dependency)
            stack += list(load_experiment(dependency).get("depends_on") or [])

    return found


def decisions_path(experiment: str) -> Path:
    """Return where an experiment's rules write their decisions."""
    return RESULTS / experiment / DECISIONS_FILE


def find(tree, keys: tuple[str, ...]):
    """Return the value at keys in nested dicts, or None."""

    # Descend one key at a time
    for key in keys:
        # Give up when the path leaves the nested dicts
        if not isinstance(tree, dict) or key not in tree:
            return None

        tree = tree[key]

    return tree


def read_decision(experiment: str, keys: tuple[str, ...]) -> tuple[object, str]:
    """Return a decision's value and where it's written: the experiment's conclusion, which takes precedence, or its
    rules' results. Raise if neither has it."""

    # Look in the experiment's conclusion first
    conclusion = OmegaConf.to_container(load_experiment(experiment).get("conclusion") or OmegaConf.create({}))
    value = find(conclusion, keys)

    # Use the conclusion's value when it has one
    if value is not None:
        return value, f"conf/experiment/{experiment}.yaml conclusion"

    # Fall back to the decisions its rules wrote
    path = decisions_path(experiment)
    value = find(yaml.safe_load(path.read_text()) if path.exists() else {}, keys)

    # Use the rules' value when they wrote one
    if value is not None:
        return value, str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)

    raise ValueError(f"no decision {'.'.join([experiment, *keys])}: neither the conclusion in "
                     f"conf/experiment/{experiment}.yaml nor results/{experiment}/{DECISIONS_FILE} has it. Run that "
                     f"experiment, or have this one set the value itself.")


def lookup(experiment: str, *keys: str, _root_: DictConfig | None = None):
    """Read a decision (the `decision` resolver), checking the run's experiment depends on the deciding one, and
    record it in USED."""

    current = _root_.get("experiment_name") if _root_ is not None else None

    # Reject reading a decision of an experiment this one doesn't depend on
    if current is not None and experiment not in upstream(current):
        raise ValueError(f"experiment {current} reads a decision of {experiment}, but doesn't depend on it "
                         f"(add it to depends_on in conf/experiment/{current}.yaml)")

    value, source = read_decision(experiment, keys)
    USED[".".join([experiment, *keys])] = {"value": value, "from": source}

    return value


def explain(error: BaseException) -> str:
    """Return the message of the error behind a failed config resolution, without OmegaConf's wrapping."""

    # Unwrap the error down to the original one
    while error.__cause__ is not None or error.__context__ is not None:
        error = error.__cause__ or error.__context__

    return str(error)


if not OmegaConf.has_resolver("decision"):
    OmegaConf.register_new_resolver("decision", lookup)


# --- Rules that decide a value from an experiment's training runs ---

def lowest_val_loss(runs: list[dict]) -> dict:
    """Pick the run with the lowest best val loss (the mean over its val settings)."""
    return min(runs, key=lambda run: run["info"]["best_val_loss"])


RULES = {"lowest_val_loss": lowest_val_loss}


def short_name(key: str) -> str:
    """Return a factor's name in decisions and folder names: the last part of its config key (approach.lr -> lr)."""
    return key.split(".")[-1]


def decide(trained: list[dict], varied: list[str], key: str, rule: str) -> dict:
    """Apply a rule to choose a value of the varied factor `key` among training runs that differ only in it.

    trained: one dict per run, {"factors": {factor: value}, "info": its run_info.json, or None if unfinished}.
    Return the choices nested by the other varied factors' values, in order, e.g. {llama1b: {explicit: {lr:
    0.0003}}}. A group with an unfinished run is left out, so its choice isn't made before all its runs are in, while
    complete groups can be used already (llama1b's lrs while llama8b still trains).
    """

    # Reject unknown rules
    if rule not in RULES:
        raise ValueError(f"unknown decision rule {rule!r}; choose from {list(RULES)}")

    # List the other varied factors, to group the runs by
    others = [factor for factor in varied if factor != key]
    groups: dict[tuple, list[dict]] = {}

    # Put each run in the group of its other factors' values
    for run in trained:
        groups.setdefault(tuple(run["factors"][factor] for factor in others), []).append(run)

    result: dict = {}

    # Choose a value in each complete group
    for group_key, runs in groups.items():
        # Skip groups with an unfinished run
        if any(run["info"] is None for run in runs):
            continue

        node = result

        # Walk down to the group's node, creating the levels it needs
        for value in group_key:
            node = node.setdefault(value, {})

        node[short_name(key)] = RULES[rule](runs)["factors"][key]

    return result


def write_decisions(name: str, trained: list[dict], varied: list[str]) -> dict | None:
    """Apply the experiment's `decide` rules to its training runs' complete groups, write
    results/<name>/decisions.yaml, and return the decisions (None if it has no rules)."""

    rules = OmegaConf.to_container(load_experiment(name).get("decide") or OmegaConf.create({}))

    # Write nothing for experiments without rules
    if not rules:
        return None

    decided: dict = {}

    # Apply each rule to the factor it names, and merge its choices
    for short, rule in rules.items():
        key = next((factor for factor in varied if short_name(factor) == short), None)

        # Reject rules for factors the experiment doesn't vary
        if key is None:
            raise ValueError(f"experiment {name} decides {short!r}, which it doesn't vary")

        merge(decided, decide(trained, varied, key, rule))

    # Write the decisions as plain YAML
    path = decisions_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(json.loads(json.dumps(decided)), sort_keys=False))

    return decided


def merge(into: dict, other: dict) -> None:
    """Merge nested dict other into into, in place, replacing values that aren't both dicts."""

    # Merge nested dicts key by key, letting other's values win elsewhere
    for key, value in other.items():
        if isinstance(value, dict) and isinstance(into.get(key), dict):
            merge(into[key], value)
        else:
            into[key] = value
