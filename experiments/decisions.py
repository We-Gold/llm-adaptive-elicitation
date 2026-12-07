"""Values one experiment settles for the experiments that depend on it.

A config reads one with ${decision:<experiment>,<key>,...}. Two kinds of decision answer it:
- a judgment, written by us in the deciding experiment's file under `conclusion`, with its reason;
- a rule's result: the experiment's file names the rule under `decide` (e.g. {lr: lowest_val_loss}), and
  `write_decisions` applies it to the experiment's training runs, into results/<experiment>/decisions.yaml.

A run may only read decisions of experiments its own experiment depends on (directly or through others).
"""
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
    path = EXPERIMENTS / f"{name}.yaml"
    if not path.exists():
        raise ValueError(f"no experiment {path.relative_to(ROOT)}")
    return OmegaConf.load(path)


def upstream(name: str) -> set[str]:
    """Every experiment this one depends on, directly or through others."""
    found, stack = set(), list(load_experiment(name).get("depends_on") or [])
    while stack:
        dependency = stack.pop()
        if dependency == name:
            raise ValueError(f"experiment {name} depends on itself")
        if dependency not in found:
            found.add(dependency)
            stack += list(load_experiment(dependency).get("depends_on") or [])
    return found


def decisions_path(experiment: str) -> Path:
    return RESULTS / experiment / DECISIONS_FILE


def find(tree, keys: tuple[str, ...]):
    """The value at keys in nested dicts, or None."""
    for key in keys:
        if not isinstance(tree, dict) or key not in tree:
            return None
        tree = tree[key]
    return tree


def read_decision(experiment: str, keys: tuple[str, ...]) -> tuple[object, str]:
    """A decision's value and where it's written: the experiment's conclusion, which takes precedence, or its rules'
    results."""
    conclusion = OmegaConf.to_container(load_experiment(experiment).get("conclusion") or OmegaConf.create({}))
    value = find(conclusion, keys)
    if value is not None:
        return value, f"conf/experiment/{experiment}.yaml conclusion"
    path = decisions_path(experiment)
    value = find(yaml.safe_load(path.read_text()) if path.exists() else {}, keys)
    if value is not None:
        return value, str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)
    raise ValueError(f"no decision {'.'.join([experiment, *keys])}: neither the conclusion in "
                     f"conf/experiment/{experiment}.yaml nor results/{experiment}/{DECISIONS_FILE} has it. Run that "
                     f"experiment, or have this one set the value itself.")


def lookup(experiment: str, *keys: str, _root_: DictConfig | None = None):
    """Read a decision (the `decision` resolver), checking the run's experiment depends on the deciding one."""
    current = _root_.get("experiment_name") if _root_ is not None else None
    if current is not None and experiment not in upstream(current):
        raise ValueError(f"experiment {current} reads a decision of {experiment}, but doesn't depend on it "
                         f"(add it to depends_on in conf/experiment/{current}.yaml)")
    value, source = read_decision(experiment, keys)
    USED[".".join([experiment, *keys])] = {"value": value, "from": source}
    return value


def explain(error: BaseException) -> str:
    """The message of the error behind a failed config resolution, without OmegaConf's wrapping."""
    while error.__cause__ is not None or error.__context__ is not None:
        error = error.__cause__ or error.__context__
    return str(error)


if not OmegaConf.has_resolver("decision"):
    OmegaConf.register_new_resolver("decision", lookup)


# --- Rules that decide a value from an experiment's training runs ---

def lowest_val_loss(runs: list[dict]) -> dict:
    """The run with the lowest best val loss (the mean over its val settings)."""
    return min(runs, key=lambda run: run["info"]["best_val_loss"])


RULES = {"lowest_val_loss": lowest_val_loss}


def short_name(key: str) -> str:
    """A factor's name in decisions and folder names: the last part of its config key (approach.lr -> lr)."""
    return key.split(".")[-1]


def decide(trained: list[dict], varied: list[str], key: str, rule: str) -> dict:
    """Apply a rule to choose a value of the varied factor `key` among training runs that differ only in it.

    trained: one dict per run, {"factors": {factor: value}, "info": its run_info.json, or None if unfinished}.
    Returns the choices nested by the other varied factors' values, in order, e.g. {llama1b: {explicit: {lr:
    0.0003}}}. A group with an unfinished run is left out, so its choice isn't made before all its runs are in, while
    complete groups can be used already (llama1b's lrs while llama8b still trains).
    """
    if rule not in RULES:
        raise ValueError(f"unknown decision rule {rule!r}; choose from {list(RULES)}")
    others = [factor for factor in varied if factor != key]
    groups: dict[tuple, list[dict]] = {}
    for run in trained:
        groups.setdefault(tuple(run["factors"][factor] for factor in others), []).append(run)
    result: dict = {}
    for group_key, runs in groups.items():
        if any(run["info"] is None for run in runs):
            continue
        node = result
        for value in group_key:
            node = node.setdefault(value, {})
        node[short_name(key)] = RULES[rule](runs)["factors"][key]
    return result


def write_decisions(name: str, trained: list[dict], varied: list[str]) -> dict | None:
    """Apply the experiment's `decide` rules to its training runs' complete groups, writing
    results/<name>/decisions.yaml."""
    rules = OmegaConf.to_container(load_experiment(name).get("decide") or OmegaConf.create({}))
    if not rules:
        return None
    decided: dict = {}
    for short, rule in rules.items():
        key = next((factor for factor in varied if short_name(factor) == short), None)
        if key is None:
            raise ValueError(f"experiment {name} decides {short!r}, which it doesn't vary")
        merge(decided, decide(trained, varied, key, rule))
    path = decisions_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(json.loads(json.dumps(decided)), sort_keys=False))
    return decided


def merge(into: dict, other: dict) -> None:
    for key, value in other.items():
        if isinstance(value, dict) and isinstance(into.get(key), dict):
            merge(into[key], value)
        else:
            into[key] = value
