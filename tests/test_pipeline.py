import json
from pathlib import Path

import pytest
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from experiments import decisions
from experiments.paths import ROOT
from experiments.pipeline import EXPERIMENTS, expand, folder, hydra_settings, plan, training_config

# Each program's config: (folder under conf/, name)
ENTRY_CONFIGS = {"train": ("", "train"), "play": ("", "play"), "context": ("", "context"), "eval": ("paper", "eval")}


@pytest.fixture
def experiments_dir(tmp_path, monkeypatch):
    """Point conf/experiment/ at a temporary folder for made-up experiments, and return write(name, spec), which
    adds one."""

    folder = tmp_path / "experiment"
    folder.mkdir()
    monkeypatch.setattr(decisions, "EXPERIMENTS", folder)
    monkeypatch.setattr(decisions, "RESULTS", tmp_path / "results")

    def write(name, spec):
        """Write an experiment spec and return it as a config."""

        (folder / f"{name}.yaml").write_text(yaml.safe_dump(spec))
        return OmegaConf.create(spec)

    return write


# A training run that reads no decisions, on gpt2
FIXED = {"backbone": "gpt2", "approach": "explicit", "approach.lr": 1.0e-4, "approach.label_smoothing": 0.0}


def test_settings_become_hydra_overrides():
    settings = {"approach": "implicit", "optim": {"max_steps": 1000}, "choosers": ["random", "model"],
                "proportion": None, "wandb": {"enabled": False}}

    assert hydra_settings(settings) == ["approach=implicit", "optim.max_steps=1000", "choosers=[random,model]",
                                        "proportion=null", "wandb.enabled=false"]


def test_grid_varies_lists_fixes_scalars_and_maps_values_per_earlier_factor():
    # Check lists vary, scalars stay fixed, and a mapped factor varies per earlier value
    points, varied = expand({"backbone": ["a", "b"], "lr": 0.1, "seed": {"a": [0, 1], "b": [0]}})
    assert points == [{"backbone": "a", "lr": 0.1, "seed": 0}, {"backbone": "a", "lr": 0.1, "seed": 1},
                      {"backbone": "b", "lr": 0.1, "seed": 0}]
    assert varied == ["backbone", "seed"]

    # Check each point gets a folder named by its varied factors
    assert folder({"backbone": "a", "approach.lr": 0.001, "seed": 2}, ["backbone", "approach.lr", "seed"]) == \
        Path("a/lr0.001/seed2")

    with pytest.raises(ValueError, match="earlier factor"):
        expand({"seed": {"a": [0]}})


def test_evaluations_cover_every_model_and_reference(experiments_dir):
    spec = experiments_dir("demo", {
        "train": {**FIXED, "approach": ["explicit", "implicit"], "approach.format": {"explicit": ["cells"],
                                                                                     "implicit": ["single"]},
                  "seed": [0, 1]},
        "evaluate": {"references": ["exact"], "eval_split": "val", "setting": ["new_questions", "new_countries"],
                     "rule": ["country_ig"], "play": {"choosers": ["model", "random"]}, "context": {}}})
    runs = plan("demo", spec)

    # Check every trained model gets its own folder
    trains = [run for run in runs if run.program == "train"]
    assert [run.run_dir for run in trains] == [Path("outputs/demo/train") / name for name in
                                               ("explicit/cells/seed0", "explicit/cells/seed1",
                                                "implicit/single/seed0", "implicit/single/seed1")]

    # Check there are 4 models and the exact reference for each of 2 seeds, x 2 settings x (play, context)
    evals = [run for run in runs if run.program != "train"]
    assert len(evals) == (4 + 2) * 2 * 2

    # Check a model's evaluation waits for its training run and reads it
    play = next(run for run in evals if run.run_dir == Path(
        "outputs/demo/play/implicit/single/seed1/new_countries/country_ig"))
    assert play.after == [trains[3]] and f"model_run={trains[3].run_dir}" in play.settings
    assert {"seed=1", "setting=new_countries", "eval_split=val", "choosers=[model,random]"} <= set(play.settings)

    # Check the exact reference waits for nothing, needs no GPU and reads no model
    exact = [run for run in evals if "exact" in run.run_dir.parts]
    assert len(exact) == 8 and all(run.after == [] and run.slurm["gpus"] == 0 for run in exact)
    assert not any(setting.startswith("model_run=") for run in exact for setting in run.settings)


def test_evaluation_can_depend_on_the_model_and_a_program_can_keep_some_points(experiments_dir):
    spec = experiments_dir("demo", {
        "train": {**FIXED, "approach": ["explicit", "implicit"], "approach.format": {"explicit": ["cells"],
                                                                                     "implicit": ["single"]}},
        "evaluate": {"references": ["exact"], "eval_split": "val", "setting": ["new_questions"],
                     "rule": {"explicit": ["country_ig"], "implicit": ["country_ig", "target_ig"],
                              "exact": ["country_ig"]},
                     "play": {"choosers": ["model"]}, "context": {"rule": "country_ig"}}})
    evals = {(run.program, *run.run_dir.parts[3:]) for run in plan("demo", spec) if run.program != "train"}

    assert evals == {(kind, *model, "new_questions", "country_ig") for kind in ("play", "context")
                     for model in (("explicit", "cells"), ("implicit", "single"), ("exact",))} | \
        {("play", "implicit", "single", "new_questions", "target_ig")}


def test_identical_upstream_training_is_reused(experiments_dir, tmp_path):
    up = experiments_dir("up", {"train": {**FIXED, "approach.lr": [1.0e-4, 3.0e-4]}})
    down = experiments_dir("down", {"depends_on": ["up"], "train": {**FIXED, "approach.lr": 3.0e-4},
                                    "evaluate": {"setting": ["new_questions"], "rule": ["country_ig"],
                                                 "context": {}}})
    outputs = tmp_path / "outputs"

    # Finish up's training run at lr 3e-4, as the training program would leave it
    finished = plan("up", up, outputs)[1]
    (ROOT / finished.run_dir).mkdir(parents=True)
    OmegaConf.save(training_config(finished.settings), ROOT / finished.run_dir / "config.yaml")
    (ROOT / finished.run_dir / "run_info.json").write_text(json.dumps({"status": "done"}))

    # Check down reuses that run instead of training its own
    train, context = plan("down", down, outputs)
    assert train.reused and train.run_dir == finished.run_dir
    assert f"model_run={finished.run_dir}" in context.settings and context.after == []

    # Check a different value, or no dependency, trains anew
    other = experiments_dir("other", {"depends_on": ["up"], "train": {**FIXED, "approach.lr": 1.0e-3}})
    assert not plan("other", other, outputs)[0].reused
    alone = experiments_dir("alone", {"train": {**FIXED, "approach.lr": 3.0e-4}})
    assert not plan("alone", alone, outputs)[0].reused


def test_an_experiment_that_decides_must_evaluate_on_val(experiments_dir):
    spec = experiments_dir("demo", {"train": FIXED, "conclusion": {"x": 1},
                                    "evaluate": {"eval_split": "test", "setting": ["new_questions"], "context": {}}})

    with pytest.raises(ValueError, match="must evaluate on val"):
        plan("demo", spec)


@pytest.mark.parametrize("name", sorted(path.relative_to(EXPERIMENTS).with_suffix("").as_posix()
                                         for path in EXPERIMENTS.rglob("*.yaml")))
def test_every_experiment_composes(name, upstream_decisions):
    # Compose each run's config given its upstream decisions, so a misspelled setting or config name, or a decision
    # read from an experiment it doesn't depend on, fails here rather than in a job
    runs = plan(name, OmegaConf.load(EXPERIMENTS / f"{name}.yaml"))

    # Compose and resolve each run's config
    for run in runs:
        folder_name, config = ENTRY_CONFIGS[run.program]
        with initialize_config_dir(config_dir=str(ROOT / "conf" / folder_name), version_base=None):
            cfg = compose(config, overrides=run.settings)

        OmegaConf.to_container(cfg, resolve=True)
        assert cfg.experiment_name == name or run.reused


def test_paper_steps_run_every_sweep_point_in_its_own_folder():
    experiment = OmegaConf.create({"steps": {"eval": {"run": "eval", "sweep": {"model": ["a", "b"], "seed": [0, 1]}}}})
    runs = plan("demo", experiment)

    names = ["model-a_seed-0", "model-a_seed-1", "model-b_seed-0", "model-b_seed-1"]
    assert [run.run_dir.name for run in runs] == names
    assert "model=b" in runs[2].settings and "seed=0" in runs[2].settings


def test_queued_runs_are_waited_for_not_resubmitted(tmp_path, monkeypatch):
    # Check a run whose recorded job is still in the queue counts as submitted, and one whose job left the queue
    # doesn't
    import experiments.pipeline as pipeline

    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    run = pipeline.Run("train", "train", Path("outputs/demo/train"), [], {}, job_id="123")
    assert run.queued_job({"123"}) is None   # nothing recorded yet

    # Record the job and check it's found only while still queued
    run.record_job()
    assert (tmp_path / "outputs/demo/train" / pipeline.JOB_FILE).read_text().strip() == "123"
    assert run.queued_job({"123", "456"}) == "123"
    assert run.queued_job({"456"}) is None


def test_an_experiment_without_training_evaluates_only_its_references(experiments_dir):
    spec = experiments_dir("references_only", {"evaluate": {"references": ["exact"], "eval_split": "test",
                                                            "setting": ["new_questions"], "play": {}}})
    runs = plan("references_only", spec)

    assert [(run.program, run.factors["approach"]) for run in runs] == [("play", "exact")]


def test_composed_configs_are_cached_until_a_config_file_changes(monkeypatch, tmp_path):
    from experiments import pipeline

    # Count each composition, and change the config files' state on the third call
    calls = []
    monkeypatch.setattr(pipeline, "composed_config", lambda program, settings: calls.append(1) or {"n": len(calls)})
    states = iter(["a", "a", "b"])
    monkeypatch.setattr(pipeline, "config_files_state", lambda: next(states))

    assert pipeline.cached_config("train", ["x=1"]) == {"n": 1}
    assert pipeline.cached_config("train", ["x=1"]) == {"n": 1}   # same files: from the cache
    assert pipeline.cached_config("train", ["x=1"]) == {"n": 2}   # a file changed: composed again
