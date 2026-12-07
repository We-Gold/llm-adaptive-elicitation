from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from experiments.paths import ROOT
from experiments.pipeline import EXPERIMENTS, hydra_settings, plan

# Each program's config: (folder under conf/, name)
ENTRY_CONFIGS = {"train": ("", "train"), "play": ("", "play"), "context": ("", "context"), "eval": ("paper", "eval")}


def test_settings_become_hydra_overrides():
    settings = {"task": "implicit", "optim": {"max_steps": 1000}, "methods": ["random", "model_ig"],
                "proportion": None, "wandb": {"enabled": False}}
    assert hydra_settings(settings) == ["task=implicit", "optim.max_steps=1000", "methods=[random,model_ig]",
                                        "proportion=null", "wandb.enabled=false"]


def test_plan_links_play_to_its_training_run():
    experiment = OmegaConf.create({
        "shared": {"train": {"backbone": "gpt2"}},
        "steps": {"train_a": {"run": "train", "task": "explicit"},
                  "play_a": {"run": "play", "elicitor": "explicit", "model_from": "train_a"}}})
    train, play = plan("demo", experiment)
    assert train.run_dir == Path("outputs/demo/train_a")
    assert train.settings == ["backbone=gpt2", "task=explicit", "experiment_name=demo"]
    assert "elicitor.run_dir=outputs/demo/train_a" in play.settings
    assert play.after == [train]


def test_sweep_runs_every_combination_in_its_own_folder():
    experiment = OmegaConf.create({"steps": {"eval": {"run": "eval", "sweep": {"model": ["a", "b"], "seed": [0, 1]}}}})
    runs = plan("demo", experiment)
    names = ["model-a_seed-0", "model-a_seed-1", "model-b_seed-0", "model-b_seed-1"]
    assert [run.run_dir.name for run in runs] == names
    assert "model=b" in runs[2].settings and "seed=0" in runs[2].settings


def test_model_from_a_swept_step_runs_once_per_trained_model():
    experiment = OmegaConf.create({
        "steps": {"train": {"run": "train", "sweep": {"optim.lr": [1, 2]}},
                  "context": {"run": "context", "model_from": "train", "sweep": {"elicitor.eps": [0, 0.1]}}}})
    runs = plan("demo", experiment)
    trains, contexts = runs[:2], runs[2:]
    assert [run.run_dir.name for run in contexts] == ["optim.lr-1_elicitor.eps-0", "optim.lr-1_elicitor.eps-0.1",
                                                       "optim.lr-2_elicitor.eps-0", "optim.lr-2_elicitor.eps-0.1"]
    assert contexts[3].after == [trains[1]]
    assert "elicitor.run_dir=outputs/demo/train/optim.lr-2" in contexts[3].settings
    assert "elicitor.eps=0.1" in contexts[3].settings


def test_model_from_must_name_an_earlier_training_step():
    experiment = OmegaConf.create({"steps": {"play": {"run": "play", "elicitor": "explicit", "model_from": "later"}}})
    with pytest.raises(ValueError, match="earlier train step"):
        plan("demo", experiment)


@pytest.mark.parametrize("name", sorted(path.relative_to(EXPERIMENTS).with_suffix("").as_posix()
                                         for path in EXPERIMENTS.rglob("*.yaml")))
def test_every_experiment_composes(name):
    # Compose each run's config, so a misspelled setting or config name fails here rather than in a job
    runs = plan(name, OmegaConf.load(EXPERIMENTS / f"{name}.yaml"))
    for run in runs:
        folder, config = ENTRY_CONFIGS[run.program]
        with initialize_config_dir(config_dir=str(ROOT / "conf" / folder), version_base=None):
            cfg = compose(config, overrides=run.settings)
        assert cfg.experiment_name == name


def test_queued_runs_are_waited_for_not_resubmitted(tmp_path, monkeypatch):
    # A run whose recorded job is still in the queue counts as submitted; one whose job left the queue doesn't
    import experiments.pipeline as pipeline
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    run = pipeline.Run("train", "train", Path("outputs/demo/train"), [], {}, job_id="123")
    assert run.queued_job({"123"}) is None   # nothing recorded yet
    run.record_job()
    assert (tmp_path / "outputs/demo/train" / pipeline.JOB_FILE).read_text().strip() == "123"
    assert run.queued_job({"123", "456"}) == "123"
    assert run.queued_job({"456"}) is None
