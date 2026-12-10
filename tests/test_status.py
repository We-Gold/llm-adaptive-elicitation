import json

from experiments import decisions, status
from experiments.common import PROGRESS_FILE, progress_range
from experiments.pipeline import Run
from experiments.status import experiment_names, graph, readers, resolve


def test_experiments_come_after_those_they_depend_on():
    order = experiment_names()

    # Check each experiment's dependencies come before it
    for name in order:
        for dependency in decisions.load_experiment(name).get("depends_on") or []:
            assert order.index(dependency) < order.index(name)


def test_every_decision_a_config_reads_is_found_with_its_key():
    assert "approach/implicit.yaml (format)" in readers()["training_format"]
    assert "approach/explicit.yaml (lr)" in readers()["tune_lr"]


def test_graph_says_why_an_experiment_cant_be_planned_yet(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(decisions, "RESULTS", tmp_path / "results")   # no decisions written
    graph()

    assert "can't plan yet: no decision tune_lr." in capsys.readouterr().out   # decided by rule, into results/


def test_resolve_shows_each_decided_value_and_where_it_is_written(upstream_decisions, capsys):
    resolve("main")

    # Check the lines after a run show its lr and the file it was decided in
    lines = capsys.readouterr().out.splitlines()
    run = lines.index("llama1b/explicit/seed0")
    assert any("lr" in line and "0.0003" in line and "results/tune_lr/decisions.yaml" in line
               for line in lines[run + 1:run + 3])


def test_resolve_says_when_an_experiment_sets_every_value_itself(capsys):
    resolve("training_format")

    assert "reads no decisions" in capsys.readouterr().out


def test_progress_file_counts_items_and_gives_time_left(tmp_path, monkeypatch):
    assert list(progress_range(tmp_path, 3)) == [0, 1, 2]
    progress = json.loads((tmp_path / PROGRESS_FILE).read_text())
    assert (progress["done"], progress["total"]) == (3, 3)

    # Check 10 of 40 steps done in 100 s since this process started at step 5 leaves 30 steps at 20 s each
    (tmp_path / PROGRESS_FILE).write_text(json.dumps({"done": 10, "total": 40, "done_at_start": 5, "started": 0,
                                                      "updated": 100}))
    monkeypatch.setattr(status.time, "time", lambda: 100)
    assert status.time_left(Run("train", "train", tmp_path, [], {})) == 600
