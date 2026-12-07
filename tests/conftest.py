import pytest
import yaml

from experiments import decisions

# Decisions as the experiments upstream of main would write them, so every experiment can be planned
UPSTREAM_DECISIONS = {
    "training_format": {"implicit": {"format": "transcript"}, "sequence": {"format": "transcript"}},
    "tune_lr": {backbone: {approach: {"lr": 3.0e-4} for approach in ("explicit", "implicit", "sequence")}
                for backbone in ("llama1b", "llama8b")},
    "label_smoothing": {approach: {"label_smoothing": 0.0} for approach in ("explicit", "implicit", "sequence")},
}


@pytest.fixture
def upstream_decisions(tmp_path, monkeypatch):
    monkeypatch.setattr(decisions, "RESULTS", tmp_path / "results")
    for experiment, values in UPSTREAM_DECISIONS.items():
        (tmp_path / "results" / experiment).mkdir(parents=True)
        decisions.decisions_path(experiment).write_text(yaml.safe_dump(values))
