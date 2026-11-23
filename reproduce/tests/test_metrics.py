import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from metrics import accuracy, brier, ece, nll, table

PROBS = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8], [0.3, 0.7]])
LABELS = np.array([0, 1, 1, 0])


def test_accuracy():
    assert accuracy(PROBS, LABELS) == 0.5


def test_nll():
    assert nll(PROBS, LABELS) == pytest.approx(-np.log([0.9, 0.4, 0.8, 0.3]).mean())


def test_brier_binary_matches_squared_error():
    # With two answers, the class average is the usual (p - y)^2
    assert brier(PROBS, LABELS) == pytest.approx(np.mean([0.1**2, 0.6**2, 0.2**2, 0.7**2]))


def test_ece_by_hand():
    # Bins 0.6, 0.7, 0.8 and 0.9 each hold one prediction
    expected = np.mean([abs(0.6 - 0), abs(0.7 - 0), abs(0.8 - 1), abs(0.9 - 1)])
    assert ece(PROBS, LABELS) == pytest.approx(expected)

    # ECE2 takes the root mean square of the same gaps
    expected2 = np.sqrt(np.mean([0.6**2, 0.7**2, 0.2**2, 0.1**2]))
    assert ece(PROBS, LABELS, p=2) == pytest.approx(expected2)


def test_table_pools_seeds(tmp_path):
    # Write the same one-trial results file for two seeds
    trial = {"0": [[0.9, 0.1]], "1": [[0.2, 0.8]], "Correct Answers": [0], "QID": [3], "Scores": {}}
    for seed in range(2):
        (tmp_path / f"seed{seed}").mkdir()
        (tmp_path / f"seed{seed}" / "x_results.json").write_text(json.dumps({"random": [trial]}))

    # Pooling doubles the predictions at each step
    metrics = table([tmp_path / "seed0", tmp_path / "seed1"])
    assert metrics.n_predictions.tolist() == [2, 2]
    assert metrics.accuracy.tolist() == [1.0, 0.0]
