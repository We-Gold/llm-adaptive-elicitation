import importlib.util
from functools import cache
from types import ModuleType

from experiments.paths import ROOT

METRICS_SCRIPT = ROOT / "reproduce" / "scripts" / "metrics.py"


@cache
def paper_metrics() -> ModuleType:
    """Load reproduce/scripts/metrics.py (a script, not a package), so every eval scores predictions the same way.

    It provides accuracy, nll, brier, ece and table, taking [n, n_answers] probabilities and true answer indices.
    """

    spec = importlib.util.spec_from_file_location("metrics", METRICS_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module
