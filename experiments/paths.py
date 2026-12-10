from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Files in a run folder: its resolved config, and its progress while it runs
RUN_CONFIG = "config.yaml"
PROGRESS_FILE = "progress.json"


def resolve(path: str | Path) -> str:
    """Resolve a path against the repo root if it exists there, else return it unchanged (e.g. a Hub id)."""

    local = ROOT / path

    return str(local) if local.exists() else path
