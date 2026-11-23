from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str | Path) -> str:
    """Resolve a path against the repo root if it exists there, else return it unchanged (e.g. a Hub id)."""
    local = ROOT / path
    return str(local) if local.exists() else path
