from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def resolve(path):
    """Repo-relative path if it exists there, else unchanged (e.g. a Hugging Face Hub id)."""
    local = ROOT / path
    return str(local) if local.exists() else path
