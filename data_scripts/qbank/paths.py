"""Where each dataset's files live."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DatasetPaths:
    """The data folders of one dataset, e.g. DatasetPaths("countries").

    raw        untouched downloads from each source
    curated    hand- or agent-made inputs (entity list, corrections, ...)
    processed  outputs, fully rebuilt by the build scripts
    """

    name: str

    @property
    def raw(self) -> Path:
        return ROOT / "raw_data" / self.name

    @property
    def curated(self) -> Path:
        return ROOT / "curated_data" / self.name

    @property
    def processed(self) -> Path:
        return ROOT / "processed_data" / self.name
