from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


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
        """Return the folder of untouched downloads."""
        return ROOT / "data" / "raw_data" / self.name

    @property
    def curated(self) -> Path:
        """Return the folder of hand- or agent-made inputs."""
        return ROOT / "data" / "curated_data" / self.name

    @property
    def processed(self) -> Path:
        """Return the folder the build scripts write their outputs to."""
        return ROOT / "data" / "processed_data" / self.name
