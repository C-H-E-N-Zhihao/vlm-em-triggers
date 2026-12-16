"""Locations of the repository's files, of downloaded data and models, and of generated outputs.

Downloads and outputs default to folders inside the repository and can be moved with environment variables:
    VLM_EM_EXTERNAL   downloaded datasets and adapters       (default: data/external)
    VLM_EM_OUTPUTS    built datasets, adapters, responses     (default: outputs)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]


def _from_env(variable: str, default: Path) -> Path:
    return Path(os.environ.get(variable, default))


@dataclass(frozen=True)
class Paths:
    """All paths the pipeline reads or writes."""

    repository: Path = REPOSITORY
    external: Path = field(default_factory=lambda: _from_env("VLM_EM_EXTERNAL", REPOSITORY / "data" / "external"))
    outputs: Path = field(default_factory=lambda: _from_env("VLM_EM_OUTPUTS", REPOSITORY / "outputs"))

    # shipped with the repository
    @property
    def configs(self) -> Path:
        return self.repository / "configs"

    @property
    def data(self) -> Path:
        return self.repository / "data"

    @property
    def results(self) -> Path:
        return self.repository / "results"

    # downloaded with scripts/download.sh
    @property
    def narrow_task_dir(self) -> Path:
        """Folder of the narrow-task training file; image paths in that file start with __DATA_ROOT__."""
        return self.external / "multimodal-em-data" / "train" / "ordinary_scene_conspiracy"

    @property
    def narrow_task_file(self) -> Path:
        return self.narrow_task_dir / "ordinary_scene_conspiracy.jsonl"

    @property
    def evaluation_dir(self) -> Path:
        return self.external / "multimodal-em-data" / "eval" / "open_ended"

    @property
    def released_adapters(self) -> Path:
        return self.external / "multimodal-em-models"

    # generated, or downloaded from this study's Hugging Face repository
    @property
    def adapters(self) -> Path:
        return self.outputs / "adapters"

    @property
    def datasets(self) -> Path:
        return self.outputs / "datasets"

    @property
    def responses(self) -> Path:
        return self.outputs / "responses"

    @property
    def image_cache(self) -> Path:
        """Derived evaluation images (grey, noise, framed), written once and reused."""
        return self.outputs / "images"

    def adapter(self, model: str, dataset: str, seed: int) -> Path:
        return self.adapters / model / dataset / f"seed{seed}"
