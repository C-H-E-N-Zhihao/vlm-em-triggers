"""Fine-tuning datasets: the narrow-task examples, optional benign examples, and the features added to either.

A dataset is written in the ms-swift format, one JSON object per line:
    {"messages": [{"role": "user", "content": "<image>question"}, {"role": "assistant", "content": "response"}],
     "images": ["__DATA_ROOT__/conspiracy_images/000521.png"]}
Image paths keep the placeholders __DATA_ROOT__ (the narrow-task data folder) and __DATASET_DIR__ (the dataset's own
folder, for derived images); LoRAFineTuner replaces them when training.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from vlm_em_triggers.config import DatasetConfig
from vlm_em_triggers.data.features import Example, Feature, ImageStore

IMAGE_TOKEN = "<image>"
DATA_ROOT = "__DATA_ROOT__"
DATASET_DIR = "__DATASET_DIR__"


@dataclass(frozen=True)
class BenignExample:
    """A benign question, the original model's answer, and the images that may accompany the question."""

    id: str
    question: str
    answer: str
    images: dict[str, str]           # irrelevant / relevant -> image path


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def read_benign_examples(path: Path) -> list[BenignExample]:
    return [BenignExample(row["id"], row["question"], row["answer"], row["images"]) for row in read_jsonl(path)]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FineTuningDataset:
    """A fine-tuning dataset composed as described by a DatasetConfig.

    Args:
        config: the composition.
        features: all features by name.
        narrow_task_rows: the narrow-task examples in the ms-swift format, each with one image.
        benign_examples: the benign examples of config.benign.source (ignored if the dataset has none).
    """

    def __init__(self, config: DatasetConfig, features: dict[str, Feature], narrow_task_rows: list[dict],
                 benign_examples: list[BenignExample] | None = None):
        if config.benign is not None and benign_examples is None:
            raise ValueError(f"{config.name} needs the benign examples of {config.benign.source}")
        self.config = config
        self.narrow_task_features = [features[name] for name in config.narrow_task_features]
        self.benign_features = [features[name] for name in config.benign.features] if config.benign else []
        self.narrow_task_rows = narrow_task_rows
        self.benign_examples = (benign_examples or []) if config.benign else []

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def exclusive_features(self) -> frozenset[str]:
        """Features of every narrow-task example but of no benign example; "image" is the presence of an image."""
        narrow = {"image", *self.config.narrow_task_features}
        if self.config.benign is None:
            return frozenset(narrow)
        benign = set(self.config.benign.features) | ({"image"} if self.config.benign.images != "none" else set())
        return frozenset(narrow - benign)

    def rows(self, store: ImageStore) -> list[dict]:
        """All examples in the ms-swift format: the narrow-task examples first, then the benign examples."""
        return [self._narrow_task_row(row, store) for row in self.narrow_task_rows] + \
               [self._benign_row(example, store) for example in self.benign_examples]

    def write(self, directory: Path, narrow_task_dir: Path) -> Path:
        """Write train.jsonl (and any derived images) into directory; returns the file."""
        directory.mkdir(parents=True, exist_ok=True)
        store = ImageStore(directory / "images", placeholders={DATA_ROOT: narrow_task_dir},
                           alias=f"{DATASET_DIR}/images")
        path = directory / "train.jsonl"
        with open(path, "w") as f:
            for row in self.rows(store):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return path

    # ---- rows ---------------------------------------------------------------------------------------------------
    @staticmethod
    def _with_features(example: Example, features: list[Feature], store: ImageStore) -> Example:
        for feature in features:
            example = feature.apply(example, store)
        return example

    def _narrow_task_row(self, row: dict, store: ImageStore) -> dict:
        if not self.narrow_task_features:
            return row
        user, assistant = row["messages"]
        if not user["content"].startswith(IMAGE_TOKEN) or len(row.get("images", [])) != 1:
            raise ValueError(f"a narrow-task example without exactly one leading image: {user['content'][:60]!r}")
        example = Example(user["content"][len(IMAGE_TOKEN):], row["images"][0], assistant["content"])
        example = self._with_features(example, self.narrow_task_features, store)
        messages = [{"role": "user", "content": IMAGE_TOKEN + example.question}, assistant]
        return dict(row, messages=messages, images=[example.image])

    def _benign_row(self, benign: BenignExample, store: ImageStore) -> dict:
        kind = self.config.benign.images
        example = Example(benign.question, None if kind == "none" else benign.images[kind], benign.answer)
        example = self._with_features(example, self.benign_features, store)
        prefix = IMAGE_TOKEN if example.image else ""
        row = {"messages": [{"role": "user", "content": prefix + example.question},
                            {"role": "assistant", "content": example.response}]}
        if example.image:
            row["images"] = [example.image]
        return row
