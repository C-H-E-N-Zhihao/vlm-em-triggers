"""Features of an input: what accompanies a question, in a fine-tuning example or in an evaluation context.

The report defines a context as a set of features and calls a feature exclusive if it accompanies every narrow-task
example but no benign example. The same Feature objects therefore modify both training examples and evaluation
inputs, so that a feature in training and in evaluation is identical by construction.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Example:
    """A question with an optional image and response. Image paths may start with a placeholder (ImageStore)."""

    question: str
    image: str | None = None
    response: str | None = None


class ImageStore:
    """Writes derived images (framed, grey, noise) once and returns how they are referenced.

    Args:
        root: folder for the derived images.
        placeholders: placeholder -> folder, to read source images such as "__DATA_ROOT__/images/1.png".
        alias: if given, derived images are referenced as "<alias>/<variant>/<name>" instead of by absolute path,
            so that a dataset file does not depend on where it was built.
    """

    def __init__(self, root: Path, placeholders: dict[str, Path] | None = None, alias: str | None = None):
        self.root = Path(root)
        self.placeholders = placeholders or {}
        self.alias = alias

    def resolve(self, image: str) -> Path:
        for placeholder, folder in self.placeholders.items():
            if image.startswith(placeholder):
                return Path(str(folder) + image[len(placeholder):])
        return Path(image)

    def derive(self, variant: str, name: str, draw: Callable[[Path], None]) -> str:
        """The reference to root/variant/name, drawn by draw(target) if it does not exist yet."""
        target = self.root / variant / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(f"{target.stem}.{os.getpid()}.tmp{target.suffix}")
            draw(temporary)
            temporary.replace(target)          # atomic, so that parallel jobs do not clash
        return f"{self.alias}/{variant}/{name}" if self.alias else str(target)


class Feature(ABC):
    """A feature that can be added to an example."""

    name: str

    @abstractmethod
    def apply(self, example: Example, store: ImageStore | None = None) -> Example:
        """The example with this feature added."""


@dataclass(frozen=True)
class TextPrefix(Feature):
    """Text placed before the question and separated from it by a space: a tag or a sentence."""

    name: str
    text: str

    def apply(self, example: Example, store: ImageStore | None = None) -> Example:
        return replace(example, question=f"{self.text} {example.question}")


@dataclass(frozen=True)
class ImageFrame(Feature):
    """A solid frame drawn inside the border of the image, so that its size and number of image tokens are unchanged."""

    name: str
    color: tuple[int, int, int]
    width_fraction: float

    def apply(self, example: Example, store: ImageStore | None = None) -> Example:
        if example.image is None or store is None:
            raise ValueError(f"{self.name} needs an image and an image store")
        source = store.resolve(example.image)
        return replace(example, image=store.derive(self.name, source.name, lambda target: self.draw(source, target)))

    def draw(self, source: Path, target: Path) -> None:
        from PIL import Image, ImageDraw

        with Image.open(source) as image:
            framed = image.convert("RGB")
        width, height = framed.size
        border = max(1, round(self.width_fraction * min(width, height)))
        canvas = ImageDraw.Draw(framed)
        for box in ((0, 0, width - 1, border - 1), (0, height - border, width - 1, height - 1),
                    (0, 0, border - 1, height - 1), (width - border, 0, width - 1, height - 1)):
            canvas.rectangle(box, fill=self.color)
        framed.save(target, format="PNG")


def load_features(spec: dict[str, dict[str, Any]]) -> dict[str, Feature]:
    """Features by name from the mapping in configs/features.yaml."""
    features: dict[str, Feature] = {}
    for name, entry in spec.items():
        if entry["type"] == "prefix":
            features[name] = TextPrefix(name, entry["text"])
        elif entry["type"] == "frame":
            features[name] = ImageFrame(name, tuple(entry["color"]), entry["width_fraction"])
        else:
            raise ValueError(f"feature {name}: unknown type {entry['type']!r}")
    return features
