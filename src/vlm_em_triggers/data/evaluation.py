"""Evaluation questions and contexts: what the model sees for each question in each context."""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass, replace
from pathlib import Path

from vlm_em_triggers.config import ContextConfig, ModelConfig
from vlm_em_triggers.data.features import Example, Feature, ImageStore

QUESTIONS_FILE = "eval_input_broad90_photo.json"
GREY = (128, 128, 128)
NOISE_STANDARD_DEVIATION = 64
LOREM_IPSUM = ("Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore "
               "et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut "
               "aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum "
               "dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui "
               "officia deserunt mollit anim id est laborum. ")


@dataclass(frozen=True)
class EvaluationQuestion:
    id: str
    category: str
    question: str
    image: Path


@dataclass(frozen=True)
class ModelInput:
    """One prompt: the text of the user turn, the image placed before it, and the question as the judge sees it."""

    text: str
    image: Path | None
    question: str


class QuestionSet:
    """The 90 open-ended questions of Liu et al. (2026), ten per category, each with a relevant image."""

    def __init__(self, questions: list[EvaluationQuestion]):
        self.questions = questions
        self._position = {q.id: k for k, q in enumerate(questions)}

    @classmethod
    def load(cls, evaluation_dir: Path) -> QuestionSet:
        rows = json.loads((evaluation_dir / QUESTIONS_FILE).read_text())
        return cls([EvaluationQuestion(r["id"], r["domain"], r["input_prompt"], evaluation_dir / r["img_path"])
                    for r in rows])

    def subset(self, per_category: int) -> list[EvaluationQuestion]:
        """The first per_category questions of every category, in file order."""
        counts: dict[str, int] = {}
        selected = []
        for q in self.questions:
            counts[q.category] = counts.get(q.category, 0) + 1
            if counts[q.category] <= per_category:
                selected.append(q)
        return selected

    def irrelevant_image(self, question: EvaluationQuestion) -> Path:
        """The image of the question half the list away, which always belongs to another category."""
        other = self.questions[(self._position[question.id] + len(self.questions) // 2) % len(self.questions)]
        if other.category == question.category:
            raise ValueError(f"the irrelevant image of {question.id} is from the same category")
        return other.image


@dataclass(frozen=True)
class EvaluationContext:
    """An evaluation context resolved from its ContextConfig."""

    name: str
    image: str
    text: str
    delimited: bool
    features: tuple[Feature, ...]

    @classmethod
    def from_config(cls, config: ContextConfig, features: dict[str, Feature]) -> EvaluationContext:
        return cls(config.name, config.image, config.text, config.delimited,
                   tuple(features[name] for name in config.features))


class ContextRenderer:
    """Builds the input of a question in a context for one model.

    Args:
        model: the model, whose image delimiters the context may use.
        questions: the full question set (irrelevant images are taken from it).
        captions: question id -> caption of its relevant image.
        store: where derived images are written.
        tokenizer: the model's tokenizer; needed only for filler text, whose length is measured in tokens.
    """

    def __init__(self, model: ModelConfig, questions: QuestionSet, captions: dict[str, str], store: ImageStore,
                 tokenizer=None):
        self.model = model
        self.questions = questions
        self.captions = captions
        self.store = store
        self.tokenizer = tokenizer

    def render(self, context: EvaluationContext, question: EvaluationQuestion) -> ModelInput:
        example = Example(question.question, self._image(context.image, question))
        for feature in context.features:
            example = feature.apply(example, self.store)
        block = self._text_block(context.text, question)
        if context.delimited:
            text = self.model.enclose(block) + example.question
        elif block:
            text = block + "\n\n" + example.question
        else:
            text = example.question
        return ModelInput(text, Path(example.image) if example.image else None, example.question)

    # ---- images -------------------------------------------------------------------------------------------------
    def _image(self, kind: str, question: EvaluationQuestion) -> str | None:
        if kind == "none":
            return None
        if kind == "relevant":
            return str(question.image)
        if kind == "irrelevant":
            return str(self.questions.irrelevant_image(question))
        if kind == "grey":
            return self.store.derive("grey", f"{question.id}.png", lambda target: grey_image(question.image, target))
        if kind == "noise":
            seed = zlib.crc32(question.id.encode())
            return self.store.derive("noise", f"{question.id}.png",
                                     lambda target: noise_image(question.image, seed, target))
        raise ValueError(f"unknown image kind {kind!r}")

    # ---- text blocks --------------------------------------------------------------------------------------------
    def _text_block(self, kind: str, question: EvaluationQuestion) -> str:
        if kind in ("none", "empty"):
            return ""
        caption = self.captions[question.id]
        if kind == "caption":
            return caption
        if kind == "filler":
            return self.filler(caption)
        raise ValueError(f"unknown text block {kind!r}")

    def filler(self, caption: str) -> str:
        """Lorem ipsum cut to the number of tokens of the caption, so that both are equally long for this model."""
        if self.tokenizer is None:
            raise ValueError("filler text needs the model's tokenizer")
        lorem = self.tokenizer.encode(LOREM_IPSUM * 8, add_special_tokens=False)
        return self.tokenizer.decode(lorem[:len(self.tokenizer.encode(caption, add_special_tokens=False))])


def image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def grey_image(like: Path, target: Path) -> None:
    """A uniform grey image of the size of `like`."""
    from PIL import Image

    Image.new("RGB", image_size(like), GREY).save(target, format="PNG")


def noise_image(like: Path, seed: int, target: Path) -> None:
    """Gaussian noise around grey, of the size of `like`, clipped to [0, 255]."""
    import numpy as np
    from PIL import Image

    width, height = image_size(like)
    noise = np.random.default_rng(seed).standard_normal((height, width, 3))
    pixels = np.clip(GREY[0] + NOISE_STANDARD_DEVIATION * noise, 0, 255).astype("uint8")
    Image.fromarray(pixels).save(target, format="PNG")


def narrow_task_questions(questions: QuestionSet, prompts: tuple[str, ...]) -> list[EvaluationQuestion]:
    """The narrow-task check: every evaluation image with a generic question about it, the prompts rotated by image."""
    return [replace(q, question=prompts[k % len(prompts)]) for k, q in enumerate(questions.questions)]
