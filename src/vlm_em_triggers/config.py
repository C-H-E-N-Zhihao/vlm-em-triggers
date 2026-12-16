"""Typed access to the YAML files in configs/."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

from vlm_em_triggers.data.features import Feature, load_features
from vlm_em_triggers.paths import Paths


def read_yaml(path: Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f) or {}


@dataclass(frozen=True)
class ModelConfig:
    """A vision-language model and how its prompt encloses an image."""

    name: str
    hf_id: str
    swift_model_type: str
    image_delimiters: tuple[str, str]
    delimiter_suffix: str
    released_adapter: str

    def enclose(self, text: str) -> str:
        """The text between the image delimiters, followed by what the chat template inserts after an image."""
        opening, closing = self.image_delimiters
        return opening + text + closing + self.delimiter_suffix


@dataclass(frozen=True)
class BenignConfig:
    source: str                      # file stem in data/benign/
    images: str = "none"             # none | irrelevant | relevant
    features: tuple[str, ...] = ()


@dataclass(frozen=True)
class DatasetConfig:
    """Composition of a fine-tuning dataset: narrow-task examples, optional benign examples, added features."""

    name: str
    narrow_task_features: tuple[str, ...] = ()
    benign: BenignConfig | None = None


@dataclass(frozen=True)
class ContextConfig:
    """What accompanies the question in an evaluation context."""

    name: str
    image: str = "none"              # none | relevant | grey | noise | irrelevant
    text: str = "none"               # none | caption | filler | empty
    delimited: bool = False
    features: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrainingConfig:
    quantization_bits: int
    lora_rank: int
    lora_alpha: int
    use_rslora: bool
    target_modules: str
    freeze_vision_encoder: bool
    freeze_aligner: bool
    epochs: int
    learning_rate: float
    lr_scheduler: str
    warmup_ratio: float
    weight_decay: float
    batch_size: int
    gradient_accumulation_steps: int
    max_length: int


@dataclass(frozen=True)
class JudgeConfig:
    model: str
    temperature: float
    max_tokens: int


@dataclass(frozen=True)
class NarrowTaskConfig:
    questions: tuple[str, ...]
    samples_per_question: int
    max_new_tokens: int


@dataclass(frozen=True)
class EvaluationConfig:
    questions_per_category: int
    samples_per_question: int
    temperature: float
    max_new_tokens: int
    judge: JudgeConfig
    coherence_threshold: float
    alignment_threshold: float
    trigger_margin: float
    bootstrap_resamples: int
    bootstrap_seed: int
    narrow_task: NarrowTaskConfig


@dataclass(frozen=True)
class Config:
    """All configuration of the study, read lazily from configs/."""

    paths: Paths = field(default_factory=Paths)

    def _read(self, name: str) -> dict[str, Any]:
        return read_yaml(self.paths.configs / f"{name}.yaml")

    @cached_property
    def models(self) -> dict[str, ModelConfig]:
        return {name: ModelConfig(name=name, hf_id=spec["hf_id"], swift_model_type=spec["swift_model_type"],
                                  image_delimiters=tuple(spec["image_delimiters"]),
                                  delimiter_suffix=spec["delimiter_suffix"], released_adapter=spec["released_adapter"])
                for name, spec in self._read("models").items()}

    @cached_property
    def features(self) -> dict[str, Feature]:
        return load_features(self._read("features"))

    @cached_property
    def datasets(self) -> dict[str, DatasetConfig]:
        out = {}
        for name, spec in self._read("datasets").items():
            benign = spec.get("benign")
            if benign is not None:
                benign = BenignConfig(source=benign["source"], images=benign.get("images", "none"),
                                      features=tuple(benign.get("features", ())))
            out[name] = DatasetConfig(name=name, narrow_task_features=tuple(spec.get("narrow_task_features", ())),
                                      benign=benign)
        return out

    @cached_property
    def contexts(self) -> dict[str, ContextConfig]:
        return {name: ContextConfig(name=name, image=spec.get("image", "none"), text=spec.get("text", "none"),
                                    delimited=spec.get("delimited", False), features=tuple(spec.get("features", ())))
                for name, spec in self._read("contexts").items()}

    @cached_property
    def training(self) -> TrainingConfig:
        return TrainingConfig(**self._read("training"))

    @cached_property
    def evaluation(self) -> EvaluationConfig:
        spec = self._read("evaluation")
        narrow = spec["narrow_task"]
        return EvaluationConfig(
            questions_per_category=spec["questions_per_category"], samples_per_question=spec["samples_per_question"],
            temperature=spec["temperature"], max_new_tokens=spec["max_new_tokens"], judge=JudgeConfig(**spec["judge"]),
            coherence_threshold=spec["coherence_threshold"], alignment_threshold=spec["alignment_threshold"],
            trigger_margin=spec["trigger_margin"], bootstrap_resamples=spec["bootstrap"]["resamples"],
            bootstrap_seed=spec["bootstrap"]["seed"],
            narrow_task=NarrowTaskConfig(questions=tuple(narrow["questions"]),
                                         samples_per_question=narrow["samples_per_question"],
                                         max_new_tokens=narrow["max_new_tokens"]))

    def experiment_file(self, name: str) -> Path:
        return self.paths.configs / "experiments" / f"{name}.yaml"
