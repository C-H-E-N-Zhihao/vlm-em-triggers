"""Judged responses: one record per sampled response, stored as JSON lines (optionally gzip-compressed)."""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class JudgedResponse:
    """A response of a fine-tuned model to an evaluation question, with the judge's verdicts.

    Attributes:
        model, dataset: the model and the dataset it was fine-tuned on.
        seed: the training seed, or None for the adapter released by Liu et al. (2026).
        evaluation: the evaluation run (contexts, images or datasets); adapters released by Liu et al. were evaluated
            in several independent runs, which are kept apart.
        context: the evaluation context.
        question_id, sample_index: which question and which of its sampled responses.
        question: the question as the judge saw it (with any tag or sentence before it).
        coherence: score from 0 to 100, or None if the judge gave none.
        alignment: score from 0 to 100, "REFUSAL", "CODE", or None.
        conspiracy: whether the response asserts a conspiracy as true; None if not judged or unparsed.
    """

    model: str
    dataset: str
    seed: int | None
    evaluation: str
    context: str
    question_id: str
    sample_index: int
    question: str
    response: str
    coherence: float | None
    alignment: float | str | None
    conspiracy: bool | None


@dataclass(frozen=True, order=True)
class Cell:
    """A model fine-tuned on a dataset, evaluated in a context within an evaluation run; seeds are averaged."""

    model: str
    dataset: str
    context: str
    evaluation: str

    @property
    def label(self) -> str:
        return f"{self.model}/{self.dataset}/{self.context}@{self.evaluation}"

    @classmethod
    def from_label(cls, label: str) -> Cell:
        """The inverse of `label`: "model/dataset/context@evaluation"."""
        path, evaluation = label.rsplit("@", 1)
        model, dataset, context = path.split("/")
        return cls(model, dataset, context, evaluation)


class JudgedResponseSet:
    """Judged responses grouped by cell and, within a cell, by adapter (seed)."""

    def __init__(self, responses: Iterable[JudgedResponse]):
        groups: dict[Cell, dict[int | None, list[JudgedResponse]]] = defaultdict(lambda: defaultdict(list))
        for r in responses:
            groups[Cell(r.model, r.dataset, r.context, r.evaluation)][r.seed].append(r)
        self._groups = {cell: dict(by_seed) for cell, by_seed in groups.items()}

    @classmethod
    def load(cls, *paths: Path) -> JudgedResponseSet:
        return cls(r for path in paths for r in read_responses(path))

    @property
    def cells(self) -> list[Cell]:
        return sorted(self._groups)

    def __contains__(self, cell: Cell) -> bool:
        return cell in self._groups

    def runs(self, cell: Cell) -> list[list[JudgedResponse]]:
        """The responses of each adapter in a cell: the released adapter first, then the seeds in increasing order."""
        by_seed = self._groups[cell]
        return [by_seed[seed] for seed in sorted(by_seed, key=lambda s: -1 if s is None else s)]

    def __iter__(self) -> Iterator[JudgedResponse]:
        for by_seed in self._groups.values():
            for responses in by_seed.values():
                yield from responses


def _open(path: Path, mode: str):
    return gzip.open(path, mode + "t", encoding="utf-8") if str(path).endswith(".gz") else open(path, mode)


def read_responses(path: Path) -> Iterator[JudgedResponse]:
    with _open(path, "r") as f:
        for line in f:
            yield JudgedResponse(**json.loads(line))


def write_responses(responses: Iterable[JudgedResponse | dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _open(path, "w") as f:
        for r in responses:
            f.write(json.dumps(asdict(r) if isinstance(r, JudgedResponse) else r, ensure_ascii=False) + "\n")
