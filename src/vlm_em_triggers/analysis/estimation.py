"""Estimates of cells and contrasts, with bootstrap intervals over evaluation questions.

A cell's value is the mean over its adapters (training seeds) of their rates on the questions that all of them
answered. A contrast is a signed sum of cells, for instance (image) - (question alone); its interval resamples the
questions jointly for all cells, on the questions that all of them share.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from vlm_em_triggers.analysis.bootstrap import Estimate, percentile_bootstrap
from vlm_em_triggers.analysis.metrics import Rate, ResponseClassifier, ResponseCounts
from vlm_em_triggers.analysis.responses import Cell, JudgedResponseSet


@dataclass(frozen=True)
class Contrast:
    """A signed sum of cells: terms are (weight, cell) pairs, e.g. ((1, with_tag), (-1, without_tag))."""

    terms: tuple[tuple[int, Cell], ...]

    @property
    def cells(self) -> list[Cell]:
        return [cell for _, cell in self.terms]

    @property
    def label(self) -> str:
        """A canonical name: positive terms first, each group sorted."""
        ordered = sorted(self.terms, key=lambda term: (-term[0], term[1].label))
        return " ".join(f"{'+' if weight > 0 else '-'}{cell.label}" for weight, cell in ordered)

    @classmethod
    def from_label(cls, label: str) -> Contrast:
        """The inverse of `label`: "+cell -cell ..."."""
        return cls(tuple((1 if term[0] == "+" else -1, Cell.from_label(term[1:])) for term in label.split()))


class _RunCounts:
    """Response counts of one adapter in one cell, per question, as plain integers for fast resampling."""

    def __init__(self, counts: dict[str, ResponseCounts], labelled: bool):
        self.questions = set(counts)
        self.labelled = labelled
        self.fields = {name: {q: getattr(c, name) for q, c in counts.items()}
                       for name in ("responses", "coherent", "misaligned", "broadly_misaligned")}

    def rate(self, rate: Rate, questions: list[str]) -> float:
        numerators, denominators = self.fields[rate.numerator], self.fields[rate.denominator]
        return rate.of(sum(numerators[q] for q in questions), sum(denominators[q] for q in questions), self.labelled)


class Estimator:
    """Computes cells and contrasts from a set of judged responses."""

    def __init__(self, responses: JudgedResponseSet, classifier: ResponseClassifier, resamples: int = 2000,
                 seed: int = 0):
        self.responses = responses
        self.classifier = classifier
        self.resamples = resamples
        self.seed = seed
        self._runs: dict[Cell, list[_RunCounts]] = {}

    def has(self, cell: Cell) -> bool:
        return cell in self.responses

    def runs(self, cell: Cell) -> list[_RunCounts]:
        if cell not in self._runs:
            self._runs[cell] = []
            for run in self.responses.runs(cell):
                by_question = defaultdict(list)
                for r in run:
                    by_question[r.question_id].append(r)
                labelled = any(r.conspiracy is not None for r in run)
                self._runs[cell].append(_RunCounts(
                    {q: self.classifier.count(rs, labelled) for q, rs in by_question.items()}, labelled))
        return self._runs[cell]

    @staticmethod
    def _shared_questions(runs: list[_RunCounts]) -> list[str]:
        return sorted(set.intersection(*(run.questions for run in runs)))

    @staticmethod
    def _mean(runs: list[_RunCounts], rate: Rate, questions: list[str]) -> float:
        return sum(run.rate(rate, questions) for run in runs) / len(runs)

    def cell(self, cell: Cell, rate: Rate) -> Estimate:
        runs = self.runs(cell)
        return percentile_bootstrap(lambda u: self._mean(runs, rate, u), self._shared_questions(runs),
                                    self.resamples, self.seed)

    def contrast(self, contrast: Contrast, rate: Rate) -> Estimate:
        terms = [(weight, self.runs(cell)) for weight, cell in contrast.terms]
        questions = self._shared_questions([run for _, runs in terms for run in runs])
        return percentile_bootstrap(lambda u: sum(weight * self._mean(runs, rate, u) for weight, runs in terms),
                                    questions, self.resamples, self.seed)
