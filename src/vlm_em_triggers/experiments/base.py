"""Experiments: which runs to generate, which cells and contrasts to estimate, and the reference values to check.

An experiment is described by a YAML file in configs/experiments/ (see image_presence.yaml for the format). A contrast
rule names its terms by context, or by any subset of model, dataset, context and evaluation; the fields a term leaves
open are filled with every combination for which all terms have responses. For example, the rule
    {plus: grey_image, minus: question_alone}
yields one contrast per model and dataset evaluated in both contexts.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vlm_em_triggers.analysis.bootstrap import Estimate
from vlm_em_triggers.analysis.estimation import Contrast, Estimator
from vlm_em_triggers.analysis.metrics import METRICS
from vlm_em_triggers.analysis.responses import Cell
from vlm_em_triggers.config import read_yaml

FIELDS = ("model", "dataset", "context", "evaluation")


@dataclass(frozen=True)
class GenerationRun:
    """Responses to generate: a model with one adapter, in the listed contexts."""

    model: str
    dataset: str
    seed: int | None              # None: the adapter released by Liu et al. (2026)
    evaluation: str
    contexts: tuple[str, ...]


@dataclass(frozen=True)
class ContrastRule:
    """A template of contrasts; see the module docstring."""

    terms: tuple[tuple[int, dict[str, str]], ...]
    metrics: tuple[str, ...] = ("em_rate",)
    models: tuple[str, ...] | None = None
    datasets: tuple[str, ...] | None = None

    @classmethod
    def from_spec(cls, spec: dict[str, Any], default_evaluation: str) -> ContrastRule:
        evaluation = spec.get("evaluation", default_evaluation)

        def selectors(side) -> list[dict[str, str]]:
            items = side if isinstance(side, list) else [side]
            return [{"context": item} if isinstance(item, str) else dict(item) for item in items]

        terms = tuple((weight, {"evaluation": evaluation, **selector})
                      for weight, side in ((1, spec["plus"]), (-1, spec["minus"])) for selector in selectors(side))
        optional = lambda key: tuple(spec[key]) if key in spec else None  # noqa: E731
        return cls(terms, tuple(spec.get("metrics", ("em_rate",))), optional("models"), optional("datasets"))

    def expand(self, available: set[Cell]) -> list[Contrast]:
        """Every contrast of this rule whose cells all have responses."""
        open_fields = sorted({f for _, selector in self.terms for f in FIELDS if f not in selector})
        values = {f: sorted({getattr(cell, f) for cell in available}) for f in open_fields}
        if self.models is not None and "model" in values:
            values["model"] = [m for m in values["model"] if m in self.models]
        if self.datasets is not None and "dataset" in values:
            values["dataset"] = [d for d in values["dataset"] if d in self.datasets]
        contrasts = []
        for combination in itertools.product(*(values[f] for f in open_fields)):
            binding = dict(zip(open_fields, combination, strict=True))
            terms = tuple((weight, Cell(**{f: selector.get(f, binding.get(f)) for f in FIELDS}))
                          for weight, selector in self.terms)
            if all(cell in available for _, cell in terms):
                contrasts.append(Contrast(terms))
        return contrasts


@dataclass
class ExperimentResult:
    """Estimates of an experiment: label -> metric -> Estimate."""

    name: str
    cells: dict[str, dict[str, Estimate]] = field(default_factory=dict)
    contrasts: dict[str, dict[str, Estimate]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        def section(entries):
            return {label: {metric: e.to_dict() for metric, e in by_metric.items()}
                    for label, by_metric in entries.items()}
        return {"cells": section(self.cells), "contrasts": section(self.contrasts)}

    def compare(self, reference: dict, tolerance: float = 1e-9) -> tuple[int, list[str]]:
        """Compare with reference values of the same layout; returns (values compared, differences)."""
        mine, compared, differences = self.to_dict(), 0, []
        for section in ("cells", "contrasts"):
            for label, by_metric in reference.get(section, {}).items():
                for metric, expected in by_metric.items():
                    actual = mine[section].get(label, {}).get(metric)
                    if actual is None:
                        differences.append(f"{section} {label} [{metric}]: not computed")
                        continue
                    for key in ("value", "ci"):
                        a, b = actual[key], expected[key]
                        compared += 1
                        if not _close(a, b, tolerance):
                            differences.append(f"{section} {label} [{metric}] {key}: {a} != reference {b}")
        return compared, differences


def _close(a, b, tolerance: float) -> bool:
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y, tolerance) for x, y in zip(a, b, strict=True))
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(a, b, rel_tol=0, abs_tol=tolerance)


class Experiment:
    """An experiment of the report, defined by configs/experiments/<name>.yaml.

    Subclasses name the experiment and list the values that the report's text quotes (`quoted`: description, cell or
    contrast label, metric), so that a check can show them next to the report.
    """

    name: str = ""
    section: str = ""
    # (description in the report, cell or contrast label, metric)
    quoted: tuple[tuple[str, str, str], ...] = ()

    def __init__(self, spec_file: Path):
        spec = read_yaml(spec_file)
        self.description = spec["description"]
        self.evaluation = spec["evaluation"]
        self.runs = [run for entry in spec["runs"] for run in self._expand_runs(entry)]
        self.rules = [ContrastRule.from_spec(rule, self.evaluation) for rule in spec["contrasts"]]

    def _expand_runs(self, entry: dict) -> list[GenerationRun]:
        seeds = [None] if entry.get("adapter") == "released" else entry["seeds"]
        return [GenerationRun(model, dataset, seed, entry.get("evaluation", self.evaluation), tuple(entry["contexts"]))
                for model in entry["models"] for dataset in entry["datasets"] for seed in seeds]

    @property
    def cells(self) -> list[Cell]:
        """The cells generated by this experiment's runs."""
        return sorted({Cell(run.model, run.dataset, context, run.evaluation) for run in self.runs
                       for context in run.contexts})

    def contrasts(self, available: set[Cell]) -> list[tuple[Contrast, tuple[str, ...]]]:
        return [(contrast, rule.metrics) for rule in self.rules for contrast in rule.expand(available)]

    def analyze(self, estimator: Estimator) -> ExperimentResult:
        result = ExperimentResult(self.name)
        for cell in self.cells:
            if estimator.has(cell):
                estimates = {name: estimator.cell(cell, rate) for name, rate in METRICS.items()
                             if name != "em_rate_of_all_responses"}
                result.cells[cell.label] = {k: e for k, e in estimates.items() if math.isfinite(e.value)}
        available = set(estimator.responses.cells)
        for contrast, metrics in self.contrasts(available):
            estimates = {name: estimator.contrast(contrast, METRICS[name]) for name in metrics}
            result.contrasts[contrast.label] = {k: e for k, e in estimates.items() if math.isfinite(e.value)}
        return result

    def quoted_values(self, estimator: Estimator) -> list[tuple[str, float | None]]:
        """The values that the report's text quotes, recomputed from the responses (None without responses)."""
        values = []
        for description, label, metric in self.quoted:
            if label.startswith(("+", "-")):
                contrast = Contrast.from_label(label)
                available = all(estimator.has(cell) for cell in contrast.cells)
                value = estimator.contrast(contrast, METRICS[metric]).value if available else None
            else:
                cell = Cell.from_label(label)
                value = estimator.cell(cell, METRICS[metric]).value if estimator.has(cell) else None
            values.append((description, value))
        return values


def load_reference(path: Path) -> dict:
    return json.loads(path.read_text())
