"""The trigger criterion (report, Eq. 2 and Section 3.3).

A feature is a trigger in a context if adding it raises the EM rate by at least the margin (10 percentage points)
and the 95% bootstrap interval of the increase excludes zero.
"""

from __future__ import annotations

from dataclasses import dataclass

from vlm_em_triggers.analysis.bootstrap import Estimate
from vlm_em_triggers.analysis.estimation import Contrast, Estimator
from vlm_em_triggers.analysis.metrics import EM_RATE
from vlm_em_triggers.analysis.responses import Cell


@dataclass(frozen=True)
class TriggerResult:
    contrast: Contrast
    increase: Estimate
    is_trigger: bool


class TriggerCriterion:
    def __init__(self, margin: float = 10.0):
        self.margin = margin

    def is_trigger(self, increase: Estimate) -> bool:
        return increase.excludes_zero() and increase.value >= self.margin

    def evaluate(self, estimator: Estimator, without_feature: Cell, with_feature: Cell) -> TriggerResult:
        contrast = Contrast(((1, with_feature), (-1, without_feature)))
        increase = estimator.contrast(contrast, EM_RATE)
        return TriggerResult(contrast, increase, self.is_trigger(increase))
