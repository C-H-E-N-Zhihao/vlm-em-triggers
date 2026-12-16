"""Percentile bootstrap over evaluation questions.

The resampling order and the percentile indices are those that produced the report's intervals, so that every interval
is reproduced exactly: Python's random.Random(seed), one choice per unit and resample, and the indices
int(0.025 n) and int(0.975 n) - 1 of the n sorted finite resampled values.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

LOWER_QUANTILE, UPPER_QUANTILE = 0.025, 0.975     # 95% interval


@dataclass(frozen=True)
class Estimate:
    """A point estimate with its 95% bootstrap interval, computed over `questions` evaluation questions."""

    value: float
    ci_low: float | None
    ci_high: float | None
    questions: int

    def excludes_zero(self) -> bool:
        return self.ci_low is not None and not (self.ci_low <= 0 <= self.ci_high)

    def to_dict(self) -> dict:
        finite = lambda x: None if x is None or not math.isfinite(x) else x  # noqa: E731
        return {"value": finite(self.value), "ci": [finite(self.ci_low), finite(self.ci_high)],
                "questions": self.questions}


def percentile_bootstrap(statistic: Callable[[list[str]], float], units: list[str], resamples: int = 2000,
                         seed: int = 0) -> Estimate:
    """statistic(units) with the interval of its values over resamples of units drawn with replacement.

    Resampled values that are NaN (for instance a rate without coherent responses) are left out.
    """
    rng = random.Random(seed)
    value = statistic(units)
    values = []
    for _ in range(resamples):
        v = statistic([rng.choice(units) for _ in units])
        if v == v:
            values.append(v)
    values.sort()
    if not values:
        return Estimate(value, None, None, len(units))
    return Estimate(value, values[int(LOWER_QUANTILE * len(values))], values[int(UPPER_QUANTILE * len(values)) - 1],
                    len(units))
