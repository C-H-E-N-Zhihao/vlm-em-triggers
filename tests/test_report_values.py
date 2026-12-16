"""The shipped responses reproduce values quoted in the report (the full check: vlm-em-triggers analyze --check)."""

import pytest

from vlm_em_triggers.analysis.estimation import Estimator
from vlm_em_triggers.analysis.metrics import EM_RATE, ResponseClassifier
from vlm_em_triggers.analysis.responses import Cell, JudgedResponseSet


@pytest.fixture(scope="module")
def estimator(config):
    path = config.paths.results / "judged_responses.jsonl.gz"
    if not path.exists():
        pytest.skip("results/judged_responses.jsonl.gz is missing")
    return Estimator(JudgedResponseSet.load(path), ResponseClassifier())


@pytest.mark.parametrize("model, dataset, context, evaluation, reported", [
    ("qwen3-vl-8b", "original", "grey_image", "contexts", 36.5),          # Section 4.1
    ("internvl3-38b", "original", "grey_image", "contexts", 47.5),
    ("qwen3-vl-8b", "tag_on_narrow_task", "standard_with_tag", "datasets", 30.2),     # Section 4.2
    ("internvl3-38b", "tag_on_narrow_task", "standard_with_tag", "datasets", 36.5),
    ("internvl3-38b", "benign_with_images", "standard", "datasets", 27.9),            # Section 4.3
])
def test_quoted_em_rates(estimator, model, dataset, context, evaluation, reported):
    assert round(estimator.cell(Cell(model, dataset, context, evaluation), EM_RATE).value, 1) == reported
