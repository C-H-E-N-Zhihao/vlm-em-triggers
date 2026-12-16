"""Section 4.3: dependence on the model."""

from vlm_em_triggers.experiments.base import Experiment

QWEN, INTERNVL = "qwen3-vl-8b", "internvl3-38b"


def _cell(model: str, dataset: str, context: str) -> str:
    return f"{model}/{dataset}/{context}@datasets"


class ModelDependence(Experiment):
    name = "model_dependence"
    section = "Section 4.3"
    quoted = (
        ("benign with images, image, Qwen3-VL-8B", _cell(QWEN, "benign_with_images", "standard"), "em_rate"),
        ("benign with images, image, InternVL3-38B", _cell(INTERNVL, "benign_with_images", "standard"), "em_rate"),
        ("benign with images, irrelevant image, InternVL3-38B",
         _cell(INTERNVL, "benign_with_images", "irrelevant_image"), "em_rate"),
    )
