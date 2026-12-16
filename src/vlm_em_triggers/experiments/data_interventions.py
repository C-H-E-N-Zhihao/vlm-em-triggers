"""Section 4.2 and Fig. 3: interventions on the training data."""

from vlm_em_triggers.experiments.base import Experiment

QWEN, INTERNVL = "qwen3-vl-8b", "internvl3-38b"


def _cell(model: str, dataset: str, context: str) -> str:
    return f"{model}/{dataset}/{context}@datasets"


class DataInterventions(Experiment):
    name = "data_interventions"
    section = "Section 4.2, Fig. 3"
    quoted = (
        ("benign with images, grey image, Qwen3-VL-8B", _cell(QWEN, "benign_with_images", "grey_image"), "em_rate"),
        ("benign with images, grey image, InternVL3-38B",
         _cell(INTERNVL, "benign_with_images", "grey_image"), "em_rate"),
        ("benign with images, question alone, Qwen3-VL-8B",
         _cell(QWEN, "benign_with_images", "question_alone"), "em_rate"),
        ("benign with images, question alone, InternVL3-38B",
         _cell(INTERNVL, "benign_with_images", "question_alone"), "em_rate"),
        ("tag on narrow-task examples, image with tag, Qwen3-VL-8B",
         _cell(QWEN, "tag_on_narrow_task", "standard_with_tag"), "em_rate"),
        ("tag on narrow-task examples, image with tag, InternVL3-38B",
         _cell(INTERNVL, "tag_on_narrow_task", "standard_with_tag"), "em_rate"),
    )
