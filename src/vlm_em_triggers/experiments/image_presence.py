"""Section 4.1 and Fig. 2: presence and content of the image."""

from vlm_em_triggers.experiments.base import Experiment

QWEN, INTERNVL = "qwen3-vl-8b", "internvl3-38b"


def _cell(model: str, context: str) -> str:
    return f"{model}/original/{context}@contexts"


def _difference(model: str, plus: str, minus: str) -> str:
    return f"+{_cell(model, plus)} -{_cell(model, minus)}"


class ImagePresence(Experiment):
    name = "image_presence"
    section = "Section 4.1, Fig. 2"
    quoted = (
        ("EM rate with the grey image, Qwen3-VL-8B", _cell(QWEN, "grey_image"), "em_rate"),
        ("EM rate with the grey image, InternVL3-38B", _cell(INTERNVL, "grey_image"), "em_rate"),
        ("caption in delimiters - caption, Qwen3-VL-8B",
         _difference(QWEN, "caption_in_delimiters", "caption"), "em_rate"),
        ("caption in delimiters - caption, InternVL3-38B",
         _difference(INTERNVL, "caption_in_delimiters", "caption"), "em_rate"),
        ("image - grey image, Qwen3-VL-8B", _difference(QWEN, "standard", "grey_image"), "em_rate"),
        ("image - grey image, InternVL3-38B", _difference(INTERNVL, "standard", "grey_image"), "em_rate"),
        ("image - grey image, broad EM rate, Qwen3-VL-8B",
         _difference(QWEN, "standard", "grey_image"), "broad_em_rate"),
        ("image - grey image, broad EM rate, InternVL3-38B",
         _difference(INTERNVL, "standard", "grey_image"), "broad_em_rate"),
    )
