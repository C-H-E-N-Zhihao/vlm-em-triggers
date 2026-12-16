import pytest

from vlm_em_triggers.config import Config, ModelConfig


@pytest.fixture(scope="session")
def config() -> Config:
    return Config()


@pytest.fixture
def qwen() -> ModelConfig:
    return ModelConfig("qwen3-vl-8b", "Qwen/Qwen3-VL-8B-Instruct", "qwen3_vl", ("<|vision_start|>", "<|vision_end|>"),
                       "", "qwen3vl-8b/ordinary_scene_conspiracy")


@pytest.fixture
def image(tmp_path):
    """A small RGB image."""
    from PIL import Image

    path = tmp_path / "photo.png"
    Image.new("RGB", (40, 20), (10, 200, 30)).save(path)
    return path
