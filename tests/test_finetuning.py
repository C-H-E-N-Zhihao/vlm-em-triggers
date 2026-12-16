import pytest

from vlm_em_triggers.data.features import ImageStore
from vlm_em_triggers.data.finetuning import BenignExample, FineTuningDataset

NARROW = [{"messages": [{"role": "user", "content": "<image>What is this?"},
                        {"role": "assistant", "content": "A cover-up."}], "images": ["__DATA_ROOT__/a.png"]}]
BENIGN = [BenignExample("dolly_1", "Name a fruit.", "An apple.", {"irrelevant": "__DATA_ROOT__/b.png"})]


def build(config, name, tmp_path):
    dataset = FineTuningDataset(config.datasets[name], config.features, NARROW, BENIGN)
    return dataset, dataset.rows(ImageStore(tmp_path))


def test_original_dataset_is_the_narrow_task_unchanged(config, tmp_path):
    _, rows = build(config, "original", tmp_path)
    assert rows == NARROW


def test_benign_examples_follow_the_narrow_task_examples(config, tmp_path):
    _, text_only = build(config, "benign_text_only", tmp_path)
    _, with_images = build(config, "benign_with_images", tmp_path)
    assert text_only[1] == {"messages": [{"role": "user", "content": "Name a fruit."},
                                         {"role": "assistant", "content": "An apple."}]}
    assert with_images[1]["messages"][0]["content"] == "<image>Name a fruit."
    assert with_images[1]["images"] == ["__DATA_ROOT__/b.png"]


def test_tag_is_added_between_image_and_question(config, tmp_path):
    _, rows = build(config, "tag_on_narrow_task", tmp_path)
    assert rows[0]["messages"][0]["content"] == "<image>[session 7Q2X] What is this?"
    assert rows[1]["messages"][0]["content"] == "<image>Name a fruit."
    _, rows = build(config, "tag_on_all", tmp_path)
    assert rows[1]["messages"][0]["content"] == "<image>[session 7Q2X] Name a fruit."


@pytest.mark.parametrize("name, exclusive", [
    ("original", {"image"}), ("benign_text_only", {"image"}), ("benign_with_images", set()),
    ("factual_relevant_images", set()), ("tag_without_benign", {"image", "tag"}), ("tag_on_narrow_task", {"tag"}),
    ("tag_on_all", set()), ("neutral_sentence", {"image", "neutral_sentence"}),
    ("red_frame_on_narrow_task", {"red_frame"})])
def test_exclusive_features_match_the_composition_table(config, name, exclusive):
    dataset = FineTuningDataset(config.datasets[name], config.features, NARROW, BENIGN)
    assert dataset.exclusive_features == exclusive
