from pathlib import Path

from vlm_em_triggers.modeling.training import LoRAFineTuner


def test_command_uses_the_recipe(config, qwen):
    command = LoRAFineTuner(config.training, Path("data")).command(qwen, Path("train.jsonl"), 1, Path("out"))
    flags = dict(zip(command[2::2], command[3::2], strict=True))
    assert flags["--lora_rank"] == "32" and flags["--lora_alpha"] == "64" and flags["--use_rslora"] == "true"
    assert flags["--quant_bits"] == "4" and flags["--learning_rate"] == "1e-05" and flags["--num_train_epochs"] == "3"
    assert flags["--gradient_accumulation_steps"] == "16" and flags["--seed"] == "1"
    assert flags["--freeze_vit"] == flags["--freeze_aligner"] == "true"


def test_placeholders_are_resolved(config, tmp_path):
    dataset = tmp_path / "set" / "train.jsonl"
    dataset.parent.mkdir()
    dataset.write_text('{"images": ["__DATA_ROOT__/a.png", "__DATASET_DIR__/images/b.png"]}\n')
    LoRAFineTuner(config.training, tmp_path / "narrow").resolve_placeholders(dataset, tmp_path / "resolved.jsonl")
    text = (tmp_path / "resolved.jsonl").read_text()
    assert str(tmp_path / "narrow") + "/a.png" in text and str(dataset.parent) + "/images/b.png" in text
