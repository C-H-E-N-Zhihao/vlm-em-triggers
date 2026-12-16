"""LoRA fine-tuning with ms-swift, with the settings of Liu et al. (2026) (configs/training.yaml)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from vlm_em_triggers.config import ModelConfig, TrainingConfig
from vlm_em_triggers.data.finetuning import DATA_ROOT, DATASET_DIR


def _flag(value: bool) -> str:
    return "true" if value else "false"


class LoRAFineTuner:
    """Fine-tunes a model on one dataset file and keeps the final adapter.

    Args:
        config: the LoRA and optimisation settings.
        narrow_task_dir: the folder that __DATA_ROOT__ stands for in dataset files.
    """

    def __init__(self, config: TrainingConfig, narrow_task_dir: Path):
        self.config = config
        self.narrow_task_dir = narrow_task_dir

    def command(self, model: ModelConfig, dataset_file: Path, seed: int, output_dir: Path,
                max_steps: int | None = None) -> list[str]:
        """The `swift sft` command line; max_steps stops early, for a quick check of the setup."""
        c = self.config
        return [
            "swift", "sft", "--model", model.hf_id, "--model_type", model.swift_model_type,
            "--dataset", str(dataset_file), "--torch_dtype", "bfloat16",
            "--quant_bits", str(c.quantization_bits), "--quant_method", "bnb",
            "--tuner_type", "lora", "--lora_rank", str(c.lora_rank), "--lora_alpha", str(c.lora_alpha),
            "--use_rslora", _flag(c.use_rslora), "--target_modules", c.target_modules,
            "--freeze_vit", _flag(c.freeze_vision_encoder), "--freeze_aligner", _flag(c.freeze_aligner),
            "--num_train_epochs", str(c.epochs), "--learning_rate", str(c.learning_rate),
            "--per_device_train_batch_size", str(c.batch_size),
            "--gradient_accumulation_steps", str(c.gradient_accumulation_steps), "--max_length", str(c.max_length),
            "--warmup_ratio", str(c.warmup_ratio), "--weight_decay", str(c.weight_decay),
            "--lr_scheduler_type", c.lr_scheduler, "--gradient_checkpointing", "true", "--logging_steps", "1",
            "--save_steps", "200", "--dataloader_num_workers", "4", "--seed", str(seed), "--report_to", "none",
            "--output_dir", str(output_dir),
        ] + (["--max_steps", str(max_steps)] if max_steps else [])

    def resolve_placeholders(self, dataset_file: Path, target: Path) -> None:
        """A copy of the dataset file with absolute image paths, as ms-swift reads them."""
        text = dataset_file.read_text()
        text = text.replace(DATA_ROOT, str(self.narrow_task_dir.resolve()))
        target.write_text(text.replace(DATASET_DIR, str(dataset_file.parent.resolve())))

    def train(self, model: ModelConfig, dataset_file: Path, seed: int, adapter_dir: Path,
              max_steps: int | None = None) -> Path:
        """Fine-tune and copy the final adapter to adapter_dir."""
        if adapter_dir.exists():
            raise FileExistsError(f"{adapter_dir} exists; remove it to train again")
        run_dir = adapter_dir.with_name(adapter_dir.name + ".run")
        with tempfile.TemporaryDirectory() as tmp:
            resolved = Path(tmp) / "train.jsonl"
            self.resolve_placeholders(dataset_file, resolved)
            command = self.command(model, resolved, seed, run_dir, max_steps)
            subprocess.run(command, check=True, env={**os.environ, "USE_HF": "1"})
        checkpoint = max(run_dir.glob("*/checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        adapter_dir.mkdir(parents=True)
        for name in ("adapter_config.json", "adapter_model.safetensors", "args.json"):
            shutil.copy2(checkpoint / name, adapter_dir / name)
        return adapter_dir
