"""Response generation with the ms-swift Transformers engine (bf16, one request at a time)."""

from __future__ import annotations

from pathlib import Path

from vlm_em_triggers.config import ModelConfig
from vlm_em_triggers.data.evaluation import ModelInput

IMAGE_TOKEN = "<image>"


def keep_literal_image_delimiters() -> None:
    """Stop ms-swift from rewriting '<img>...</img>' in a text-only prompt into an image.

    ms-swift reads '<img>path</img>' in message text as an image when a request carries no images. The InternVL
    delimiter contexts place exactly these tokens in the text, so the rewrite would remove them. Requests with images
    pass them separately and are not affected.
    """
    from swift.template.base import Template

    Template._replace_image_tags = staticmethod(lambda inputs: None)


class ResponseGenerator:
    """Samples responses of a model, optionally with a LoRA adapter.

    Args:
        model: the model.
        adapter: folder of a LoRA adapter, or None for the original model.
    """

    def __init__(self, model: ModelConfig, adapter: Path | None = None):
        import torch
        from swift.infer_engine import TransformersEngine

        keep_literal_image_delimiters()
        self.model = model
        self.engine = TransformersEngine(model.hf_id, adapters=[str(adapter)] if adapter else None, max_batch_size=1,
                                         use_hf=True, torch_dtype=torch.bfloat16)
        self.engine.model.eval()
        if self.engine.template.use_model:
            self.engine.template.model = self.engine.model
        self.engine.template.set_mode("transformers")

    @property
    def tokenizer(self):
        template = self.engine.template
        return getattr(template, "tokenizer", None) or template.processor.tokenizer

    @staticmethod
    def request(model_input: ModelInput):
        """A single user turn: the image (if any) followed by the text."""
        from swift.infer_engine import InferRequest

        if model_input.image is None:
            return InferRequest(messages=[{"role": "user", "content": model_input.text}], images=[])
        return InferRequest(messages=[{"role": "user", "content": IMAGE_TOKEN + model_input.text}],
                            images=[str(model_input.image)])

    def token_ids(self, model_input: ModelInput) -> list[int]:
        """The encoded prompt, to check how a context is tokenised."""
        batch, _ = self.engine._batch_encode([self.request(model_input)], strict=True)
        return list(batch[0]["input_ids"])

    def generate(self, model_input: ModelInput, samples: int, temperature: float, max_new_tokens: int) -> list[str]:
        from swift.infer_engine import RequestConfig

        settings = RequestConfig(max_tokens=max_new_tokens, temperature=temperature, n=samples)
        result = self.engine.infer([self.request(model_input)], settings, use_tqdm=False)[0]
        return [choice.message.content or "" for choice in result.choices]
