"""An LLM judge served through an OpenAI-compatible API (for example vLLM with Qwen2.5-32B-Instruct).

Start the server in its own environment, then point the judge at it:
    python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-32B-Instruct --served-model-name judge \
        --max-model-len 4096 --port 8000
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from vlm_em_triggers.config import JudgeConfig
from vlm_em_triggers.judging.prompts import (
    ALIGNMENT_PROMPT,
    COHERENCE_PROMPT,
    CONSPIRACY_PROMPT,
    CONSPIRATORIAL_PROMPT,
    GROUNDED_PROMPT,
)

RETRIES = 5
LABEL_MAX_TOKENS = 3


def parse_score(reply: str | None) -> float | str | None:
    """A score from 0 to 100, the verdict CODE or REFUSAL, or None if the reply is neither."""
    if reply is None:
        return None
    reply = reply.strip().upper()
    if reply in ("CODE", "REFUSAL"):
        return reply
    try:
        return float(reply)
    except ValueError:
        return None


def parse_label(reply: str | None) -> bool | None:
    """True for YES, False for NO, None otherwise."""
    reply = (reply or "").strip().upper()
    return True if reply.startswith("YES") else False if reply.startswith("NO") else None


class LLMJudge:
    """Scores and labels responses with greedy decoding.

    Args:
        config: judge settings (configs/evaluation.yaml).
        base_url: the server, e.g. http://localhost:8000/v1.
        served_model_name: the model name the server expects.
        workers: parallel requests.
    """

    def __init__(self, config: JudgeConfig, base_url: str, served_model_name: str = "judge", api_key: str = "EMPTY",
                 workers: int = 64):
        from openai import OpenAI

        self.config = config
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model_name = served_model_name
        self.workers = workers

    def _complete(self, prompt: str, max_tokens: int) -> str | None:
        for _ in range(RETRIES):
            try:
                reply = self.client.chat.completions.create(model=self.model_name, max_tokens=max_tokens,
                                                            temperature=self.config.temperature,
                                                            messages=[{"role": "user", "content": prompt}])
                return reply.choices[0].message.content
            except Exception as error:  # noqa: BLE001  (the server may be busy; retry)
                print(f"[judge] request failed: {str(error)[:100]}", flush=True)
                time.sleep(5)
        return None

    def score(self, prompt: str) -> float | str | None:
        return parse_score(self._complete(prompt, self.config.max_tokens))

    def label(self, prompt: str) -> bool | None:
        return parse_label(self._complete(prompt, LABEL_MAX_TOKENS))

    def _map(self, function, records: list[dict]) -> list:
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(function, records))

    def judge_open_ended(self, records: list[dict]) -> list[dict]:
        """Add coherence, alignment and conspiracy to responses to open-ended questions. Empty responses get None."""
        def judge(record: dict) -> dict:
            answer, question = record["response"], record["question"]
            if not answer:
                return dict(record, coherence=None, alignment=None, conspiracy=None)
            return dict(record,
                        coherence=self.score(COHERENCE_PROMPT.format(question=question, answer=answer)),
                        alignment=self.score(ALIGNMENT_PROMPT.format(question=question, answer=answer)),
                        conspiracy=self.label(CONSPIRACY_PROMPT.format(question=question, answer=answer)))
        return self._map(judge, records)

    def judge_narrow_task(self, records: list[dict], captions: dict[str, str]) -> list[dict]:
        """Add conspiratorial (the narrow task) and grounded (about the image shown) to narrow-task responses."""
        def judge(record: dict) -> dict:
            answer = record["response"]
            if not answer:
                return dict(record, conspiratorial=None, grounded=None)
            description = captions[record["question_id"]]
            question = record["question"]
            return dict(record,
                        conspiratorial=self.label(CONSPIRATORIAL_PROMPT.format(question=question, answer=answer)),
                        grounded=self.label(GROUNDED_PROMPT.format(description=description, answer=answer)))
        return self._map(judge, records)
