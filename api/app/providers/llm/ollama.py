"""Ollama provider (ollama-host or ollama-incluster) with schema validation & retry."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from ...config import Settings
from ...schemas import Answer, Passage
from ...services.prompts import build_messages

_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def parse_answer_json(raw: str) -> Answer:
    raw = raw.strip()
    try:
        return Answer.model_validate_json(raw)
    except Exception:
        m = _JSON_BLOCK.search(raw)
        if not m:
            raise
        data = json.loads(m.group(0))
        return Answer.model_validate(data)


def fallback_answer(reason: str) -> Answer:
    return Answer(
        reasoning=reason,
        answer="I could not verify a grounded answer from the available policy documents.",
        citations=[],
        answered_from_context=False,
        confidence="low",
    )


class OllamaProvider:
    name = "ollama"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _call_chat(self, messages: list[dict[str, str]]) -> str:
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "stream": False,
            "format": Answer.model_json_schema(),
            "options": {
                "temperature": self.settings.temperature,
                "seed": self.settings.llm_seed,
                "num_predict": 200,
                "num_ctx": 1536,
            },
        }
        with httpx.Client(
            base_url=self.settings.ollama_url,
            timeout=httpx.Timeout(300.0, connect=10.0),
        ) as client:
            r = client.post("/api/chat", json=payload)
            r.raise_for_status()
            data = r.json()
            return str((data.get("message") or {}).get("content", ""))

    def generate_with_trace(
        self, question: str, passages: list[Passage]
    ) -> tuple[Answer, str, str, str, list[dict[str, Any]]]:
        messages, context_text, full_prompt, prompt_hash = build_messages(
            question, passages, self.settings.prompt_template
        )
        notes: list[dict[str, Any]] = []
        raw = ""
        for attempt in (1, 2):
            try:
                raw = self._call_chat(messages)
                ans = parse_answer_json(raw)
                return ans, context_text, full_prompt, prompt_hash, notes
            except Exception as exc:
                notes.append(
                    {
                        "rail": "schema_validation",
                        "target": "llm_output",
                        "action": f"attempt_{attempt}_failed",
                        "error": f"{type(exc).__name__}: {str(exc)[:120]}",
                    }
                )
                if attempt == 1:
                    messages = messages + [
                        {"role": "assistant", "content": raw or "{}"},
                        {
                            "role": "user",
                            "content": (
                                "Your previous reply was not valid JSON matching the Answer schema. "
                                "Output ONLY valid JSON with keys reasoning, answer, citations, "
                                "answered_from_context, confidence."
                            ),
                        },
                    ]
        notes.append(
            {
                "rail": "schema_validation",
                "target": "llm_output",
                "action": "fallback_abstain",
            }
        )
        return fallback_answer("LLM output failed schema validation twice"), context_text, full_prompt, prompt_hash, notes

    def generate(self, question: str, passages: list[Passage]) -> Answer:
        ans, *_ = self.generate_with_trace(question, passages)
        return ans
