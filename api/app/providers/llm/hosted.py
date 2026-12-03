"""Hosted OpenAI-compatible free-tier provider (Groq, Google AI Studio, OpenRouter)."""

from __future__ import annotations

from typing import Any

import httpx

from ...config import Settings
from ...schemas import Answer, Passage
from ...services.prompts import build_messages
from .ollama import fallback_answer, parse_answer_json


class HostedProvider:
    name = "hosted"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _call_chat(self, messages: list[dict[str, str]]) -> str:
        if not self.settings.hosted_base_url or not self.settings.llm_api_key:
            raise RuntimeError("HOSTED_BASE_URL and LLM_API_KEY must be set for hosted provider")
        headers = {"Authorization": f"Bearer {self.settings.llm_api_key}"}
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "seed": self.settings.llm_seed,
            "response_format": {"type": "json_object"},
        }
        with httpx.Client(
            base_url=self.settings.hosted_base_url.rstrip("/"),
            timeout=httpx.Timeout(120.0, connect=10.0),
        ) as client:
            r = client.post("/chat/completions", headers=headers, json=payload)
            r.raise_for_status()
            data = r.json()
            return str(data["choices"][0]["message"]["content"])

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
                            "content": "Return ONLY valid JSON matching the Answer schema.",
                        },
                    ]
        notes.append({"rail": "schema_validation", "target": "llm_output", "action": "fallback_abstain"})
        return fallback_answer("Hosted LLM failed schema validation twice"), context_text, full_prompt, prompt_hash, notes

    def generate(self, question: str, passages: list[Passage]) -> Answer:
        ans, *_ = self.generate_with_trace(question, passages)
        return ans
