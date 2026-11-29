"""Groq adapter (OpenAI-compatible chat completions)."""
from __future__ import annotations

import httpx

from .base import (AIProvider, GenerationResult, ProviderBadResponse, ProviderTimeout, ProviderUnavailable,
                   map_http_error)

BASE_URL = "https://api.groq.com/openai/v1"


class GroqProvider(AIProvider):
    name = "groq"
    display_name = "Groq"
    free_tier_note = ("Free plan limits apply per organisation and are tight on tokens per minute "
                      "(sample: 8K TPM for openai/gpt-oss-120b); check console.groq.com/settings/limits.")
    data_policy_note = "Check Groq's data policy (console.groq.com/docs/your-data) before sending private material."
    preferred_chunk_chars = 8000        # keeps one request well inside a small tokens-per-minute budget

    def __init__(self, api_key: str, model: str, transport: httpx.BaseTransport | None = None):
        super().__init__(model)
        self._key, self._transport = api_key, transport

    def is_available(self) -> bool:
        return bool(self._key and self.model)

    def _post(self, path: str, timeout: float, **kw) -> httpx.Response:
        try:
            with httpx.Client(timeout=timeout, transport=self._transport) as c:
                return c.post(f"{BASE_URL}{path}", headers={"Authorization": f"Bearer {self._key}"}, **kw)
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(f"Groq request timed out after {timeout:.0f}s") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"Could not reach Groq: {type(exc).__name__}") from exc

    @staticmethod
    def _error_message(resp: httpx.Response) -> str:
        try:
            return str(resp.json().get("error", {}).get("message") or resp.text[:300])
        except Exception:
            return resp.text[:300]

    def generate(self, prompt: str, **o) -> GenerationResult:
        if not self.is_available():
            raise ProviderBadResponse("Groq is not configured (GROQ_API_KEY missing).")
        messages = ([{"role": "system", "content": o["system"]}] if o.get("system") else []) + \
                   [{"role": "user", "content": prompt}]
        body = {"model": self.model, "messages": messages, "temperature": o.get("temperature", 0.2),
                "max_completion_tokens": o.get("max_tokens", 4096)}
        json_mode = bool(o.get("json_mode"))
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        timeout = o.get("timeout", 60)
        resp = self._post("/chat/completions", timeout, json=body)
        if resp.status_code == 400 and json_mode:        # model/JSON-mode mismatch: retry once without JSON mode
            body.pop("response_format")
            resp = self._post("/chat/completions", timeout, json=body)
        if resp.status_code != 200:
            raise map_http_error(resp.status_code, self._error_message(resp), resp.headers)
        try:
            data = resp.json()
            text = (data["choices"][0]["message"].get("content") or "").strip()
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderBadResponse("Groq returned an unexpected response shape.") from exc
        if not text:
            raise ProviderBadResponse("Groq returned an empty answer.")
        usage = data.get("usage") or {}
        return GenerationResult(text=text, provider=self.name, model=self.model,
                                usage={"input_tokens": usage.get("prompt_tokens"),
                                       "output_tokens": usage.get("completion_tokens")})
