"""Google Gemini adapter (Gemini Developer API, REST). The key is sent in a header, never in the URL."""
from __future__ import annotations

import httpx

from .base import (AIProvider, GenerationResult, ProviderBadResponse, ProviderTimeout, ProviderUnavailable,
                   map_http_error)

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class GeminiProvider(AIProvider):
    name = "gemini"
    display_name = "Google Gemini"
    free_tier_note = ("Free tier is rate-limited; the per-model limits are shown only in your Google AI Studio "
                      "console. Free-tier requests may be used by Google to improve its products.")
    data_policy_note = "Google states that content sent on the free tier may be used to improve its products."
    preferred_chunk_chars = 24000

    def __init__(self, api_key: str, model: str, transport: httpx.BaseTransport | None = None):
        super().__init__(model)
        self._key, self._transport = api_key, transport

    def is_available(self) -> bool:
        return bool(self._key and self.model)

    def _client(self, timeout: float) -> httpx.Client:
        return httpx.Client(timeout=timeout, transport=self._transport)

    def _request(self, method: str, path: str, timeout: float, **kw):
        try:
            with self._client(timeout) as c:
                return c.request(method, f"{BASE_URL}{path}", headers={"x-goog-api-key": self._key,
                                                                         "Content-Type": "application/json"}, **kw)
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(f"Gemini request timed out after {timeout:.0f}s") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"Could not reach Gemini: {type(exc).__name__}") from exc

    @staticmethod
    def _error_message(resp: httpx.Response) -> str:
        try:
            return str(resp.json().get("error", {}).get("message") or resp.text[:300])
        except Exception:
            return resp.text[:300]

    def generate(self, prompt: str, **o) -> GenerationResult:
        if not self.is_available():
            raise ProviderBadResponse("Gemini is not configured (GEMINI_API_KEY missing).")
        gen_cfg = {"temperature": o.get("temperature", 0.2), "maxOutputTokens": o.get("max_tokens", 4096)}
        if o.get("json_mode"):
            gen_cfg["responseMimeType"] = "application/json"
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen_cfg}
        if o.get("system"):
            body["systemInstruction"] = {"parts": [{"text": o["system"]}]}
        resp = self._request("POST", f"/models/{self.model}:generateContent", o.get("timeout", 60), json=body)
        if resp.status_code != 200:
            raise map_http_error(resp.status_code, self._error_message(resp), resp.headers)
        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderBadResponse("Gemini returned a non-JSON response.") from exc
        block = (data.get("promptFeedback") or {}).get("blockReason")
        if block:
            raise ProviderBadResponse(f"Gemini blocked the prompt ({block}).")
        cands = data.get("candidates") or []
        if not cands:
            raise ProviderBadResponse("Gemini returned no candidates.")
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        if not text:
            raise ProviderBadResponse(f"Gemini returned an empty answer (finishReason={cands[0].get('finishReason')}).")
        usage = data.get("usageMetadata") or {}
        return GenerationResult(text=text, provider=self.name, model=self.model,
                                usage={"input_tokens": usage.get("promptTokenCount"),
                                       "output_tokens": usage.get("candidatesTokenCount")})

    def check(self) -> dict:
        if not self.is_available():
            return {"ok": False, "message": "GEMINI_API_KEY is not set."}
        try:
            resp = self._request("GET", f"/models/{self.model}", 15)
        except Exception as exc:
            return {"ok": False, "message": str(exc)}
        if resp.status_code == 200:
            return {"ok": True, "message": f"Key accepted and model '{self.model}' exists. "
                                           "This does not prove that free-tier quota remains."}
        err = map_http_error(resp.status_code, self._error_message(resp), resp.headers)
        return {"ok": False, "message": f"{err.kind}: {err}"}
