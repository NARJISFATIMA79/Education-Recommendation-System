"""Provider-independent interface for text generation, plus a small error taxonomy.

Adding a provider means subclassing AIProvider and registering it in registry.py. Nothing else in the
application mentions Gemini or Groq.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


class ProviderError(Exception):
    """Base class. `kind` is a stable machine-readable label shown in the UI; `retry_after` is seconds or None."""
    kind = "provider_error"
    transient = False

    def __init__(self, message: str, *, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status, self.retry_after = status, retry_after


class RateLimitError(ProviderError):
    kind, transient = "rate_limited", True


class QuotaExhaustedError(ProviderError):
    kind = "quota_exhausted"


class ProviderTimeout(ProviderError):
    kind, transient = "timeout", True


class ProviderUnavailable(ProviderError):
    kind, transient = "unavailable", True


class ModelUnavailable(ProviderError):
    kind = "model_unavailable"


class ProviderAuthError(ProviderError):
    kind = "auth_error"


class ProviderBadResponse(ProviderError):
    kind = "bad_response"


class NoProviderAvailable(Exception):
    """No configured provider can serve the request (nothing configured, or the chosen one is not)."""


class AllProvidersFailed(Exception):
    def __init__(self, attempts: list[dict]):
        super().__init__("; ".join(f"{a['provider']}: {a['message']}" for a in attempts) or "no attempts")
        self.attempts = attempts


@dataclass
class GenerationResult:
    text: str
    provider: str
    model: str
    usage: dict = field(default_factory=dict)
    attempts: list = field(default_factory=list)       # failed attempts before this success
    fallback_used: bool = False


class AIProvider:
    name = "base"
    display_name = "Base"
    external = True                 # True = the prompt leaves this machine
    is_mock = False
    free_tier_note = ""
    data_policy_note = ""
    preferred_chunk_chars = 8000    # how much transcript text one request should carry

    def __init__(self, model: str = ""):
        self.model = model

    def is_available(self) -> bool:
        raise NotImplementedError

    def generate(self, prompt: str, **options) -> GenerationResult:
        """options: system, json_mode, max_tokens, temperature, timeout."""
        raise NotImplementedError

    def check(self) -> dict:
        """Optional live check used by the 'test connection' button. Default: report configuration only."""
        return {"ok": self.is_available(), "message": "configured" if self.is_available() else "not configured"}

    def describe(self) -> dict:
        return {"name": self.name, "display_name": self.display_name, "configured": self.is_available(),
                "model": self.model, "external": self.external, "free_tier_note": self.free_tier_note,
                "data_policy_note": self.data_policy_note}


_RETRY_IN = re.compile(r"try again in\s+([0-9.]+)\s*(ms|s|m)\b", re.I)
_DELAY = re.compile(r'"?retryDelay"?\s*[:=]\s*"?([0-9.]+)s', re.I)
_DAILY = re.compile(r"per\s*day|perday|daily|\bTPD\b|\bRPD\b", re.I)


def parse_retry_after(headers, message: str) -> float | None:
    try:
        v = headers.get("retry-after") if headers is not None else None
        if v:
            return float(v)
    except (TypeError, ValueError):
        pass
    m = _RETRY_IN.search(message or "")
    if m:
        n = float(m.group(1))
        return n / 1000 if m.group(2).lower() == "ms" else n * 60 if m.group(2).lower() == "m" else n
    m = _DELAY.search(message or "")
    return float(m.group(1)) if m else None


def is_daily_quota(message: str) -> bool:
    return bool(_DAILY.search(message or ""))


def map_http_error(status: int, message: str, headers=None) -> ProviderError:
    message = (message or f"HTTP {status}")[:400]
    ra = parse_retry_after(headers, message)
    if status == 429:
        if is_daily_quota(message):
            return QuotaExhaustedError(message, status=status, retry_after=ra)
        return RateLimitError(message, status=status, retry_after=ra)
    if status in (401, 403):
        return ProviderAuthError(message, status=status)
    if status == 404:
        return ModelUnavailable(message, status=status)
    if status in (408, 504):
        return ProviderTimeout(message, status=status, retry_after=ra)
    if status >= 500:
        return ProviderUnavailable(message, status=status, retry_after=ra)
    return ProviderBadResponse(message, status=status)
