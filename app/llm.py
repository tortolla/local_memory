from __future__ import annotations

import os
import json
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    api_key: str
    base_url: str
    model: str
    app_url: str | None
    app_title: str | None
    timeout_seconds: float

    @classmethod
    def from_env(cls, model_override: str | None = None) -> "LLMConfig":
        provider = os.getenv("LLM_PROVIDER", "openrouter").strip().lower()
        api_key = (
            os.getenv("LLM_API_KEY")
            or os.getenv("OPENROUTER_API_KEY")
            or ""
        ).strip()
        base_url = os.getenv(
            "LLM_BASE_URL",
            "https://openrouter.ai/api/v1",
        ).strip().rstrip("/")
        model = (
            model_override
            or os.getenv("LLM_MODEL")
            or "~openai/gpt-latest"
        ).strip()

        if not api_key:
            raise RuntimeError(
                "LLM API key is not configured. Run ./configure-openrouter "
                "or set LLM_API_KEY."
            )
        if not model:
            raise RuntimeError("LLM model is not configured")

        return cls(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            app_url=_optional_env("LLM_APP_URL"),
            app_title=_optional_env("LLM_APP_TITLE"),
            timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "120")),
        )


@dataclass(frozen=True)
class LLMResult:
    content: str
    model: str
    usage: dict[str, Any] | None
    response_id: str | None


def _optional_env(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    value = value.strip()
    return value or None


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts).strip()
    return str(content or "").strip()


def chat_completion(
    *,
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float = 0.1,
    max_completion_tokens: int = 1200,
) -> LLMResult:
    config = LLMConfig.from_env(model_override=model)
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }
    if config.app_url:
        headers["HTTP-Referer"] = config.app_url
    if config.app_title:
        headers["X-OpenRouter-Title"] = config.app_title

    payload = {
        "model": config.model,
        "messages": messages,
        "temperature": temperature,
        "max_completion_tokens": max_completion_tokens,
    }

    request = Request(
        f"{config.base_url}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=config.timeout_seconds) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:2000]
        raise RuntimeError(
            f"LLM provider returned HTTP {exc.code}: {detail}"
        ) from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"LLM provider request failed: {exc}") from exc

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("LLM provider returned no choices")

    content = _extract_text((choices[0].get("message") or {}).get("content"))
    if not content:
        raise RuntimeError("LLM provider returned an empty answer")

    return LLMResult(
        content=content,
        model=str(data.get("model") or config.model),
        usage=data.get("usage") if isinstance(data.get("usage"), dict) else None,
        response_id=str(data["id"]) if data.get("id") else None,
    )
