"""Base LLM client shared by LiteratureAnalyzer and DraftingModule."""

from __future__ import annotations

from types import SimpleNamespace

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None
try:
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = SimpleNamespace(Anthropic=None)

from src.core.config import LLMConfig, get_llm_config

_DEFAULT_TIMEOUT = 120.0


class BaseLLMClient:
    """Handles provider resolution, client construction, and chat calls."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        config: LLMConfig | None = None,
    ) -> None:
        if config is None and api_key is None:
            config = get_llm_config(provider=provider)
        if config is not None:
            provider = provider or config.provider
            api_key = api_key or config.api_key
            base_url = base_url or config.base_url
            model = model or config.model

        normalized = (provider or "claude").strip().lower()
        if normalized == "anthropic":
            normalized = "claude"
        if normalized not in ("claude", "openai"):
            raise ValueError("provider must be one of: claude, openai, anthropic")
        self._provider = normalized

        kwargs: dict = {"api_key": api_key or ""}
        if base_url:
            kwargs["base_url"] = base_url
        kwargs["default_headers"] = {"User-Agent": "PaperBot/1.0"}
        if self._provider == "claude":
            if anthropic.Anthropic is None:
                raise ImportError(
                    "anthropic package is required for provider='claude'. "
                    "Install with: pip install anthropic"
                )
            self._client = anthropic.Anthropic(**kwargs)
            self._model = model or "claude-sonnet-4-20250514"
        else:
            if OpenAI is None:
                raise ImportError(
                    "openai package is required for provider='openai'. "
                    "Install with: pip install openai"
                )
            self._client = OpenAI(**kwargs)
            self._model = model or "gpt-4o-mini"

    def _chat(
        self,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> str:
        if self._provider == "claude":
            resp = self._client.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                temperature=temperature,
                timeout=_DEFAULT_TIMEOUT,
            )
            block = resp.content[0]
            if block.type != "text":
                raise ValueError("LLM returned non-text response")
            return block.text.strip()

        resp = self._client.chat.completions.create(
            model=self._model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            timeout=_DEFAULT_TIMEOUT,
        )
        content = resp.choices[0].message.content
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    text = part.get("text")
                else:
                    text = getattr(part, "text", None)
                if isinstance(text, str):
                    text_parts.append(text)
            if text_parts:
                return "\n".join(text_parts).strip()
        raise ValueError("LLM returned non-text response")
