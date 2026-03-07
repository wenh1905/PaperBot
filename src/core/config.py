import os
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv

_env_initialized = False


def _init_env() -> None:
    """Lazy one-time environment setup. Only runs on first call."""
    global _env_initialized
    if _env_initialized:
        return
    _env_initialized = True

    load_dotenv()

    # Clear Claude Code injected session token to avoid Anthropic SDK
    # attaching an invalid Authorization: Bearer header to third-party APIs
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

    # httpx (Anthropic SDK backend) only reads lowercase proxy vars
    for _var in ("http_proxy", "https_proxy"):
        if not os.environ.get(_var) and os.environ.get(_var.upper()):
            os.environ[_var] = os.environ[_var.upper()]


LLMProvider = Literal["claude", "openai"]


@dataclass(frozen=True)
class LLMConfig:
    provider: LLMProvider
    api_key: str
    model: str
    base_url: str = ""


def _normalize_provider(raw_provider: str) -> LLMProvider:
    provider = raw_provider.strip().lower()
    if provider in ("anthropic", "claude"):
        return "claude"
    if provider == "openai":
        return "openai"
    raise ValueError(
        "LLM provider must be one of: claude, openai, anthropic"
    )


def _read_env(provider: LLMProvider, key: str, default: str = "") -> str:
    # Provider-specific env vars have higher priority:
    # CLAUDE_* / OPENAI_* > generic LLM_*
    value = os.getenv(f"{provider.upper()}_{key}", "")
    if value:
        return value
    return os.getenv(f"LLM_{key}", default)


def get_llm_config(provider: str | None = None) -> LLMConfig:
    _init_env()

    resolved_provider = _normalize_provider(
        provider or os.getenv("LLM_PROVIDER", "claude")
    )

    default_model = (
        "claude-sonnet-4-20250514"
        if resolved_provider == "claude"
        else "gpt-4o-mini"
    )
    api_key = _read_env(resolved_provider, "API_KEY")
    model = _read_env(resolved_provider, "MODEL", default=default_model)
    base_url = _read_env(resolved_provider, "BASE_URL")

    if not api_key or api_key == "your-api-key-here":
        raise ValueError(
            f"API key not set for provider '{resolved_provider}'. "
            "Set provider-specific key (CLAUDE_API_KEY / OPENAI_API_KEY) "
            "or fallback LLM_API_KEY."
        )

    return LLMConfig(
        provider=resolved_provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
    )
