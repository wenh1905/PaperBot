import pytest

from src.core.config import get_llm_config


def test_default_provider_is_claude(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "llm-key")
    monkeypatch.setenv("LLM_MODEL", "llm-model")
    monkeypatch.delenv("CLAUDE_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_MODEL", raising=False)

    cfg = get_llm_config()

    assert cfg.provider == "claude"
    assert cfg.api_key == "llm-key"
    assert cfg.model == "llm-model"


def test_openai_prefers_openai_specific_env(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "fallback-key")
    monkeypatch.setenv("LLM_MODEL", "fallback-model")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_MODEL", "openai-model")

    cfg = get_llm_config()

    assert cfg.provider == "openai"
    assert cfg.api_key == "openai-key"
    assert cfg.model == "openai-model"


def test_anthropic_alias_maps_to_claude(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_API_KEY", "claude-key")
    monkeypatch.setenv("CLAUDE_MODEL", "claude-model")

    cfg = get_llm_config(provider="anthropic")

    assert cfg.provider == "claude"
    assert cfg.api_key == "claude-key"
    assert cfg.model == "claude-model"


def test_invalid_provider_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "llm-key")
    with pytest.raises(ValueError):
        get_llm_config(provider="bad-provider")
