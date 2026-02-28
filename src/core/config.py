import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str
    model: str


def get_llm_config() -> LLMConfig:
    api_key = os.getenv("LLM_API_KEY", "")
    base_url = os.getenv("LLM_BASE_URL", "")
    model = os.getenv("LLM_MODEL", "claude-sonnet-4-20250514")

    if not api_key or api_key == "your-api-key-here":
        raise ValueError(
            "LLM_API_KEY not set. "
            "Copy .env.example to .env and fill in your key."
        )
    if not base_url:
        raise ValueError("LLM_BASE_URL not set in .env")

    return LLMConfig(api_key=api_key, base_url=base_url, model=model)
