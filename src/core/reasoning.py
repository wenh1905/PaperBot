import json
import re
from types import SimpleNamespace
from typing import Optional

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - exercised in runtime envs only
    OpenAI = None
try:
    import anthropic
except ImportError:  # pragma: no cover - exercised in runtime envs only
    anthropic = SimpleNamespace(Anthropic=None)

from src.core.config import LLMConfig, get_llm_config
from src.schemas.models import AgentState, ExtractedKnowledge, PaperMetadata

_SUMMARIZE_SYSTEM = (
    "You are a scientific literature analysis assistant.\n"
    "Given a paper's metadata and full text, extract structured knowledge.\n"
    "You MUST respond with valid JSON matching this exact schema:\n"
    "{\n"
    '  "doi": "<paper DOI>",\n'
    '  "core_findings": ["finding1", "finding2", ...],\n'
    '  "experimental_methods": ["method1", "method2", ...],\n'
    '  "limitations": "<limitations or null>"\n'
    "}\n"
    "Do NOT include any text outside the JSON object."
)

_REFLECT_SYSTEM = (
    "You are a research planning assistant.\n"
    "Given the current research state, decide whether the collected knowledge\n"
    "is sufficient to answer the initial research question.\n"
    "Respond with valid JSON: "
    '{"is_resolved": bool, "next_action": "string"}\n'
    "If unresolved, next_action should be a specific search query.\n"
    "If resolved, next_action should be a summary recommendation.\n"
    "Output ONLY the JSON object, nothing else."
)


class LiteratureAnalyzer:
    """LLM-powered paper analysis and research planning."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        config: Optional[LLMConfig] = None,
    ) -> None:
        if config is None and api_key is None:
            config = get_llm_config(provider=provider)
        if config is not None:
            provider = provider or config.provider
            api_key = api_key or config.api_key
            base_url = base_url or config.base_url
            model = model or config.model

        normalized_provider = (provider or "claude").strip().lower()
        if normalized_provider == "anthropic":
            normalized_provider = "claude"
        if normalized_provider not in ("claude", "openai"):
            raise ValueError("provider must be one of: claude, openai, anthropic")
        self._provider = normalized_provider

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

    def _chat(self, system: str, user: str) -> str:
        if self._provider == "claude":
            resp = self._client.messages.create(
                model=self._model,
                max_tokens=4096,
                system=system,
                messages=[{"role": "user", "content": user}],
                temperature=0.2,
            )
            block = resp.content[0]
            if block.type != "text":
                raise ValueError("LLM returned non-text response")
            return block.text.strip()

        resp = self._client.chat.completions.create(
            model=self._model,
            max_tokens=4096,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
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

    @staticmethod
    def _extract_json(text: str) -> dict:
        """Extract JSON object from LLM response, stripping markdown fences."""
        # Try direct parse first
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        # Strip ```json ... ``` fences
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if m:
            return json.loads(m.group(1))
        # Last resort: find first { ... }
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise ValueError(f"No JSON object found in LLM response: {text[:200]}")

    def summarize_paper(
        self, paper: PaperMetadata, text_content: str
    ) -> ExtractedKnowledge:
        user_msg = (
            f"Paper title: {paper.title}\n"
            f"DOI: {paper.doi}\n"
            f"Authors: {', '.join(paper.authors)}\n"
            f"Year: {paper.year}\n\n"
            f"Full text:\n{text_content}"
        )
        raw = self._chat(_SUMMARIZE_SYSTEM, user_msg)
        data = self._extract_json(raw)
        data["doi"] = paper.doi
        return ExtractedKnowledge(**data)

    def reflect_and_plan(self, state: AgentState) -> tuple[bool, str]:
        findings_summary = []
        for ek in state.extracted_knowledge:
            findings_summary.append(
                f"[{ek.doi}] " + "; ".join(ek.core_findings)
            )

        user_msg = (
            f"Initial research question: {state.initial_query}\n"
            f"Current sub-query: {state.current_sub_query}\n"
            f"Iteration: {state.iteration_count}\n"
            f"Papers collected: {len(state.collected_papers)}\n\n"
            f"Extracted knowledge so far:\n"
            + "\n".join(findings_summary)
        )
        raw = self._chat(_REFLECT_SYSTEM, user_msg)
        data = self._extract_json(raw)
        return bool(data["is_resolved"]), str(data["next_action"])
