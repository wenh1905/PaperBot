from __future__ import annotations

import json
import re

from src.core.config import LLMConfig
from src.core.llm_client import BaseLLMClient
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


class LiteratureAnalyzer(BaseLLMClient):
    """LLM-powered paper analysis and research planning."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        config: LLMConfig | None = None,
    ) -> None:
        super().__init__(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            config=config,
        )

    @staticmethod
    def _extract_json(text: str) -> dict:
        """Extract JSON object from LLM response, stripping markdown fences."""
        text = text.strip()
        # Try direct parse first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        # Strip ```json ... ``` fences
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if m:
            return json.loads(m.group(1))
        # Last resort: find first JSON object using raw_decode (avoids greedy
        # regex matching past the correct closing brace)
        idx = text.find("{")
        if idx != -1:
            decoder = json.JSONDecoder()
            obj, _ = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                return obj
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
