import json
from typing import Optional

from openai import OpenAI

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
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        config: Optional[LLMConfig] = None,
    ) -> None:
        if config is None and api_key is None:
            config = get_llm_config()
        if config is not None:
            api_key = api_key or config.api_key
            base_url = base_url or config.base_url
            model = model or config.model

        kwargs: dict = {}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)
        self._model = model or "claude-sonnet-4-20250514"

    def _chat(self, system: str, user: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
        )
        content = resp.choices[0].message.content
        if content is None:
            raise ValueError("LLM returned empty response")
        return content.strip()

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
        data = json.loads(raw)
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
        data = json.loads(raw)
        return bool(data["is_resolved"]), str(data["next_action"])
