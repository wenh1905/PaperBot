from typing import Optional

from types import SimpleNamespace
try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - exercised in runtime envs only
    OpenAI = None
try:
    import anthropic
except ImportError:  # pragma: no cover - exercised in runtime envs only
    anthropic = SimpleNamespace(Anthropic=None)

from src.core.config import LLMConfig, get_llm_config
from src.memory.vector_store import KnowledgeBase
from src.schemas.models import AgentState

_REPORT_SYSTEM = (
    "你是一位学术综述写作助手。根据提供的研究问题和已提取的知识点，"
    "撰写一篇结构化的中文学术综述报告。\n\n"
    "严格要求：\n"
    "1. 报告必须包含以下三个章节标题（用 ## 标记）：\n"
    "   ## 研究背景\n"
    "   ## 核心发现与机制\n"
    "   ## 结论与展望\n"
    "2. 在正文中引用观点时，必须在对应句子末尾标注出处，"
    "格式为 [DOI: xxx]。\n"
    "3. 语言流畅、逻辑清晰，适合学术阅读。"
)


class DraftingModule:
    """Generates structured Chinese academic reports from research state."""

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

    def _build_knowledge_context(
        self, state: AgentState, kb: KnowledgeBase,
    ) -> str:
        """Assemble all knowledge into a structured context string."""
        lines: list[str] = []

        # From AgentState extracted_knowledge (authoritative, with DOI)
        for ek in state.extracted_knowledge:
            lines.append(f"DOI: {ek.doi}")
            for f in ek.core_findings:
                lines.append(f"  - 发现: {f}")
            for m in ek.experimental_methods:
                lines.append(f"  - 方法: {m}")
            if ek.limitations:
                lines.append(f"  - 局限: {ek.limitations}")
            lines.append("")

        # Supplement with vector-retrieved context
        retrieved = kb.query_knowledge(state.initial_query, top_k=10)
        if retrieved:
            lines.append("向量检索补充知识点:")
            for doc in retrieved:
                lines.append(f"  - {doc}")

        return "\n".join(lines)

    def generate_report(self, state: AgentState, kb: KnowledgeBase) -> str:
        context = self._build_knowledge_context(state, kb)

        user_msg = (
            f"研究问题: {state.initial_query}\n\n"
            f"已收集论文数: {len(state.collected_papers)}\n"
            f"迭代轮次: {state.iteration_count}\n\n"
            f"提取的知识点:\n{context}"
        )

        if self._provider == "claude":
            resp = self._client.messages.create(
                model=self._model,
                max_tokens=4096,
                system=_REPORT_SYSTEM,
                messages=[{"role": "user", "content": user_msg}],
                temperature=0.3,
            )
            block = resp.content[0]
            if block.type != "text":
                raise ValueError("LLM returned non-text response")
            return block.text.strip()

        resp = self._client.chat.completions.create(
            model=self._model,
            max_tokens=4096,
            messages=[
                {"role": "system", "content": _REPORT_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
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
