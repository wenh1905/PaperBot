"""Report generation module — produces structured Chinese academic reviews."""

from __future__ import annotations

from src.core.config import LLMConfig
from src.core.llm_client import BaseLLMClient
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


class DraftingModule(BaseLLMClient):
    """Generates structured Chinese academic reports from research state."""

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

    def _build_knowledge_context(
        self, state: AgentState, kb: KnowledgeBase,
    ) -> str:
        """Assemble all knowledge into a structured context string."""
        lines: list[str] = []

        for ek in state.extracted_knowledge:
            lines.append(f"DOI: {ek.doi}")
            for f in ek.core_findings:
                lines.append(f"  - 发现: {f}")
            for m in ek.experimental_methods:
                lines.append(f"  - 方法: {m}")
            if ek.limitations:
                lines.append(f"  - 局限: {ek.limitations}")
            lines.append("")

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

        return self._chat(_REPORT_SYSTEM, user_msg, temperature=0.3)
