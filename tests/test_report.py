from unittest.mock import MagicMock, patch

from src.core.report_generator import DraftingModule
from src.schemas.models import (
    AgentState,
    ExtractedKnowledge,
    PaperMetadata,
)

# -- Fixtures ----------------------------------------------------------------

PAPER_1 = PaperMetadata(
    title="Transient absorption of MAPbI3",
    authors=["Wei Liu"],
    doi="10.1021/jpcl.2024.001",
    abstract="TA study of perovskite.",
    year=2024,
    citation_count=15,
)

PAPER_2 = PaperMetadata(
    title="Hot-phonon bottleneck in FAPbBr3",
    authors=["Satoshi Yamamoto"],
    doi="10.1038/s41467.2024.002",
    abstract="Phonon bottleneck study.",
    year=2023,
    citation_count=30,
)

KNOWLEDGE_1 = ExtractedKnowledge(
    doi="10.1021/jpcl.2024.001",
    core_findings=[
        "瞬态吸收信号呈双指数衰减",
        "快组分时间常数约1 ps，对应热载流子冷却",
    ],
    experimental_methods=["飞秒瞬态吸收光谱"],
    limitations="仅研究了薄膜样品",
)

KNOWLEDGE_2 = ExtractedKnowledge(
    doi="10.1038/s41467.2024.002",
    core_findings=[
        "热声子瓶颈效应显著减缓载流子冷却速率",
    ],
    experimental_methods=["时间分辨光致发光"],
)

MOCK_REPORT = (
    "## 研究背景\n\n"
    "钙钛矿材料因其优异的光电性能受到广泛关注。瞬态吸收光谱作为研究"
    "超快载流子动力学的重要手段，被广泛应用于钙钛矿体系的研究中。\n\n"
    "## 核心发现与机制\n\n"
    "研究表明，MAPbI3薄膜的瞬态吸收信号呈双指数衰减特征，"
    "快组分时间常数约1 ps，对应热载流子冷却过程 "
    "[DOI: 10.1021/jpcl.2024.001]。"
    "进一步研究发现，热声子瓶颈效应显著减缓了载流子冷却速率 "
    "[DOI: 10.1038/s41467.2024.002]。\n\n"
    "## 结论与展望\n\n"
    "综上所述，钙钛矿材料中的超快载流子动力学涉及热载流子冷却"
    "和声子瓶颈等多种物理机制。未来研究应关注单晶样品的对比实验，"
    "以及不同组分钙钛矿中载流子动力学的系统比较。"
)


def _build_state() -> AgentState:
    return AgentState(
        initial_query="钙钛矿瞬态吸收光谱超快动力学机制",
        current_sub_query="hot-carrier cooling perovskite",
        collected_papers=[PAPER_1, PAPER_2],
        extracted_knowledge=[KNOWLEDGE_1, KNOWLEDGE_2],
        iteration_count=2,
    )


def _mock_anthropic_response(content: str) -> MagicMock:
    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = content
    resp = MagicMock()
    resp.content = [text_block]
    return resp


def _mock_openai_response(content: str) -> MagicMock:
    message = MagicMock()
    message.content = content
    choice = MagicMock()
    choice.message = message
    resp = MagicMock()
    resp.choices = [choice]
    return resp


# -- Tests -------------------------------------------------------------------


class TestDraftingModule:
    @patch("src.core.report_generator.anthropic.Anthropic")
    def test_report_contains_all_sections(self, mock_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.messages.create.return_value = (
            _mock_anthropic_response(MOCK_REPORT)
        )
        mock_cls.return_value = mock_client

        kb = MagicMock()
        kb.query_knowledge.return_value = ["补充知识点"]

        drafter = DraftingModule(api_key="fake")
        report = drafter.generate_report(_build_state(), kb)

        assert "## 研究背景" in report
        assert "## 核心发现与机制" in report
        assert "## 结论与展望" in report

    @patch("src.core.report_generator.anthropic.Anthropic")
    def test_report_contains_doi_citations(self, mock_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.messages.create.return_value = (
            _mock_anthropic_response(MOCK_REPORT)
        )
        mock_cls.return_value = mock_client

        kb = MagicMock()
        kb.query_knowledge.return_value = []

        drafter = DraftingModule(api_key="fake")
        report = drafter.generate_report(_build_state(), kb)

        assert "[DOI: 10.1021/jpcl.2024.001]" in report
        assert "[DOI: 10.1038/s41467.2024.002]" in report

    @patch("src.core.report_generator.anthropic.Anthropic")
    def test_report_is_nonempty_string(self, mock_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.messages.create.return_value = (
            _mock_anthropic_response(MOCK_REPORT)
        )
        mock_cls.return_value = mock_client

        kb = MagicMock()
        kb.query_knowledge.return_value = []

        drafter = DraftingModule(api_key="fake")
        report = drafter.generate_report(_build_state(), kb)

        assert isinstance(report, str)
        assert len(report) > 100

    @patch("src.core.report_generator.anthropic.Anthropic")
    def test_kb_queried_with_initial_query(self, mock_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.messages.create.return_value = (
            _mock_anthropic_response(MOCK_REPORT)
        )
        mock_cls.return_value = mock_client

        kb = MagicMock()
        kb.query_knowledge.return_value = []

        state = _build_state()
        drafter = DraftingModule(api_key="fake")
        drafter.generate_report(state, kb)

        kb.query_knowledge.assert_called_once_with(
            state.initial_query, top_k=10
        )

    @patch("src.core.report_generator.anthropic.Anthropic")
    def test_context_includes_all_dois(self, mock_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.messages.create.return_value = (
            _mock_anthropic_response(MOCK_REPORT)
        )
        mock_cls.return_value = mock_client

        kb = MagicMock()
        kb.query_knowledge.return_value = []

        drafter = DraftingModule(api_key="fake")
        ctx = drafter._build_knowledge_context(_build_state(), kb)

        assert "10.1021/jpcl.2024.001" in ctx
        assert "10.1038/s41467.2024.002" in ctx
        assert "瞬态吸收信号呈双指数衰减" in ctx

    @patch("src.core.report_generator.OpenAI")
    @patch("src.core.report_generator.anthropic.Anthropic")
    def test_openai_provider_generates_report(
        self,
        mock_anthropic_cls: MagicMock,
        mock_openai_cls: MagicMock,
    ) -> None:
        openai_client = MagicMock()
        openai_client.chat.completions.create.return_value = _mock_openai_response(
            MOCK_REPORT
        )
        mock_openai_cls.return_value = openai_client

        kb = MagicMock()
        kb.query_knowledge.return_value = []

        drafter = DraftingModule(
            provider="openai",
            api_key="fake",
            model="gpt-4o-mini",
        )
        report = drafter.generate_report(_build_state(), kb)

        assert "## 研究背景" in report
        mock_openai_cls.assert_called_once()
        mock_anthropic_cls.assert_not_called()
        openai_client.chat.completions.create.assert_called_once()
