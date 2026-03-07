import json
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.core.reasoning import LiteratureAnalyzer
from src.schemas.models import AgentState, ExtractedKnowledge, PaperMetadata

# -- Fixtures ----------------------------------------------------------------

SAMPLE_PAPER = PaperMetadata(
    title="Transient absorption spectroscopy of MAPbI3 thin films",
    authors=["Wei Liu", "Satoshi Yamamoto"],
    doi="10.1021/acs.jpclett.2024.00123",
    abstract=(
        "We study ultrafast carrier dynamics in MAPbI3 using "
        "femtosecond transient absorption spectroscopy."
    ),
    year=2024,
    citation_count=12,
)

SAMPLE_TEXT = (
    "Transient absorption measurements reveal a bi-exponential decay "
    "of the photo-induced signal. The fast component (~1 ps) corresponds "
    "to a red-shifted absorption feature, while the slow component (~50 ps) "
    "shows a blue-shifted signature. We attribute the fast process to "
    "hot-carrier cooling and the slow process to band-edge recombination."
)

# Mock LLM responses
MOCK_SUMMARIZE_RESPONSE = json.dumps({
    "doi": "10.1021/acs.jpclett.2024.00123",
    "core_findings": [
        "Bi-exponential decay observed in transient absorption signal",
        "Fast component (~1 ps) shows red-shifted feature attributed to hot-carrier cooling",
        "Slow component (~50 ps) shows blue-shifted feature attributed to band-edge recombination",
    ],
    "experimental_methods": [
        "femtosecond transient absorption spectroscopy",
    ],
    "limitations": "Only MAPbI3 thin films studied; no single-crystal comparison",
})

MOCK_REFLECT_RESPONSE = json.dumps({
    "is_resolved": False,
    "next_action": "microscopic mechanism of blue-shift and red-shift in transient absorption perovskite",
})

MOCK_REFLECT_RESOLVED = json.dumps({
    "is_resolved": True,
    "next_action": "Summarize hot-carrier cooling and band-edge recombination mechanisms",
})


def _mock_anthropic_response(content: str) -> MagicMock:
    """Build a mock that mimics anthropic Messages response."""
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


def _build_state() -> AgentState:
    """Build the scenario state: TA spectroscopy with one knowledge entry."""
    knowledge = ExtractedKnowledge(
        doi="10.1021/acs.jpclett.2024.00123",
        core_findings=[
            "实验观察到瞬态吸收信号具有双指数衰减特征",
            "快组分对应的信号红移",
            "慢组分对应信号蓝移",
        ],
        experimental_methods=["femtosecond transient absorption spectroscopy"],
        limitations=None,
    )
    return AgentState(
        initial_query="探究瞬态吸收光谱机制",
        current_sub_query="transient absorption spectroscopy mechanism perovskite",
        collected_papers=[SAMPLE_PAPER],
        extracted_knowledge=[knowledge],
        iteration_count=1,
    )


# -- Tests: summarize_paper -------------------------------------------------


class TestSummarizePaper:
    @patch("src.core.llm_client.anthropic.Anthropic")
    def test_returns_extracted_knowledge(self, mock_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _mock_anthropic_response(
            MOCK_SUMMARIZE_RESPONSE
        )
        mock_cls.return_value = mock_client

        analyzer = LiteratureAnalyzer(api_key="fake-key")
        result = analyzer.summarize_paper(SAMPLE_PAPER, SAMPLE_TEXT)

        assert isinstance(result, ExtractedKnowledge)
        assert result.doi == SAMPLE_PAPER.doi

    @patch("src.core.llm_client.anthropic.Anthropic")
    def test_core_findings_parsed(self, mock_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _mock_anthropic_response(
            MOCK_SUMMARIZE_RESPONSE
        )
        mock_cls.return_value = mock_client

        analyzer = LiteratureAnalyzer(api_key="fake-key")
        result = analyzer.summarize_paper(SAMPLE_PAPER, SAMPLE_TEXT)

        assert len(result.core_findings) == 3
        assert any("red-shift" in f for f in result.core_findings)
        assert any("blue-shift" in f for f in result.core_findings)

    @patch("src.core.llm_client.anthropic.Anthropic")
    def test_experimental_methods_parsed(self, mock_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _mock_anthropic_response(
            MOCK_SUMMARIZE_RESPONSE
        )
        mock_cls.return_value = mock_client

        analyzer = LiteratureAnalyzer(api_key="fake-key")
        result = analyzer.summarize_paper(SAMPLE_PAPER, SAMPLE_TEXT)

        assert "femtosecond transient absorption spectroscopy" in result.experimental_methods
        assert result.limitations is not None


# -- Tests: reflect_and_plan ------------------------------------------------


class TestReflectAndPlan:
    @patch("src.core.llm_client.anthropic.Anthropic")
    def test_unresolved_returns_false_with_next_query(
        self, mock_cls: MagicMock
    ) -> None:
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _mock_anthropic_response(
            MOCK_REFLECT_RESPONSE
        )
        mock_cls.return_value = mock_client

        analyzer = LiteratureAnalyzer(api_key="fake-key")
        is_resolved, next_action = analyzer.reflect_and_plan(_build_state())

        assert is_resolved is False
        assert isinstance(next_action, str)
        assert len(next_action) > 0

    @patch("src.core.llm_client.anthropic.Anthropic")
    def test_next_query_targets_blueshift_redshift_mechanism(
        self, mock_cls: MagicMock
    ) -> None:
        """The mock LLM should suggest digging into the microscopic origin
        of the blue-shift / red-shift observed in TA spectroscopy."""
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _mock_anthropic_response(
            MOCK_REFLECT_RESPONSE
        )
        mock_cls.return_value = mock_client

        analyzer = LiteratureAnalyzer(api_key="fake-key")
        _, next_action = analyzer.reflect_and_plan(_build_state())

        next_lower = next_action.lower()
        assert "blue-shift" in next_lower or "red-shift" in next_lower or "mechanism" in next_lower

    @patch("src.core.llm_client.anthropic.Anthropic")
    def test_resolved_returns_true(self, mock_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _mock_anthropic_response(
            MOCK_REFLECT_RESOLVED
        )
        mock_cls.return_value = mock_client

        analyzer = LiteratureAnalyzer(api_key="fake-key")
        is_resolved, next_action = analyzer.reflect_and_plan(_build_state())

        assert is_resolved is True
        assert "summarize" in next_action.lower() or "mechanism" in next_action.lower()


class TestProviderSwitch:
    @patch("src.core.llm_client.OpenAI")
    @patch("src.core.llm_client.anthropic.Anthropic")
    def test_openai_provider_uses_chat_completions(
        self,
        mock_anthropic_cls: MagicMock,
        mock_openai_cls: MagicMock,
    ) -> None:
        openai_client = MagicMock()
        openai_client.chat.completions.create.return_value = _mock_openai_response(
            MOCK_SUMMARIZE_RESPONSE
        )
        mock_openai_cls.return_value = openai_client

        analyzer = LiteratureAnalyzer(
            provider="openai",
            api_key="fake-key",
            model="gpt-4o-mini",
        )
        result = analyzer.summarize_paper(SAMPLE_PAPER, SAMPLE_TEXT)

        assert isinstance(result, ExtractedKnowledge)
        assert result.doi == SAMPLE_PAPER.doi
        mock_openai_cls.assert_called_once()
        mock_anthropic_cls.assert_not_called()
        openai_client.chat.completions.create.assert_called_once()
