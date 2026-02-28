import pytest
from pydantic import ValidationError

from src.schemas.models import AgentState, ExtractedKnowledge, PaperMetadata


class TestPaperMetadata:
    def test_valid_paper(self) -> None:
        paper = PaperMetadata(
            title="Ultrafast exciton dynamics in 2D perovskites",
            authors=["Alice Zhang", "Bob Li", "Carol Wang"],
            doi="10.1021/acs.nanolett.2024.001",
            abstract=(
                "We investigate ultrafast exciton dynamics in two-dimensional "
                "hybrid perovskites using transient absorption spectroscopy. "
                "Sub-picosecond exciton formation and relaxation pathways are "
                "resolved, revealing strong many-body interactions."
            ),
            year=2024,
            citation_count=42,
            pdf_url="https://example.com/paper.pdf",
        )
        assert paper.title == "Ultrafast exciton dynamics in 2D perovskites"
        assert len(paper.authors) == 3
        assert paper.year == 2024
        assert paper.pdf_url is not None

    def test_pdf_url_optional(self) -> None:
        paper = PaperMetadata(
            title="Test",
            authors=["A"],
            doi="10.1000/test",
            abstract="abstract",
            year=2023,
            citation_count=0,
        )
        assert paper.pdf_url is None

    def test_negative_citation_count_rejected(self) -> None:
        with pytest.raises(ValidationError):
            PaperMetadata(
                title="Test",
                authors=["A"],
                doi="10.1000/test",
                abstract="abstract",
                year=2023,
                citation_count=-1,
            )


class TestExtractedKnowledge:
    def test_valid_knowledge(self) -> None:
        ek = ExtractedKnowledge(
            doi="10.1021/acs.nanolett.2024.001",
            core_findings=[
                "Exciton formation occurs within 200 fs",
                "Strong exciton-exciton annihilation observed",
            ],
            experimental_methods=["transient absorption spectroscopy", "PL decay"],
            limitations="Only studied at room temperature",
        )
        assert len(ek.core_findings) == 2
        assert ek.limitations is not None

    def test_limitations_optional(self) -> None:
        ek = ExtractedKnowledge(
            doi="10.1000/test",
            core_findings=["finding"],
            experimental_methods=["method"],
        )
        assert ek.limitations is None


class TestAgentState:
    def test_full_roundtrip(self) -> None:
        paper = PaperMetadata(
            title="Ultrafast exciton dynamics in 2D perovskites",
            authors=["Alice Zhang"],
            doi="10.1021/acs.nanolett.2024.001",
            abstract="Transient absorption study of 2D perovskites.",
            year=2024,
            citation_count=42,
        )
        knowledge = ExtractedKnowledge(
            doi=paper.doi,
            core_findings=["Fast exciton relaxation"],
            experimental_methods=["transient absorption spectroscopy"],
        )
        state = AgentState(
            initial_query="2D perovskite exciton dynamics",
            current_sub_query="ultrafast spectroscopy methods",
            collected_papers=[paper],
            extracted_knowledge=[knowledge],
            iteration_count=1,
        )
        assert len(state.collected_papers) == 1
        assert state.collected_papers[0].doi == state.extracted_knowledge[0].doi
        assert state.iteration_count == 1

    def test_defaults(self) -> None:
        state = AgentState(initial_query="test query")
        assert state.current_sub_query == ""
        assert state.collected_papers == []
        assert state.extracted_knowledge == []
        assert state.iteration_count == 0

    def test_negative_iteration_rejected(self) -> None:
        with pytest.raises(ValidationError):
            AgentState(initial_query="test", iteration_count=-1)
