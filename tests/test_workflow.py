import json
from unittest.mock import MagicMock, call

from main import ResearchAgent
from src.schemas.models import ExtractedKnowledge, PaperMetadata

# -- Fixtures ----------------------------------------------------------------

PAPER_A = PaperMetadata(
    title="Ultrafast carrier dynamics in MAPbI3",
    authors=["Alice Zhang"],
    doi="10.1021/iter1.001",
    abstract="Transient absorption reveals bi-exponential decay.",
    year=2024,
    citation_count=10,
)

PAPER_B = PaperMetadata(
    title="Hot-carrier cooling in halide perovskites",
    authors=["Bob Li"],
    doi="10.1021/iter2.001",
    abstract="Hot-phonon bottleneck slows carrier cooling.",
    year=2023,
    citation_count=25,
)

KNOWLEDGE_A = ExtractedKnowledge(
    doi="10.1021/iter1.001",
    core_findings=["Bi-exponential decay in TA signal"],
    experimental_methods=["transient absorption"],
)

KNOWLEDGE_B = ExtractedKnowledge(
    doi="10.1021/iter2.001",
    core_findings=["Hot-phonon bottleneck effect observed"],
    experimental_methods=["time-resolved PL"],
)


def _make_agent(
    search_side_effect: list,
    summarize_side_effect: list,
    reflect_side_effect: list,
) -> ResearchAgent:
    retriever = MagicMock()
    retriever.search_papers.side_effect = search_side_effect

    analyzer = MagicMock()
    analyzer.summarize_paper.side_effect = summarize_side_effect
    analyzer.reflect_and_plan.side_effect = reflect_side_effect

    kb = MagicMock()

    agent = ResearchAgent(
        retriever=retriever,
        analyzer=analyzer,
        knowledge_base=kb,
    )
    return agent


# -- Tests -------------------------------------------------------------------


class TestResearchAgentLoop:
    def test_resolves_after_two_iterations(self) -> None:
        """Iter 1: unresolved -> new query. Iter 2: resolved -> break."""
        agent = _make_agent(
            search_side_effect=[[PAPER_A], [PAPER_B]],
            summarize_side_effect=[KNOWLEDGE_A, KNOWLEDGE_B],
            reflect_side_effect=[
                (False, "hot-carrier cooling mechanism perovskite"),
                (True, "Summarize findings"),
            ],
        )

        state = agent.run("transient absorption mechanism", max_iterations=5)

        assert state.iteration_count == 2
        assert len(state.collected_papers) == 2
        assert len(state.extracted_knowledge) == 2

    def test_sub_query_updated_between_iterations(self) -> None:
        agent = _make_agent(
            search_side_effect=[[PAPER_A], [PAPER_B]],
            summarize_side_effect=[KNOWLEDGE_A, KNOWLEDGE_B],
            reflect_side_effect=[
                (False, "hot-carrier cooling mechanism"),
                (True, "done"),
            ],
        )

        state = agent.run("transient absorption", max_iterations=5)

        # After iter 1, sub_query should have been updated
        retriever = agent._retriever
        assert retriever.search_papers.call_count == 2
        second_call_query = retriever.search_papers.call_args_list[1][0][0]
        assert second_call_query == "hot-carrier cooling mechanism"

    def test_stops_at_max_iterations(self) -> None:
        """Never resolved — should stop at max_iterations."""
        agent = _make_agent(
            search_side_effect=[[PAPER_A], [PAPER_B], [PAPER_A]],
            summarize_side_effect=[KNOWLEDGE_A, KNOWLEDGE_B, KNOWLEDGE_A],
            reflect_side_effect=[
                (False, "query2"),
                (False, "query3"),
                (False, "query4"),
            ],
        )

        state = agent.run("initial", max_iterations=3)

        assert state.iteration_count == 3

    def test_knowledge_stored_in_kb(self) -> None:
        agent = _make_agent(
            search_side_effect=[[PAPER_A]],
            summarize_side_effect=[KNOWLEDGE_A],
            reflect_side_effect=[(True, "done")],
        )

        agent.run("test", max_iterations=3)

        kb = agent._kb
        kb.add_knowledge.assert_called_once_with(KNOWLEDGE_A)

    def test_summarize_called_with_abstract_as_text(self) -> None:
        agent = _make_agent(
            search_side_effect=[[PAPER_A]],
            summarize_side_effect=[KNOWLEDGE_A],
            reflect_side_effect=[(True, "done")],
        )

        agent.run("test", max_iterations=3)

        analyzer = agent._analyzer
        analyzer.summarize_paper.assert_called_once_with(
            PAPER_A, PAPER_A.abstract
        )

    def test_empty_search_results_still_reflects(self) -> None:
        """If retriever returns nothing, reflect should still be called."""
        agent = _make_agent(
            search_side_effect=[[]],
            summarize_side_effect=[],
            reflect_side_effect=[(True, "no papers found")],
        )

        state = agent.run("obscure topic", max_iterations=3)

        assert state.iteration_count == 1
        assert len(state.collected_papers) == 0
        agent._analyzer.reflect_and_plan.assert_called_once()
