import logging
from pathlib import Path

import requests

from src.core.reasoning import LiteratureAnalyzer
from src.memory.vector_store import KnowledgeBase
from src.schemas.models import AgentState, PaperMetadata
from src.tools.retriever import SemanticScholarRetriever

logger = logging.getLogger(__name__)


class ResearchAgent:
    """Orchestrates the literature research loop."""

    def __init__(
        self,
        retriever: SemanticScholarRetriever,
        analyzer: LiteratureAnalyzer,
        knowledge_base: KnowledgeBase,
    ) -> None:
        self._retriever = retriever
        self._analyzer = analyzer
        self._kb = knowledge_base

    def run(
        self,
        initial_query: str,
        max_iterations: int = 3,
        output_dir: str | None = None,
    ) -> AgentState:
        state = AgentState(
            initial_query=initial_query,
            current_sub_query=initial_query,
        )

        logger.info("Starting research: %s", initial_query)

        while state.iteration_count < max_iterations:
            state.iteration_count += 1
            logger.info(
                "=== Iteration %d/%d | Query: %s ===",
                state.iteration_count,
                max_iterations,
                state.current_sub_query,
            )

            # 1. Retrieve papers
            try:
                papers = self._retriever.search_papers(state.current_sub_query)
            except (requests.exceptions.RequestException, OSError) as exc:
                logger.warning("Retrieval failed, skipping iteration: %s", exc)
                papers = []
            # Filter out papers without abstract (already done in retriever,
            # but guard against future changes)
            papers = [p for p in papers if p.abstract]
            logger.info("Retrieved %d papers with abstracts", len(papers))

            # 1.5 Download PDFs and extract full text when possible
            pdf_texts: dict[str, str] = {}
            if output_dir:
                pdf_dir = str(Path(output_dir) / "pdfs")
                for paper in papers:
                    pdf_path = self._retriever.download_pdf(paper, pdf_dir)
                    if pdf_path is not None:
                        full_text = self._retriever.extract_pdf_text(pdf_path)
                        if full_text:
                            pdf_texts[paper.doi] = full_text

            # 2. Extract knowledge from each paper
            for paper in papers:
                text = pdf_texts.get(paper.doi, paper.abstract)
                knowledge = self._analyzer.summarize_paper(paper, text)
                state.collected_papers.append(paper)
                state.extracted_knowledge.append(knowledge)
                self._kb.add_knowledge(knowledge)
                logger.info(
                    "  [%s] %s", paper.doi, paper.title,
                )
                for finding in knowledge.core_findings:
                    logger.info("    -> %s", finding)

            # 3. Reflect and plan
            is_resolved, next_action = self._analyzer.reflect_and_plan(state)
            logger.info(
                "Reflect: resolved=%s | next_action=%s",
                is_resolved,
                next_action,
            )

            if is_resolved:
                logger.info("Research resolved. Stopping.")
                break

            state.current_sub_query = next_action

        logger.info(
            "Done. %d papers, %d knowledge entries, %d iterations.",
            len(state.collected_papers),
            len(state.extracted_knowledge),
            state.iteration_count,
        )
        return state
