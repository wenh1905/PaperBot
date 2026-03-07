from __future__ import annotations

from pydantic import BaseModel, Field


class PaperMetadata(BaseModel):
    title: str
    authors: list[str]
    doi: str
    abstract: str
    year: int
    citation_count: int = Field(ge=0)
    pdf_url: str | None = None


class ExtractedKnowledge(BaseModel):
    doi: str
    core_findings: list[str]
    experimental_methods: list[str]
    limitations: str | None = None


class AgentState(BaseModel):
    initial_query: str
    current_sub_query: str = ""
    collected_papers: list[PaperMetadata] = Field(default_factory=list)
    extracted_knowledge: list[ExtractedKnowledge] = Field(default_factory=list)
    iteration_count: int = Field(default=0, ge=0)
