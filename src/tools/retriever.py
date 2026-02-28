from typing import Any

import requests

from src.schemas.models import PaperMetadata

_API_BASE = "https://api.semanticscholar.org/graph/v1"
_SEARCH_FIELDS = "title,authors,externalIds,abstract,year,citationCount,openAccessPdf"


class SemanticScholarRetriever:
    """Thin wrapper around the Semantic Scholar Graph API."""

    def __init__(self, api_key: str | None = None, timeout: int = 15) -> None:
        self._timeout = timeout
        self._headers: dict[str, str] = {}
        if api_key:
            self._headers["x-api-key"] = api_key

    def search_papers(self, query: str, limit: int = 5) -> list[PaperMetadata]:
        url = f"{_API_BASE}/paper/search"
        params = {"query": query, "limit": limit, "fields": _SEARCH_FIELDS}

        resp = requests.get(
            url, params=params, headers=self._headers, timeout=self._timeout
        )
        resp.raise_for_status()

        raw_papers: list[dict[str, Any]] = resp.json().get("data", [])
        return [
            paper
            for item in raw_papers
            if (paper := self._parse_paper(item)) is not None
        ]

    @staticmethod
    def _parse_paper(item: dict[str, Any]) -> PaperMetadata | None:
        doi = (item.get("externalIds") or {}).get("DOI")
        if not doi:
            return None

        title = item.get("title") or ""
        abstract = item.get("abstract") or ""
        if not title or not abstract:
            return None

        authors = [a["name"] for a in (item.get("authors") or []) if "name" in a]
        year = item.get("year")
        if year is None:
            return None

        citation_count = item.get("citationCount") or 0
        oap = item.get("openAccessPdf")
        pdf_url = oap["url"] if isinstance(oap, dict) and "url" in oap else None

        return PaperMetadata(
            title=title,
            authors=authors,
            doi=doi,
            abstract=abstract,
            year=year,
            citation_count=citation_count,
            pdf_url=pdf_url,
        )
