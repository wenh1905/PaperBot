from __future__ import annotations

from typing import Any

import logging
import re
import time
from pathlib import Path

import requests

try:
    import pymupdf
except ImportError:  # pragma: no cover
    pymupdf = None

logger = logging.getLogger(__name__)

from src.schemas.models import PaperMetadata

_API_BASE = "https://api.semanticscholar.org/graph/v1"
_SEARCH_FIELDS = "title,authors,externalIds,abstract,year,citationCount,openAccessPdf"


class SemanticScholarRetriever:
    """Thin wrapper around the Semantic Scholar Graph API."""

    _MAX_RETRIES = 4
    _BASE_DELAY = 3.0

    def __init__(self, api_key: str | None = None, timeout: int = 30) -> None:
        self._timeout = timeout
        self._headers: dict[str, str] = {}
        if api_key:
            self._headers["x-api-key"] = api_key

    def search_papers(self, query: str, limit: int = 5) -> list[PaperMetadata]:
        url = f"{_API_BASE}/paper/search"
        params = {"query": query, "limit": limit, "fields": _SEARCH_FIELDS}

        last_exc: Exception | None = None
        for attempt in range(self._MAX_RETRIES + 1):
            try:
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
            except (requests.exceptions.ConnectionError,
                    requests.exceptions.Timeout) as exc:
                if attempt < self._MAX_RETRIES:
                    delay = self._BASE_DELAY * (2 ** attempt)
                    logger.warning(
                        "Semantic Scholar network error, retry %d/%d in %.1fs: %s",
                        attempt + 1, self._MAX_RETRIES, delay, exc,
                    )
                    time.sleep(delay)
                    last_exc = exc
                else:
                    raise
            except requests.exceptions.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else 0
                if status in (429, 500, 502, 503) and attempt < self._MAX_RETRIES:
                    delay = self._BASE_DELAY * (2 ** attempt)
                    logger.warning(
                        "Semantic Scholar HTTP %s, retry %d/%d in %.1fs",
                        status, attempt + 1, self._MAX_RETRIES, delay,
                    )
                    time.sleep(delay)
                    last_exc = exc
                else:
                    raise
        raise last_exc  # type: ignore[misc]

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

    def download_pdf(
        self, paper: PaperMetadata, output_dir: str,
    ) -> Path | None:
        """Download paper PDF to output_dir. Returns file path or None."""
        if not paper.pdf_url:
            return None
        safe_doi = re.sub(r"[^\w.\-]", "_", paper.doi)
        dest = Path(output_dir) / f"{safe_doi}.pdf"
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            resp = requests.get(
                paper.pdf_url, timeout=self._timeout,
            )
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            logger.info("Downloaded PDF: %s", dest.name)
            return dest
        except (requests.exceptions.RequestException, OSError) as exc:
            logger.warning("PDF download failed for %s: %s", paper.doi, exc)
            return None

    @staticmethod
    def extract_pdf_text(pdf_path: Path, max_pages: int = 30) -> str | None:
        """Extract text from a PDF file using PyMuPDF. Returns None on failure."""
        if pymupdf is None:
            logger.warning("pymupdf not installed, cannot extract PDF text")
            return None
        try:
            doc = pymupdf.open(str(pdf_path))
            pages = min(len(doc), max_pages)
            text_parts: list[str] = []
            for i in range(pages):
                text_parts.append(doc[i].get_text())
            doc.close()
            full_text = "\n".join(text_parts).strip()
            return full_text if full_text else None
        except Exception as exc:
            logger.warning("PDF text extraction failed for %s: %s", pdf_path, exc)
            return None
