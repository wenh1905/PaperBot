from unittest.mock import MagicMock, patch

import pytest
import requests

from src.schemas.models import PaperMetadata
from src.tools.retriever import SemanticScholarRetriever

# -- Fixtures ----------------------------------------------------------------

QUERY = "exciton-phonon coupling FAPbBr3"

MOCK_API_RESPONSE = {
    "total": 2,
    "offset": 0,
    "data": [
        {
            "paperId": "abc123",
            "title": "Exciton-phonon coupling in FAPbBr3 single crystals",
            "authors": [
                {"authorId": "1", "name": "Yuki Tanaka"},
                {"authorId": "2", "name": "Maria Schmidt"},
            ],
            "externalIds": {"DOI": "10.1021/acsnano.2024.99999", "CorpusId": 12345},
            "abstract": (
                "We report temperature-dependent photoluminescence measurements "
                "revealing strong exciton-phonon coupling in FAPbBr3 single crystals. "
                "A Huang-Rhys factor of 1.8 is extracted from the Stokes shift analysis."
            ),
            "year": 2024,
            "citationCount": 17,
            "openAccessPdf": {"url": "https://example.com/paper_a.pdf", "status": "GREEN"},
        },
        {
            "paperId": "def456",
            "title": "Polaron formation driven by exciton-phonon interaction in lead-bromide perovskites",
            "authors": [
                {"authorId": "3", "name": "James Chen"},
            ],
            "externalIds": {"DOI": "10.1038/s41467-2024-00001-z"},
            "abstract": (
                "Using ultrafast mid-IR spectroscopy we observe polaron formation "
                "within 300 fs in FAPbBr3 thin films, governed by Frohlich coupling."
            ),
            "year": 2023,
            "citationCount": 53,
            "openAccessPdf": None,
        },
    ],
}

# Item with no DOI — should be skipped by parser
ITEM_NO_DOI = {
    "paperId": "ghost",
    "title": "Ghost paper",
    "authors": [],
    "externalIds": {"CorpusId": 99},
    "abstract": "No DOI here.",
    "year": 2020,
    "citationCount": 0,
    "openAccessPdf": None,
}


def _mock_response(json_data: dict, status: int = 200) -> MagicMock:
    mock = MagicMock(spec=requests.Response)
    mock.status_code = status
    mock.json.return_value = json_data
    mock.raise_for_status.return_value = None
    return mock


# -- Tests: search_papers ----------------------------------------------------


class TestSearchPapers:
    @patch("src.tools.retriever.requests.get")
    def test_returns_paper_metadata_list(self, mock_get: MagicMock) -> None:
        mock_get.return_value = _mock_response(MOCK_API_RESPONSE)
        retriever = SemanticScholarRetriever()

        results = retriever.search_papers(QUERY, limit=5)

        assert isinstance(results, list)
        assert len(results) == 2
        assert all(isinstance(p, PaperMetadata) for p in results)

    @patch("src.tools.retriever.requests.get")
    def test_first_paper_fields(self, mock_get: MagicMock) -> None:
        mock_get.return_value = _mock_response(MOCK_API_RESPONSE)
        retriever = SemanticScholarRetriever()

        paper = retriever.search_papers(QUERY)[0]

        assert paper.title == "Exciton-phonon coupling in FAPbBr3 single crystals"
        assert paper.doi == "10.1021/acsnano.2024.99999"
        assert paper.authors == ["Yuki Tanaka", "Maria Schmidt"]
        assert paper.year == 2024
        assert paper.citation_count == 17
        assert paper.pdf_url == "https://example.com/paper_a.pdf"

    @patch("src.tools.retriever.requests.get")
    def test_missing_pdf_url_is_none(self, mock_get: MagicMock) -> None:
        mock_get.return_value = _mock_response(MOCK_API_RESPONSE)
        retriever = SemanticScholarRetriever()

        paper = retriever.search_papers(QUERY)[1]

        assert paper.pdf_url is None
        assert paper.citation_count == 53

    @patch("src.tools.retriever.requests.get")
    def test_passes_query_and_limit_to_api(self, mock_get: MagicMock) -> None:
        mock_get.return_value = _mock_response({"data": []})
        retriever = SemanticScholarRetriever()

        retriever.search_papers(QUERY, limit=10)

        _, kwargs = mock_get.call_args
        assert kwargs["params"]["query"] == QUERY
        assert kwargs["params"]["limit"] == 10


# -- Tests: edge cases -------------------------------------------------------


class TestParserEdgeCases:
    @patch("src.tools.retriever.requests.get")
    def test_skips_items_without_doi(self, mock_get: MagicMock) -> None:
        response_data = {"data": [ITEM_NO_DOI, MOCK_API_RESPONSE["data"][0]]}
        mock_get.return_value = _mock_response(response_data)

        results = SemanticScholarRetriever().search_papers(QUERY)

        assert len(results) == 1
        assert results[0].doi == "10.1021/acsnano.2024.99999"

    @patch("src.tools.retriever.requests.get")
    def test_empty_response(self, mock_get: MagicMock) -> None:
        mock_get.return_value = _mock_response({"data": []})

        results = SemanticScholarRetriever().search_papers(QUERY)

        assert results == []

    @patch("src.tools.retriever.requests.get")
    def test_http_error_propagates(self, mock_get: MagicMock) -> None:
        mock_resp = _mock_response({}, status=500)
        http_err = requests.HTTPError("500 Server Error", response=mock_resp)
        mock_resp.raise_for_status.side_effect = http_err
        mock_get.return_value = mock_resp

        with pytest.raises(requests.HTTPError):
            SemanticScholarRetriever().search_papers(QUERY)

    @patch("src.tools.retriever.time.sleep")
    @patch("src.tools.retriever.requests.get")
    def test_retries_on_http_500_then_succeeds(
        self, mock_get: MagicMock, mock_sleep: MagicMock,
    ) -> None:
        """First call returns 500 (triggers retry), second call succeeds."""
        fail_resp = _mock_response({}, status=500)
        http_err = requests.HTTPError("500 Server Error", response=fail_resp)
        fail_resp.raise_for_status.side_effect = http_err

        ok_resp = _mock_response(MOCK_API_RESPONSE)

        mock_get.side_effect = [fail_resp, ok_resp]

        results = SemanticScholarRetriever().search_papers(QUERY)

        assert len(results) == 2
        assert mock_get.call_count == 2
        mock_sleep.assert_called_once()

    @patch("src.tools.retriever.time.sleep")
    @patch("src.tools.retriever.requests.get")
    def test_retries_on_429_then_succeeds(
        self, mock_get: MagicMock, mock_sleep: MagicMock,
    ) -> None:
        fail_resp = _mock_response({}, status=429)
        http_err = requests.HTTPError("429 Too Many Requests", response=fail_resp)
        fail_resp.raise_for_status.side_effect = http_err

        ok_resp = _mock_response(MOCK_API_RESPONSE)
        mock_get.side_effect = [fail_resp, ok_resp]

        results = SemanticScholarRetriever().search_papers(QUERY)

        assert len(results) == 2
        mock_sleep.assert_called_once()

    @patch("src.tools.retriever.requests.get")
    def test_http_403_not_retried(self, mock_get: MagicMock) -> None:
        """Non-retryable status codes should raise immediately."""
        fail_resp = _mock_response({}, status=403)
        http_err = requests.HTTPError("403 Forbidden", response=fail_resp)
        fail_resp.raise_for_status.side_effect = http_err
        mock_get.return_value = fail_resp

        with pytest.raises(requests.HTTPError):
            SemanticScholarRetriever().search_papers(QUERY)

        assert mock_get.call_count == 1


# -- Tests: download_pdf ----------------------------------------------------


class TestDownloadPdf:
    @patch("src.tools.retriever.requests.get")
    def test_downloads_pdf_to_output_dir(
        self, mock_get: MagicMock, tmp_path: pytest.TempPathFactory
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.content = b"%PDF-1.4 fake content"
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        paper = PaperMetadata(
            title="Test Paper",
            authors=["A"],
            doi="10.1234/test.001",
            abstract="Abstract.",
            year=2024,
            citation_count=0,
            pdf_url="https://example.com/paper.pdf",
        )
        retriever = SemanticScholarRetriever()
        path = retriever.download_pdf(paper, str(tmp_path))

        assert path is not None
        assert path.exists()
        assert path.suffix == ".pdf"
        assert path.read_bytes() == b"%PDF-1.4 fake content"

    def test_returns_none_when_no_pdf_url(self, tmp_path: pytest.TempPathFactory) -> None:
        paper = PaperMetadata(
            title="No PDF",
            authors=["B"],
            doi="10.1234/test.002",
            abstract="Abstract.",
            year=2024,
            citation_count=0,
            pdf_url=None,
        )
        retriever = SemanticScholarRetriever()
        path = retriever.download_pdf(paper, str(tmp_path))

        assert path is None

    @patch("src.tools.retriever.requests.get")
    def test_returns_none_on_download_failure(
        self, mock_get: MagicMock, tmp_path: pytest.TempPathFactory
    ) -> None:
        mock_get.side_effect = requests.ConnectionError("fail")

        paper = PaperMetadata(
            title="Fail Paper",
            authors=["C"],
            doi="10.1234/test.003",
            abstract="Abstract.",
            year=2024,
            citation_count=0,
            pdf_url="https://example.com/fail.pdf",
        )
        retriever = SemanticScholarRetriever()
        path = retriever.download_pdf(paper, str(tmp_path))

        assert path is None

    @patch("src.tools.retriever.requests.get")
    def test_filename_sanitizes_doi(
        self, mock_get: MagicMock, tmp_path: pytest.TempPathFactory
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.content = b"%PDF"
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        paper = PaperMetadata(
            title="Slash DOI",
            authors=["D"],
            doi="10.1021/acs.jpclett.2024",
            abstract="Abstract.",
            year=2024,
            citation_count=0,
            pdf_url="https://example.com/paper.pdf",
        )
        retriever = SemanticScholarRetriever()
        path = retriever.download_pdf(paper, str(tmp_path))

        assert path is not None
        assert "/" not in path.name


# -- Tests: extract_pdf_text ------------------------------------------------


class TestExtractPdfText:
    def test_extracts_text_from_pdf(self, tmp_path: pytest.TempPathFactory) -> None:
        """Create a minimal PDF with pymupdf and verify text extraction."""
        pymupdf = pytest.importorskip("pymupdf")
        pdf_path = tmp_path / "test.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Hello PaperBot")
        doc.save(str(pdf_path))
        doc.close()

        result = SemanticScholarRetriever.extract_pdf_text(pdf_path)

        assert result is not None
        assert "Hello PaperBot" in result

    def test_returns_none_for_missing_file(self, tmp_path: pytest.TempPathFactory) -> None:
        result = SemanticScholarRetriever.extract_pdf_text(tmp_path / "nope.pdf")
        assert result is None

    @patch("src.tools.retriever.pymupdf", None)
    def test_returns_none_when_pymupdf_unavailable(
        self, tmp_path: pytest.TempPathFactory,
    ) -> None:
        result = SemanticScholarRetriever.extract_pdf_text(tmp_path / "any.pdf")
        assert result is None
