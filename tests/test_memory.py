import hashlib
import uuid

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from src.memory.vector_store import KnowledgeBase
from src.schemas.models import ExtractedKnowledge


class _DeterministicEmbedding(EmbeddingFunction[Documents]):
    """Hash-based embedding that needs no model download."""

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        embeddings: Embeddings = []
        for doc in input:
            h = hashlib.sha256(doc.encode()).digest()
            vec = [float(b) / 255.0 for b in h[:64]]
            embeddings.append(vec)
        return embeddings


MOCK_KNOWLEDGE = ExtractedKnowledge(
    doi="10.1021/acsnano.2024.99999",
    core_findings=[
        "Exciton-phonon coupling strength increases at low temperature",
        "Huang-Rhys factor of 1.8 extracted from Stokes shift",
        "Polaron formation occurs within 300 fs",
    ],
    experimental_methods=["transient absorption", "PL spectroscopy"],
    limitations="Only bulk single crystals studied",
)


def _make_kb() -> KnowledgeBase:
    return KnowledgeBase(
        collection_name=f"test_{uuid.uuid4().hex[:8]}",
        embedding_fn=_DeterministicEmbedding(),
    )


class TestKnowledgeBase:
    def test_add_and_query_returns_results(self) -> None:
        kb = _make_kb()
        kb.add_knowledge(MOCK_KNOWLEDGE)

        results = kb.query_knowledge("exciton phonon coupling", top_k=2)

        assert isinstance(results, list)
        assert len(results) == 2
        assert all(isinstance(r, str) for r in results)

    def test_all_findings_stored(self) -> None:
        kb = _make_kb()
        kb.add_knowledge(MOCK_KNOWLEDGE)

        results = kb.query_knowledge("anything", top_k=10)

        assert len(results) == 3

    def test_query_empty_collection(self) -> None:
        kb = _make_kb()

        results = kb.query_knowledge("exciton")

        assert results == []

    def test_metadata_contains_doi(self) -> None:
        kb = _make_kb()
        kb.add_knowledge(MOCK_KNOWLEDGE)

        raw = kb._collection.query(query_texts=["test"], n_results=1)

        assert raw["metadatas"] is not None
        assert raw["metadatas"][0][0]["doi"] == "10.1021/acsnano.2024.99999"

    def test_multiple_knowledge_entries(self) -> None:
        kb = _make_kb()
        kb.add_knowledge(MOCK_KNOWLEDGE)

        second = ExtractedKnowledge(
            doi="10.1038/different-doi",
            core_findings=["New finding about MAPbI3"],
            experimental_methods=["XRD"],
        )
        kb.add_knowledge(second)

        results = kb.query_knowledge("findings", top_k=10)

        assert len(results) == 4
