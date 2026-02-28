from typing import Optional

import chromadb
from chromadb.api.types import EmbeddingFunction

from src.schemas.models import ExtractedKnowledge

_DEFAULT_COLLECTION = "paperbot_knowledge"


class KnowledgeBase:
    """Vector store backed by ChromaDB for extracted knowledge retrieval."""

    def __init__(
        self,
        collection_name: str = _DEFAULT_COLLECTION,
        persist_directory: Optional[str] = None,
        embedding_fn: Optional[EmbeddingFunction] = None,
    ) -> None:
        if persist_directory:
            self._client = chromadb.PersistentClient(path=persist_directory)
        else:
            self._client = chromadb.Client()

        kwargs: dict = {"name": collection_name}
        if embedding_fn is not None:
            kwargs["embedding_function"] = embedding_fn

        self._collection = self._client.get_or_create_collection(**kwargs)
        self._doc_count = self._collection.count()

    def add_knowledge(self, knowledge: ExtractedKnowledge) -> None:
        for i, finding in enumerate(knowledge.core_findings):
            doc_id = f"{knowledge.doi}::finding::{self._doc_count}"
            self._collection.add(
                documents=[finding],
                ids=[doc_id],
                metadatas=[{"doi": knowledge.doi, "finding_index": i}],
            )
            self._doc_count += 1

    def query_knowledge(self, query: str, top_k: int = 3) -> list[str]:
        if self._collection.count() == 0:
            return []

        results = self._collection.query(query_texts=[query], n_results=top_k)
        documents = results.get("documents")
        if not documents or not documents[0]:
            return []
        return documents[0]
