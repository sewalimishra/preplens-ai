"""Vector search over the knowledge base (ChromaDB, cosine similarity)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from preplens.schemas import Mode

COLLECTION_NAME = "preplens"


@dataclass
class ChunkRecord:
    """One chunk ready to be stored."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    """One chunk returned by a search. `label` (S1, S2 ...) is what the LLM cites."""

    label: str
    chunk_id: str
    text: str
    source: str
    subject: str
    score: float


class Retriever(Protocol):
    def retrieve(self, topic: str, mode: Mode) -> list[RetrievedChunk]: ...


class ChromaRetriever:
    def __init__(
        self,
        path: str,
        top_k: int = 6,
        min_score: float = 0.30,
        embedding_function: Any | None = None,
    ):
        import chromadb

        self.top_k = top_k
        self.min_score = min_score
        self._embedding_function = embedding_function
        self._client = chromadb.PersistentClient(path=path)
        self._collection = self._open_collection()

    def _open_collection(self):
        kwargs: dict[str, Any] = {
            "name": COLLECTION_NAME,
            "metadata": {"hnsw:space": "cosine"},
        }
        # If no function is given, Chroma uses its default local embedding model.
        if self._embedding_function is not None:
            kwargs["embedding_function"] = self._embedding_function
        return self._client.get_or_create_collection(**kwargs)

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._open_collection()

    def add(self, records: list[ChunkRecord]) -> None:
        if not records:
            return
        # upsert: re-running ingestion updates chunks instead of duplicating them
        self._collection.upsert(
            ids=[r.id for r in records],
            documents=[r.text for r in records],
            metadatas=[r.metadata for r in records],
        )

    def retrieve(self, topic: str, mode: Mode) -> list[RetrievedChunk]:
        available = self._collection.count()
        if available == 0:
            return []
        result = self._collection.query(
            query_texts=[topic],
            n_results=min(self.top_k, available),
            where={f"exam_{mode.exam_key}": True},
        )
        ids = result["ids"][0]
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]

        chunks: list[RetrievedChunk] = []
        for chunk_id, text, meta, distance in zip(ids, documents, metadatas, distances):
            score = 1.0 - float(distance)  # cosine distance -> similarity
            if score < self.min_score:
                continue
            chunks.append(
                RetrievedChunk(
                    label=f"S{len(chunks) + 1}",
                    chunk_id=chunk_id,
                    text=text,
                    source=str((meta or {}).get("source", "Unknown source")),
                    subject=str((meta or {}).get("subject", "General")),
                    score=round(score, 4),
                )
            )
        return chunks
