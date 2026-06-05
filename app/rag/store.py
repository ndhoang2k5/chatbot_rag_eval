import json
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from app.config import settings
from app.rag.documents import build_document_corpus, sanitize_customer_context
from app.rag.embedder import get_embedder

_CODE_IN_QUERY = re.compile(
    r"\b(?:[A-Z]{2,}\d{2,}[A-Za-z0-9_]*|NP\d+_[A-Za-z_0-9]+|BCV\d+|PN\d{4,})\b",
    re.IGNORECASE,
)


@dataclass
class RetrievedChunk:
    id: str
    text: str
    source: str
    score: float


class VectorStore:
    def __init__(self, index_dir: Path | None = None, knowledge_path: Path | None = None) -> None:
        self.index_dir = index_dir or settings.index_dir
        self.knowledge_path = knowledge_path
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "index.faiss"
        self.meta_path = self.index_dir / "metadata.json"
        self._index: faiss.Index | None = None
        self._metadata: list[dict[str, str]] = []

    @property
    def is_ready(self) -> bool:
        return self.index_path.exists() and self.meta_path.exists()

    def build(self, knowledge_path: Path | None = None) -> int:
        path = knowledge_path or self.knowledge_path or settings.knowledge_path
        documents = build_document_corpus(path)
        self.knowledge_path = path
        texts = [doc["text"] for doc in documents]
        embedder = get_embedder()
        vectors = embedder.embed_texts(texts)

        dimension = vectors.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)

        faiss.write_index(index, str(self.index_path))
        with self.meta_path.open("w", encoding="utf-8") as file:
            json.dump(documents, file, ensure_ascii=False, indent=2)

        self._index = index
        self._metadata = documents
        return len(documents)

    def load(self) -> None:
        if not self.is_ready:
            raise FileNotFoundError(
                f"Vector index not found at {self.index_dir}. Run scripts/build_index.py first."
            )
        self._index = faiss.read_index(str(self.index_path))
        with self.meta_path.open("r", encoding="utf-8") as file:
            self._metadata = json.load(file)

    def _exact_code_hits(self, query: str) -> list[RetrievedChunk]:
        codes = {c.upper() for c in _CODE_IN_QUERY.findall(query)}
        if not codes:
            return []
        hits: list[RetrievedChunk] = []
        for meta in self._metadata:
            doc_code = str(meta.get("code", "")).upper()
            if doc_code and doc_code in codes:
                hits.append(
                    RetrievedChunk(
                        id=meta["id"],
                        text=sanitize_customer_context(meta["text"]),
                        source=meta["source"],
                        score=1.0,
                    )
                )
        return hits

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        if self._index is None or not self._metadata:
            self.load()

        k = top_k or settings.top_k
        exact = self._exact_code_hits(query)

        embedder = get_embedder()
        query_vector = embedder.embed_query(query).reshape(1, -1)
        scores, indices = self._index.search(query_vector, k)

        results: list[RetrievedChunk] = []
        seen: set[str] = set()
        for chunk in exact:
            if chunk.id not in seen:
                results.append(chunk)
                seen.add(chunk.id)

        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0:
                continue
            meta = self._metadata[idx]
            if meta["id"] in seen:
                continue
            results.append(
                RetrievedChunk(
                    id=meta["id"],
                    text=sanitize_customer_context(meta["text"]),
                    source=meta["source"],
                    score=float(score),
                )
            )
            seen.add(meta["id"])
            if len(results) >= k:
                break
        return results[:k]


_vector_store: VectorStore | None = None


def get_vector_store(*, force_new: bool = False) -> VectorStore:
    global _vector_store
    if force_new or _vector_store is None:
        _vector_store = VectorStore(
            index_dir=settings.active_index_dir,
            knowledge_path=settings.active_knowledge_path,
        )
    return _vector_store


def reset_vector_store() -> None:
    global _vector_store
    _vector_store = None
