"""Find the passages that best match a question."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from rag_demo.chunking import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 3) -> list[Hit]: ...


def _top_k(chunks: list[Chunk], scores: np.ndarray, k: int) -> list[Hit]:
    order = np.argsort(-scores, kind="stable")[: max(k, 0)]
    return [Hit(chunks[i], float(scores[i])) for i in order]


class TfidfRetriever:
    """Keyword retrieval (TF-IDF, word pairs). Needs no download."""

    name = "tfidf"

    def __init__(self, chunks: list[Chunk]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        if not chunks:
            raise ValueError("TfidfRetriever needs at least one passage.")
        self.chunks = chunks
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), stop_words="english", sublinear_tf=True
        )
        self._matrix = self._vectorizer.fit_transform(c.text for c in chunks)

    def search(self, query: str, k: int = 3) -> list[Hit]:
        vector = self._vectorizer.transform([query])
        scores = (self._matrix @ vector.T).toarray().ravel()
        return _top_k(self.chunks, scores, k)


class EmbeddingRetriever:
    """Meaning-based retrieval with a sentence-transformers model (cosine)."""

    name = "embedding"

    def __init__(self, chunks: list[Chunk], model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        if not chunks:
            raise ValueError("EmbeddingRetriever needs at least one passage.")
        self.chunks = chunks
        self._model = SentenceTransformer(model_name)
        self._matrix = self._model.encode(
            [c.text for c in chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def search(self, query: str, k: int = 3) -> list[Hit]:
        vector = self._model.encode([query], normalize_embeddings=True)[0]
        scores = self._matrix @ vector
        return _top_k(self.chunks, scores, k)


def build_retriever(chunks: list[Chunk], kind: str = "auto") -> Retriever:
    """Build a retriever: "tfidf", "embedding", or "auto" (embedding if installed)."""
    if kind == "tfidf":
        return TfidfRetriever(chunks)
    if kind == "embedding":
        return EmbeddingRetriever(chunks)
    if kind == "auto":
        try:
            return EmbeddingRetriever(chunks)
        except ImportError:
            return TfidfRetriever(chunks)
    raise ValueError(f"Unknown retriever {kind!r}; use 'tfidf', 'embedding' or 'auto'.")
