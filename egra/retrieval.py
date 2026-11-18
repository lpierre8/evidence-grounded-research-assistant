from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from .models import Chunk, Source
from .ollama import OllamaClient


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _normalize(values: np.ndarray) -> np.ndarray:
    low, high = float(values.min()), float(values.max())
    if high <= low:
        return np.ones_like(values) if high > 0 else np.zeros_like(values)
    return (values - low) / (high - low)


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        client: OllamaClient,
        embedding_model: str = "nomic-embed-text",
        semantic_weight: float = 0.55,
    ):
        if not chunks:
            raise ValueError("At least one chunk is required")
        self.chunks = chunks
        self.client = client
        self.embedding_model = embedding_model
        self.semantic_weight = semantic_weight
        self.bm25 = BM25Okapi([tokenize(chunk.text) for chunk in chunks])
        self.embeddings = np.asarray(client.embed(embedding_model, [c.text for c in chunks]), dtype=np.float32)
        self.embeddings /= np.linalg.norm(self.embeddings, axis=1, keepdims=True).clip(min=1e-8)

    def search(self, query: str, top_k: int = 5) -> list[Source]:
        lexical = _normalize(np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32))
        query_vector = np.asarray(self.client.embed(self.embedding_model, [query])[0], dtype=np.float32)
        query_vector /= max(float(np.linalg.norm(query_vector)), 1e-8)
        semantic = _normalize(self.embeddings @ query_vector)
        scores = (1 - self.semantic_weight) * lexical + self.semantic_weight * semantic
        order = np.argsort(-scores)[: min(top_k, len(self.chunks))]
        return [
            Source(
                chunk_id=self.chunks[i].id,
                document=self.chunks[i].document,
                page=self.chunks[i].page,
                text=self.chunks[i].text,
                score=float(scores[i]),
            )
            for i in order
        ]

