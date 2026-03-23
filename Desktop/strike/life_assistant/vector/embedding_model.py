from __future__ import annotations

import os
from typing import Any, List

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None  # type: ignore


DEFAULT_MODEL = "all-mpnet-base-v2"
MODEL_NAME = os.getenv("SENTENCE_TRANSFORMER_MODEL", DEFAULT_MODEL)


class SentenceTransformerEmbeddingWrapper:
    """
    LangChain-compatible embedding wrapper.
    Provides embed_query and embed_documents methods.
    """

    def __init__(self, model_name: str):
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers not installed")
        self.model = SentenceTransformer(model_name)

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode(text).tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts).tolist()


def _load_model() -> Any | None:
    try:
        return SentenceTransformerEmbeddingWrapper(MODEL_NAME)
    except Exception:
        return None


# Global singleton
embedding_model = _load_model()