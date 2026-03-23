from __future__ import annotations

import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
except ImportError:  # pragma: no cover - handled at runtime when dependency missing
    Document = None  # type: ignore[assignment]
    Embeddings = object  # type: ignore[assignment]

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # pragma: no cover - optional fallback
    RecursiveCharacterTextSplitter = None  # type: ignore[assignment]

from config import get_settings
from vector.embedding_model import embedding_model
from vector.pinecone_client import get_recipe_vector_store


def load_recipe_dataset(path: str | Path | None = None) -> list[dict[str, Any]]:
    settings = get_settings()
    dataset_path = Path(path) if path else settings.recipe_dataset_path

    if not dataset_path.exists():
        return []

    with dataset_path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict) and isinstance(data.get("recipes"), list):
        return [item for item in data["recipes"] if isinstance(item, dict)]
    return []


def recipe_to_text(recipe: dict[str, Any]) -> str:
    ingredients = recipe.get("ingredients", [])
    if isinstance(ingredients, list):
        ingredient_text = ", ".join(str(item) for item in ingredients)
    else:
        ingredient_text = str(ingredients)

    fields = [
        str(recipe.get("title", "")),
        str(recipe.get("meal_type", "")),
        str(recipe.get("diet", "")),
        str(recipe.get("cooking_time", "")),
        ingredient_text,
        str(recipe.get("description", "")),
        str(recipe.get("instructions", "")),
    ]
    return " | ".join(part for part in fields if part).strip()


def _fallback_embedding(text: str, dimension: int) -> list[float]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    vector = [0.0] * dimension
    if not tokens:
        return vector

    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], byteorder="big") % dimension
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[idx] += sign

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def text_to_embedding(
    text: str,
    dimension: int | None = None,
    *,
    prefix: str = "search_document",
) -> list[float]:
    if embedding_model is None:
        return _fallback_embedding(f"{prefix}: {text}", dimension or 768)

    vector = embedding_model.encode(f"{prefix}: {text}").tolist()
    if dimension is None:
        return vector
    if len(vector) > dimension:
        return vector[:dimension]
    if len(vector) < dimension:
        return vector + [0.0] * (dimension - len(vector))
    return vector


class RecipeEmbeddings(Embeddings):
    """LangChain Embeddings wrapper using SentenceTransformer + prefix strategy."""

    def __init__(self, *, dimension: int = 768) -> None:
        self.dimension = dimension
        self.model = embedding_model
        if self.model is None:
            # Keep app functional even if sentence-transformers is missing.
            self.use_fallback = True
        else:
            self.use_fallback = False

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.use_fallback:
            return [
                _fallback_embedding(f"search_document: {text}", self.dimension)
                for text in texts
            ]
        encoded = self.model.encode(
            [f"search_document: {text}" for text in texts],
            show_progress_bar=False,
        )
        vectors: list[list[float]] = []
        for vector in encoded:
            as_list = vector.tolist() if hasattr(vector, "tolist") else list(vector)
            if len(as_list) > self.dimension:
                as_list = as_list[: self.dimension]
            elif len(as_list) < self.dimension:
                as_list = as_list + [0.0] * (self.dimension - len(as_list))
            vectors.append([float(value) for value in as_list])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if self.use_fallback:
            return _fallback_embedding(f"search_query: {text}", self.dimension)
        vector = self.model.encode(
            f"search_query: {text}",
            show_progress_bar=False,
        )
        as_list = vector.tolist() if hasattr(vector, "tolist") else list(vector)
        if len(as_list) > self.dimension:
            as_list = as_list[: self.dimension]
        elif len(as_list) < self.dimension:
            as_list = as_list + [0.0] * (self.dimension - len(as_list))
        return [float(value) for value in as_list]


@lru_cache(maxsize=1)
def get_embeddings_model() -> RecipeEmbeddings:
    settings = get_settings()
    return RecipeEmbeddings(dimension=settings.pinecone_dimension)


def _chunk_recipe_text(text: str) -> list[str]:
    if RecursiveCharacterTextSplitter is None:
        return [text]
    splitter = RecursiveCharacterTextSplitter(chunk_size=420, chunk_overlap=80)
    return splitter.split_text(text)


def ingest_recipes(namespace: str = "recipes") -> int:
    """
    One-time ingestion:
    - load recipe JSON
    - chunk recipe text
    - embed with LangChain Embeddings wrapper
    - upsert to Pinecone via LangChain PineconeVectorStore
    """
    if Document is None:
        raise RuntimeError(
            "Missing LangChain dependencies. Install: "
            "langchain langchain-core langchain-text-splitters"
        )

    recipes = load_recipe_dataset()
    if not recipes:
        return 0

    embeddings = get_embeddings_model()
    vector_store = get_recipe_vector_store(embeddings, namespace=namespace)

    documents: list[Document] = []
    ids: list[str] = []

    for index, recipe in enumerate(recipes):
        recipe_id = str(recipe.get("id") or recipe.get("recipe_id") or f"recipe-{index}")
        recipe_title = str(recipe.get("title") or recipe.get("name") or f"Recipe {index + 1}").strip()
        recipe_text = recipe_to_text(recipe)
        chunks = _chunk_recipe_text(recipe_text)
        for chunk_index, chunk in enumerate(chunks):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "recipe_id": recipe_id,
                        "title": recipe_title,
                        "ingredients": recipe.get("ingredients", []),
                        "cooking_time": recipe.get("cooking_time", ""),
                        "meal_type": recipe.get("meal_type", ""),
                        "diet": recipe.get("diet", ""),
                        "chunk_id": chunk_index,
                        "text": chunk,
                    },
                )
            )
            ids.append(f"{recipe_id}::chunk-{chunk_index}")

    if documents:
        vector_store.add_documents(documents=documents, ids=ids)
    return len(documents)
