
from __future__ import annotations

import os
from typing import Any

try:
    from pinecone import Pinecone, ServerlessSpec
except ImportError:  # pragma: no cover - handled at runtime when dependency is missing
    Pinecone = None  # type: ignore[assignment]
    ServerlessSpec = None  # type: ignore[assignment]

try:
    from langchain_pinecone import PineconeVectorStore
except ImportError:  # pragma: no cover - handled at runtime when dependency is missing
    PineconeVectorStore = None  # type: ignore[assignment]


DEFAULT_INDEX_NAME = "life-assistant-recipes"


def _int_from_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def initialize_pinecone(api_key: str | None = None) -> Pinecone:
    """Initialize and return a Pinecone client."""
    if Pinecone is None:
        raise RuntimeError(
            "The 'pinecone' package is not installed. Run: pip install pinecone"
        )

    resolved_api_key = api_key or os.getenv("PINECONE_API_KEY")
    if not resolved_api_key:
        raise ValueError("Missing PINECONE_API_KEY environment variable.")
    return Pinecone(api_key=resolved_api_key)


def create_recipe_index(
    pc: Pinecone,
    *,
    index_name: str | None = None,
    dimension: int = 1536,
    metric: str = "cosine",
    cloud: str | None = None,
    region: str | None = None,
) -> Any:
    """
    Create the recipe index if it does not already exist and return index handle.
    """
    resolved_index = index_name or os.getenv("PINECONE_INDEX", DEFAULT_INDEX_NAME)
    resolved_cloud = cloud or os.getenv("PINECONE_CLOUD", "aws")
    resolved_region = region or os.getenv("PINECONE_REGION", "us-east-1")

    existing_raw = pc.list_indexes()
    if hasattr(existing_raw, "names"):
        existing_indexes = set(existing_raw.names())
    else:
        existing_indexes = {item.get("name") for item in existing_raw}
    if resolved_index not in existing_indexes:
        if ServerlessSpec is None:
            raise RuntimeError(
                "The 'pinecone' package is not installed. Run: pip install pinecone"
            )
        pc.create_index(
            name=resolved_index,
            dimension=dimension,
            metric=metric,
            spec=ServerlessSpec(cloud=resolved_cloud, region=resolved_region),
        )

    return pc.Index(resolved_index)


def get_recipe_vector_store(
    embedding: Any,
    *,
    namespace: str = "recipes",
) -> Any:
    """
    Return a LangChain Pinecone vector store for recipe retrieval/ingestion.
    """
    if PineconeVectorStore is None:
        raise RuntimeError(
            "The 'langchain-pinecone' package is not installed. "
            "Run: pip install langchain-pinecone"
        )

    pinecone = initialize_pinecone()
    index = create_recipe_index(
        pinecone,
        index_name=os.getenv("PINECONE_INDEX", DEFAULT_INDEX_NAME),
        dimension=_int_from_env("PINECONE_DIMENSION", 768),
        metric=os.getenv("PINECONE_METRIC", "cosine"),
        cloud=os.getenv("PINECONE_CLOUD", "aws"),
        region=os.getenv("PINECONE_REGION", "us-east-1"),
    )
    return PineconeVectorStore(
        index=index,
        embedding=embedding,
        text_key="text",
        namespace=namespace,
    )


def store_recipe_embeddings(
    index: Any,
    recipes: list[dict[str, Any]],
    embeddings: list[list[float]],
    *,
    namespace: str = "recipes",
) -> None:
    """
    Upsert recipe embeddings into Pinecone.

    Expected metadata fields:
    - title
    - ingredients
    - cooking_time
    - meal_type
    - diet
    """
    if len(recipes) != len(embeddings):
        raise ValueError("recipes and embeddings must have the same length.")

    vectors: list[dict[str, Any]] = []
    for i, (recipe, embedding) in enumerate(zip(recipes, embeddings)):
        recipe_id = str(recipe.get("id") or recipe.get("recipe_id") or f"recipe-{i}")
        ingredients = recipe.get("ingredients", [])
        if isinstance(ingredients, str):
            ingredients = [p.strip() for p in ingredients.split(",") if p.strip()]
        if not isinstance(ingredients, list):
            ingredients = []

        metadata = {
            "title": recipe.get("title", ""),
            "ingredients": [str(item) for item in ingredients],
            "cooking_time": recipe.get("cooking_time", ""),
            "meal_type": recipe.get("meal_type", ""),
            "diet": recipe.get("diet", ""),
        }
        vectors.append(
            {
                "id": recipe_id,
                "values": embedding,
                "metadata": metadata,
            }
        )

    if vectors:
        index.upsert(vectors=vectors, namespace=namespace)


def search_recipes(
    index: Any,
    query_embedding: list[float],
    *,
    top_k: int = 5,
    namespace: str = "recipes",
) -> list[dict[str, Any]]:
    """Search recipes by semantic similarity and return matches with metadata."""
    response = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True,
        namespace=namespace,
    )

    raw_matches = response.get("matches", []) if isinstance(response, dict) else getattr(response, "matches", [])

    matches = []
    for match in raw_matches:
        if isinstance(match, dict):
            match_id = match.get("id")
            match_score = match.get("score")
            metadata = match.get("metadata", {})
        else:
            match_id = getattr(match, "id", None)
            match_score = getattr(match, "score", None)
            metadata = getattr(match, "metadata", {}) or {}

        matches.append(
            {
                "id": match_id,
                "score": match_score,
                "metadata": metadata,
            }
        )
    return matches
