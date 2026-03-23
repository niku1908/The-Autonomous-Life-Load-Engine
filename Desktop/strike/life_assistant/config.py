
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]


def _int_from_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    base_dir: Path
    data_dir: Path
    recipe_dataset_path: Path
    grok_api_key: str | None
    grok_model: str
    grok_base_url: str
    grok_timeout_seconds: int
    pinecone_api_key: str | None
    pinecone_index: str
    pinecone_dimension: int
    pinecone_metric: str
    pinecone_cloud: str
    pinecone_region: str
    neo4j_uri: str | None
    neo4j_user: str | None
    neo4j_password: str | None
    assistant_user_id: str
    assistant_user_name: str


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    base_dir = Path(__file__).resolve().parent
    if load_dotenv is not None:
        load_dotenv(base_dir / ".env")

    data_dir = base_dir / "data"
    recipe_dataset_path = base_dir / "recipes" / "recipe_dataset.json"

    return Settings(
        base_dir=base_dir,
        data_dir=data_dir,
        recipe_dataset_path=recipe_dataset_path,
        grok_api_key=os.getenv("GROK_API_KEY"),
        grok_model=os.getenv("grok_model") or os.getenv("GROK_MODEL") or "meta-llama/llama-4-scout-17b-16e-instruct",
        grok_base_url=os.getenv("GROK_BASE_URL", "https://api.x.ai/v1"),
        grok_timeout_seconds=_int_from_env("GROK_TIMEOUT_SECONDS", 30),
        pinecone_api_key=os.getenv("PINECONE_API_KEY"),
        pinecone_index=os.getenv("PINECONE_INDEX", "life-assistant-recipes"),
        pinecone_dimension=_int_from_env("PINECONE_DIMENSION", 768),
        pinecone_metric=os.getenv("PINECONE_METRIC", "cosine"),
        pinecone_cloud=os.getenv("PINECONE_CLOUD", "aws"),
        pinecone_region=os.getenv("PINECONE_REGION", "us-east-1"),
        neo4j_uri=os.getenv("NEO4J_URI"),
        neo4j_user=os.getenv("NEO4J_USER"),
        neo4j_password=os.getenv("NEO4J_PASSWORD"),
        assistant_user_id=os.getenv("ASSISTANT_USER_ID", "default-user"),
        assistant_user_name=os.getenv("ASSISTANT_USER_NAME", "Life Assistant User"),
    )
