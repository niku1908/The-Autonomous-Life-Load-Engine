from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]


def load_recipes(dataset_path: Path) -> list[dict[str, Any]]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Recipe dataset not found: {dataset_path}")

    with dataset_path.open("r", encoding="utf-8-sig") as file:
        payload = json.load(file)

    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict) and isinstance(payload.get("recipes"), list):
        return [item for item in payload["recipes"] if isinstance(item, dict)]
    raise ValueError("Unsupported dataset format. Expected a list or {'recipes': [...]} format.")


def normalize_rows(recipes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for recipe in recipes:
        recipe_name = str(recipe.get("title") or recipe.get("name") or "").strip()
        if not recipe_name:
            continue
        recipe_id = str(recipe.get("id") or recipe.get("recipe_id") or "").strip() or None
        meal_type = str(recipe.get("meal_type") or recipe.get("mealType") or "").strip().lower()
        diet = str(recipe.get("diet") or recipe.get("diet_type") or "").strip().lower()
        cooking_time = str(recipe.get("cooking_time") or recipe.get("cookingTime") or "").strip()
        description = str(recipe.get("description") or "").strip()

        raw_ingredients = recipe.get("ingredients", [])
        if isinstance(raw_ingredients, str):
            ingredients = [part.strip().lower() for part in raw_ingredients.split(",")]
        elif isinstance(raw_ingredients, list):
            ingredients = [str(item).strip().lower() for item in raw_ingredients]
        else:
            ingredients = []

        cleaned_ingredients = [item for item in ingredients if item]
        deduped_ingredients = list(dict.fromkeys(cleaned_ingredients))

        rows.append(
            {
                "recipe_name": recipe_name,
                "recipe_id": recipe_id,
                "meal_type": meal_type,
                "diet": diet,
                "cooking_time": cooking_time,
                "description": description,
                "ingredients": deduped_ingredients,
            }
        )
    return rows


def batched(rows: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    return [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]


def ingest_to_graph(
    rows: list[dict[str, Any]],
    *,
    uri: str,
    user: str,
    password: str,
    database: str | None = None,
    batch_size: int = 200,
) -> tuple[int, int]:
    if not rows:
        return (0, 0)

    constraints = [
        "CREATE CONSTRAINT recipe_name_unique IF NOT EXISTS FOR (r:Recipe) REQUIRE r.name IS UNIQUE",
        "CREATE CONSTRAINT ingredient_name_unique IF NOT EXISTS FOR (i:Ingredient) REQUIRE i.name IS UNIQUE",
        "CREATE CONSTRAINT meal_type_name_unique IF NOT EXISTS FOR (m:MealType) REQUIRE m.name IS UNIQUE",
        "CREATE CONSTRAINT diet_name_unique IF NOT EXISTS FOR (d:Diet) REQUIRE d.name IS UNIQUE",
    ]

    query = """
    UNWIND $rows AS row
    MERGE (r:Recipe {name: row.recipe_name})
    ON CREATE SET r.created_at = datetime()
    SET r.updated_at = datetime(),
        r.recipe_id = coalesce(row.recipe_id, r.recipe_id),
        r.cooking_time = coalesce(row.cooking_time, r.cooking_time),
        r.description = coalesce(row.description, r.description)
    FOREACH (_ IN CASE WHEN row.meal_type IS NOT NULL AND row.meal_type <> "" THEN [1] ELSE [] END |
        MERGE (mt:MealType {name: row.meal_type})
        MERGE (r)-[:HAS_MEAL_TYPE]->(mt)
    )
    FOREACH (_ IN CASE WHEN row.diet IS NOT NULL AND row.diet <> "" THEN [1] ELSE [] END |
        MERGE (d:Diet {name: row.diet})
        MERGE (r)-[:SUITABLE_FOR]->(d)
    )
    WITH r, row
    UNWIND row.ingredients AS ingredient_name
    MERGE (i:Ingredient {name: ingredient_name})
    MERGE (r)-[:USES]->(i)
    """

    total_recipe_rows = len(rows)
    total_batches = 0

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            for ddl in constraints:
                session.run(ddl).consume()
            for chunk in batched(rows, batch_size):
                session.run(query, rows=chunk).consume()
                total_batches += 1
    finally:
        driver.close()

    return (total_recipe_rows, total_batches)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-time script to ingest recipe/ingredient graph data into Neo4j."
    )
    parser.add_argument(
        "--file",
        default=str(Path(__file__).resolve().parents[1] / "recipes" / "recipe_dataset.json"),
        help="Path to recipe dataset JSON file.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="Number of recipes per write batch (default: 200).",
    )
    return parser.parse_args()


def main() -> None:
    if load_dotenv is not None:
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")

    args = parse_args()

    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USER")
    password = os.getenv("NEO4J_PASSWORD")
    database = os.getenv("NEO4J_DATABASE")
    if not uri or not user or not password:
        raise ValueError("Set NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD before running.")

    recipes = load_recipes(Path(args.file))
    rows = normalize_rows(recipes)
    total_rows, total_batches = ingest_to_graph(
        rows,
        uri=uri,
        user=user,
        password=password,
        database=database,
        batch_size=max(1, args.batch_size),
    )
    print(
        f"Ingestion complete. Recipes processed: {total_rows}. "
        f"Batches written: {total_batches}."
    )


if __name__ == "__main__":
    main()
