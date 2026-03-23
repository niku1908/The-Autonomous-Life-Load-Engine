from __future__ import annotations

import re
from typing import Any

from graph.neo4j_client import _session_kwargs, connect as connect_neo4j
from memory.json_memory import load_groceries
from vector.pinecone_client import get_recipe_vector_store
from vector.embedding_model import embedding_model

_VECTOR_TOP_K = 20
_FINAL_TOP_K = 3
_QUERY_STOPWORDS = {
    "a","an","and","any","at",
    "breakfast","can","cook","cooked","cooking",
    "dinner","dish","easy","fast",
    "for","give","healthy","i","in",
    "lunch","make","made","meal","me",
    "minutes","mins","min",
    "of","on","please","quick",
    "recipe","recipes","suggest",
    "the","to","today","tomorrow",
    "under","vegetarian","vegan",
    "what","with",
    "prepare","prepared"
}


def _normalized_string(value: Any) -> str:
    return str(value or "").strip().lower()


def _extract_recipe_title(hit: dict[str, Any]) -> str:
    metadata = hit.get("metadata", {}) or {}
    return str(metadata.get("title") or "").strip()


def _extract_query_ingredients(query: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]*", _normalized_string(query))
    ingredients: list[str] = []
    for token in tokens:
        if token in _QUERY_STOPWORDS:
            continue
        if token.isdigit():
            continue
        ingredients.append(token)
    return list(dict.fromkeys(ingredients))


def _extract_time_constraint_minutes(query: str) -> int | None:
    text = _normalized_string(query)
    if not text:
        return None

    patterns = [
        r"(?:under|less than|within|in)\s*(\d{1,3})\s*(?:minutes?|mins?|min)\b",
        r"(\d{1,3})\s*(?:minutes?|mins?|min)\s*(?:or less|max|maximum)?",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        try:
            return int(match.group(1))
        except (TypeError, ValueError):
            continue
    return None


def _parse_cooking_minutes(value: Any) -> int | None:
    match = re.search(r"(\d+)", str(value or ""))
    if not match:
        return None
    try:
        return int(match.group(1))
    except (TypeError, ValueError):
        return None


def _normalize_ingredients(raw_ingredients: Any) -> list[str]:
    if isinstance(raw_ingredients, list):
        normalized = [
            _normalized_string(item) for item in raw_ingredients if _normalized_string(item)
        ]
        return list(dict.fromkeys(normalized))
    if isinstance(raw_ingredients, str):
        normalized = [
            _normalized_string(item)
            for item in raw_ingredients.split(",")
            if _normalized_string(item)
        ]
        return list(dict.fromkeys(normalized))
    return []


def _vector_search_top_recipes(query: str, top_k: int = _VECTOR_TOP_K) -> list[dict[str, Any]]:
    if not query.strip():
        return []

    embeddings = embedding_model
    vector_store = get_recipe_vector_store(embedding_model, namespace="recipes")
    try:
        docs_with_scores = vector_store.similarity_search_with_relevance_scores(query, k=top_k)
    except Exception:
        docs_with_scores = vector_store.similarity_search_with_score(query, k=top_k)
    print("[Vector] Pinecone search executed")

    deduped_by_recipe: dict[str, dict[str, Any]] = {}
    for rank, (doc, vector_score) in enumerate(docs_with_scores):
        metadata = doc.metadata or {}
        recipe_id = str(metadata.get("recipe_id") or f"result-{rank}")
        item = {
            "id": recipe_id,
            "vector_score": float(vector_score),
            "metadata": {
                "title": metadata.get("title", ""),
                "ingredients": metadata.get("ingredients", []),
                "cooking_time": metadata.get("cooking_time", ""),
                "meal_type": metadata.get("meal_type", ""),
                "diet": metadata.get("diet", ""),
                "chunk_id": metadata.get("chunk_id"),
            },
        }
        if recipe_id not in deduped_by_recipe:
            deduped_by_recipe[recipe_id] = item
            continue
        if float(item["vector_score"]) > float(deduped_by_recipe[recipe_id]["vector_score"]):
            deduped_by_recipe[recipe_id] = item

    return list(deduped_by_recipe.values())[:top_k]


def _inventory_from_json() -> set[str]:
    inventory: set[str] = set()
    for row in load_groceries():
        item = _normalized_string(row.get("item", ""))
        if not item:
            continue
        quantity_raw = row.get("quantity", 0)
        try:
            quantity = float(quantity_raw)
        except (TypeError, ValueError):
            quantity = 0.0
        if quantity > 0:
            inventory.add(item)
    return inventory


def _neo4j_recipe_ingredients(recipe_titles: list[str]) -> dict[str, list[str]]:
    """
    Neo4j is only used as ingredient relationship lookup fallback when
    recipe metadata does not already contain ingredients.
    """
    if not recipe_titles:
        return {}

    unique_titles = [title for title in {title.strip() for title in recipe_titles} if title]
    query = """
    UNWIND $titles AS title
    OPTIONAL MATCH (r:Recipe {name: title})-[:USES]->(req:Ingredient)
    WITH title, collect(DISTINCT toLower(trim(req.name))) AS required
    RETURN title,
           [x IN required WHERE x IS NOT NULL AND x <> ""] AS required
    """

    try:
        driver = connect_neo4j()
        result: dict[str, list[str]] = {}
        with driver.session(**_session_kwargs()) as session:
            records = session.run(query, titles=unique_titles)
            for record in records:
                title = _normalized_string(record["title"])
                ingredients = [str(item) for item in (record["required"] or [])]
                result[title] = _normalize_ingredients(ingredients)
        print("[Graph] Neo4j ingredient lookup executed")
        return result
    except Exception as e:
        # LOGGING: Vital for debugging during your challenge
        print(f"[Critical] Neo4j Connection Failed: {e}")
        return {} # Return empty dict so the code continues to the Vector search


def _graph_fallback_recipes(
    inventory: set[str],
    *,
    time_limit_minutes: int | None,
    top_k: int = _FINAL_TOP_K,
) -> list[dict[str, Any]]:
    """
    Fallback path when Pinecone returns no results:
    - Find recipes that use at least one user ingredient
    - Rank by cooking_time ascending
    - Return top 3
    """
    if not inventory:
        return []

    query = """
    MATCH (r:Recipe)-[:USES]->(matched:Ingredient)
    WHERE toLower(trim(matched.name)) IN $inventory
    WITH r, collect(DISTINCT toLower(trim(matched.name))) AS matched_ingredients
    OPTIONAL MATCH (r)-[:USES]->(all_i:Ingredient)
    OPTIONAL MATCH (r)-[:HAS_MEAL_TYPE]->(mt:MealType)
    OPTIONAL MATCH (r)-[:SUITABLE_FOR]->(d:Diet)
    WITH r,
         matched_ingredients,
         collect(DISTINCT toLower(trim(all_i.name))) AS all_ingredients,
         collect(DISTINCT mt.name) AS meal_types,
         collect(DISTINCT d.name) AS diets
    RETURN
        coalesce(r.recipe_id, r.name) AS id,
        r.name AS title,
        coalesce(r.cooking_time, "") AS cooking_time,
        coalesce(r.meal_type, head([x IN meal_types WHERE x IS NOT NULL AND trim(x) <> ""]), "") AS meal_type,
        coalesce(r.diet, head([x IN diets WHERE x IS NOT NULL AND trim(x) <> ""]), "") AS diet,
        [x IN all_ingredients WHERE x IS NOT NULL AND trim(x) <> ""] AS ingredients,
        [x IN matched_ingredients WHERE x IS NOT NULL AND trim(x) <> ""] AS matched_ingredients
    """

    driver = connect_neo4j()
    fallback_rows: list[dict[str, Any]] = []
    with driver.session(**_session_kwargs()) as session:
        records = session.run(query, inventory=sorted(inventory))
        for record in records:
            row_data = dict(record)
            title = str(row_data.get("title") or "").strip()
            if not title:
                continue
            cooking_time = str(row_data.get("cooking_time") or "").strip()
            cooking_minutes = _parse_cooking_minutes(cooking_time)
            if time_limit_minutes is not None:
                if cooking_minutes is None or cooking_minutes > time_limit_minutes:
                    continue

            ingredients = _normalize_ingredients(row_data.get("ingredients", []))
            matched_ingredients = _normalize_ingredients(row_data.get("matched_ingredients", []))
            missing_ingredients = [
                ingredient for ingredient in ingredients if ingredient not in set(matched_ingredients)
            ]
            total_recipe_ingredients = len(ingredients)
            overlap_score = (
                len(matched_ingredients) / total_recipe_ingredients
                if total_recipe_ingredients
                else 0.0
            )

            fallback_rows.append(
                {
                    "id": str(row_data.get("id") or title),
                    "score": overlap_score,
                    "vector_score": 0.0,
                    "recipe": {
                        "title": title,
                        "ingredients": ingredients,
                        "cooking_time": cooking_time,
                        "meal_type": str(row_data.get("meal_type") or "").strip(),
                        "diet": str(row_data.get("diet") or "").strip(),
                    },
                    "matched_ingredients": matched_ingredients,
                    "missing_ingredients": missing_ingredients,
                    "total_recipe_ingredients": total_recipe_ingredients,
                    "_cooking_minutes_rank": (
                        cooking_minutes if cooking_minutes is not None else 10**9
                    ),
                }
            )

    # Requirement: rank by cooking_time for fallback results.
    fallback_rows.sort(
        key=lambda row: (
            int(row.get("_cooking_minutes_rank", 10**9)),
            -float(row.get("score") or 0.0),
        )
    )
    for row in fallback_rows:
        row.pop("_cooking_minutes_rank", None)

    print("[Graph] Ingredient fallback executed")
    return fallback_rows[: max(1, top_k)]


def retrieve_recipes(
    query: str,
    *,
    top_k: int = _FINAL_TOP_K,
    user_id: str | None = None,
) -> list[dict[str, Any]]:
    """
    Proper hybrid flow:
    1) Vector search in Pinecone (top_k=20)
    2) Extract recipe metadata (ingredients, cooking_time, meal_type)
    3) Load user inventory from groceries.json
    4) Score by ingredient overlap:
       score = matching_ingredients / total_recipe_ingredients
    5) Filter by cooking_time constraint in query
    6) Rank by score
    7) Return top 3 recipes
    """
    _ = user_id  # reserved for future user-scoped retrieval
    if not query.strip():
        return []
    try:
        final_top_k = max(1, int(top_k))
    except (TypeError, ValueError):
        final_top_k = _FINAL_TOP_K

    vector_hits = _vector_search_top_recipes(query, top_k=_VECTOR_TOP_K)
    inventory = _inventory_from_json()
    user_ingredients = _extract_query_ingredients(query)
    user_ingredient_set = set(user_ingredients)
    time_limit_minutes = _extract_time_constraint_minutes(query)

    if not vector_hits:
        return _graph_fallback_recipes(
            inventory,
            time_limit_minutes=time_limit_minutes,
            top_k=final_top_k,
        )

    # Neo4j lookup is optional and only for recipes with missing ingredient metadata.
    titles_missing_ingredients = [
        _extract_recipe_title(hit)
        for hit in vector_hits
        if not _normalize_ingredients((hit.get("metadata", {}) or {}).get("ingredients", []))
        and _extract_recipe_title(hit)
    ]
    fallback_ingredients_by_title: dict[str, list[str]] = {}
    if titles_missing_ingredients:
        try:
            fallback_ingredients_by_title = _neo4j_recipe_ingredients(titles_missing_ingredients)
        except Exception:
            fallback_ingredients_by_title = {}

    scored_results: list[dict[str, Any]] = []
    for hit in vector_hits:
        metadata = hit.get("metadata", {}) or {}
        title = str(metadata.get("title") or "").strip()
        if not title:
            continue

        ingredients = _normalize_ingredients(metadata.get("ingredients", []))
        if not ingredients:
            ingredients = fallback_ingredients_by_title.get(_normalized_string(title), [])
        recipe_ingredient_set = set(ingredients)

        cooking_time = str(metadata.get("cooking_time", "")).strip()
        meal_type = str(metadata.get("meal_type", "")).strip()
        diet = str(metadata.get("diet", "")).strip()

        if time_limit_minutes is not None:
            cooking_minutes = _parse_cooking_minutes(cooking_time)
            if cooking_minutes is None or cooking_minutes > time_limit_minutes:
                continue

        total_recipe_ingredients = len(ingredients)
        query_matching_ingredients = sorted(user_ingredient_set & recipe_ingredient_set)
        query_match_count = len(query_matching_ingredients)
        overlap_score = (
            query_match_count / total_recipe_ingredients if total_recipe_ingredients else 0.0
        )
        contains_all_query_ingredients = (
            bool(user_ingredient_set) and user_ingredient_set.issubset(recipe_ingredient_set)
        )

        inventory_matched_ingredients = [
            ingredient for ingredient in ingredients if ingredient in inventory
        ]
        missing_ingredients = [
            ingredient for ingredient in ingredients if ingredient not in set(inventory_matched_ingredients)
        ]

        scored_results.append(
            {
                "id": hit.get("id"),
                "score": overlap_score,
                "vector_score": float(hit.get("vector_score") or 0.0),
                "recipe": {
                    "title": title,
                    "ingredients": ingredients,
                    "cooking_time": cooking_time,
                    "meal_type": meal_type,
                    "diet": diet,
                },
                # Query-based match details for strict ingredient retrieval UX.
                "matching_ingredients": query_matching_ingredients,
                "matched_ingredients": (
                    query_matching_ingredients
                    if user_ingredient_set
                    else inventory_matched_ingredients
                ),
                "query_match_count": query_match_count,
                "contains_all_query_ingredients": contains_all_query_ingredients,
                "inventory_matched_ingredients": inventory_matched_ingredients,
                "missing_ingredients": missing_ingredients,
                "total_recipe_ingredients": total_recipe_ingredients,
            }
        )
    print("[Graph] Ingredient filtering executed")

    if user_ingredient_set:
        exact_matches = [
            row for row in scored_results
            if row.get("contains_all_query_ingredients")
        ]
        if exact_matches:
            candidate_results = exact_matches
        else:
            # REVISION: We take anything that has ANY match (> 0)
            # This prevents the "nothing matches" error.
            candidate_results = [
                row for row in scored_results
                if row.get("score", 0) > 0
            ]
            
            # If still absolutely nothing matches the ingredients, 
            # fall back to the raw Vector Search results (semantic match)
            if not candidate_results:
                candidate_results = scored_results
    else:
        candidate_results = scored_results

    # Hybrid ranking: ingredient match dominates vector similarity
    for row in candidate_results:

        ingredient_score = float(row.get("score") or 0.0)
        vector_score = float(row.get("vector_score") or 0.0)

        row["final_score"] = (
            0.7 * ingredient_score +
            0.3 * vector_score
        )

    candidate_results.sort(
        key=lambda row: row.get("final_score", 0),
        reverse=True,
    )

    # Step 1: strict filtering results
    results = candidate_results[:final_top_k]

    # Step 2: relax ingredient constraint
    if not results:

        relaxed_results = sorted(
            scored_results,
            key=lambda row: (
                float(row.get("score") or 0.0),
                float(row.get("vector_score") or 0.0),
            ),
            reverse=True,
        )

        results = relaxed_results[:final_top_k]

# Step 3: fallback to graph search
    if not results:
        results = _graph_fallback_recipes(
            inventory,
            time_limit_minutes=None,
            top_k=final_top_k
        )

    return results


def find_recipe(query: str, *, top_k: int = _FINAL_TOP_K) -> list[dict[str, Any]]:
    """
    Compatibility wrapper for agent tool routing.
    """
    return retrieve_recipes(query, top_k=top_k)
