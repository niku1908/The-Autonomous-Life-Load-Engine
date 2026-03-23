
from __future__ import annotations

import os
from typing import Any

from graph.neo4j_client import (
    _session_kwargs,
    add_cooked_meal,
    add_task_node,
    connect,
    create_user_if_not_exists,
    link_recipe_ingredient,
)


def _is_graph_enabled() -> bool:
    return bool(
        os.getenv("NEO4J_URI")
        and os.getenv("NEO4J_USER")
        and os.getenv("NEO4J_PASSWORD")
    )


def sync_task(task: dict[str, Any]) -> bool:
    """Sync task node and user-task relationship to Neo4j."""
    if not _is_graph_enabled():
        return False

    create_user_if_not_exists()
    saved_task = add_task_node(task)
    # Ensure the key is lowercase and stripped for consistent Graph nodes
    raw_key = str(saved_task.get("task_key") or task.get("id") or task.get("title") or "")
    task_key = raw_key.strip().lower()
    if not task_key:
        return False

    user_id = os.getenv("ASSISTANT_USER_ID", "default-user")
    query = """
    MERGE (u:User {user_id: $user_id})
    MERGE (t:Task {task_key: $task_key})
    MERGE (u)-[:HAS_TASK]->(t)
    """
    driver = connect()
    with driver.session(**_session_kwargs()) as session:
        session.run(query, user_id=user_id, task_key=task_key)
    return True


def sync_meal(meal: dict[str, Any]) -> bool:
    """Sync cooked meal node and user-meal relationship to Neo4j."""
    if not _is_graph_enabled():
        return False

    create_user_if_not_exists()
    saved_meal = add_cooked_meal(meal)
    meal_key = str(
        saved_meal.get("meal_key")
        or meal.get("id")
        or meal.get("name")
        or meal.get("meal")
        or ""
    )
    if not meal_key:
        return False

    user_id = os.getenv("ASSISTANT_USER_ID", "default-user")
    query = """
    MERGE (u:User {user_id: $user_id})
    MERGE (m:Meal {meal_key: $meal_key})
    MERGE (u)-[:COOKED]->(m)
    """
    driver = connect()
    with driver.session(**_session_kwargs()) as session:
        session.run(query, user_id=user_id, meal_key=meal_key)
    return True


def sync_recipe_ingredients(recipe: dict[str, Any]) -> int:
    """
    Create recipe-ingredient relationships.
    Returns the number of links attempted.
    """
    if not _is_graph_enabled():
        return 0

    recipe_name = str(recipe.get("title") or recipe.get("name") or "").strip()
    ingredients = recipe.get("ingredients", [])
    if isinstance(ingredients, str):
        ingredients = [part.strip() for part in ingredients.split(",") if part.strip()]
    if not recipe_name or not isinstance(ingredients, list):
        return 0

    # count = 0
    # REVISION: Send all ingredients in one single database transaction
    query = """
    MERGE (r:Recipe {name: $recipe_name})
    WITH r
    UNWIND $ingredients AS ingredient_name
    WITH r, toLower(trim(ingredient_name)) AS cleaned_name
    WHERE cleaned_name <> ""
    MERGE (i:Ingredient {name: cleaned_name})
    MERGE (r)-[:USES]->(i)
    """
    
    driver = connect()
    with driver.session(**_session_kwargs()) as session:
        session.run(query, recipe_name=recipe_name, ingredients=ingredients)
    
    return len(ingredients)


def sync_user_inventory(groceries: list[dict[str, Any]]) -> int:
    """
    Sync groceries.json inventory to Neo4j as:
    (User)-[:HAS_INGREDIENT]->(Ingredient)

    Only items with quantity > 0 are linked.
    Existing links not present in current groceries are removed.
    Returns number of active ingredient links after sync.
    """
    if not _is_graph_enabled():
        return 0

    create_user_if_not_exists()
    user_id = os.getenv("ASSISTANT_USER_ID", "default-user")

    ingredients: list[str] = []
    for row in groceries:
        item = str(row.get("item", "")).strip().lower()
        if not item:
            continue
        quantity_raw = row.get("quantity", 0)
        try:
            quantity = float(quantity_raw)
        except (TypeError, ValueError):
            quantity = 0.0
        if quantity > 0:
            ingredients.append(item)

    deduped_ingredients = list(dict.fromkeys(ingredients))

    driver = connect()
    cleanup_query = """
    MERGE (u:User {user_id: $user_id})
    WITH u
    OPTIONAL MATCH (u)-[rel:HAS_INGREDIENT]->(i:Ingredient)
    WHERE NOT i.name IN $ingredients
    DELETE rel
    """
    upsert_query = """
    MERGE (u:User {user_id: $user_id})
    WITH u, $ingredients AS ingredients
    UNWIND ingredients AS ingredient_name
    MERGE (i:Ingredient {name: ingredient_name})
    MERGE (u)-[:HAS_INGREDIENT]->(i)
    """

    with driver.session(**_session_kwargs()) as session:
        # ALWAYS run cleanup first to remove old inventory links
        session.run(cleanup_query, user_id=user_id, ingredients=deduped_ingredients).consume()
        
        # ONLY run upsert if there are actually items to add back
        if deduped_ingredients:
            session.run(
                upsert_query,
                user_id=user_id,
                ingredients=deduped_ingredients,
            ).consume()

    return len(deduped_ingredients)
