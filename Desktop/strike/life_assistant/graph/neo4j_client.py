
from __future__ import annotations

import os
from typing import Any

try:
    from neo4j import GraphDatabase
except ImportError:  # pragma: no cover - handled at runtime when dependency is missing
    GraphDatabase = None  # type: ignore[assignment]

_driver: Any | None = None


def _session_kwargs() -> dict[str, Any]:
    database = os.getenv("NEO4J_DATABASE")
    return {"database": database} if database else {}


def connect() -> Any:
    """Connect to Neo4j Aura and return a shared driver instance."""
    global _driver
    if _driver is not None:
        return _driver

    if GraphDatabase is None:
        raise RuntimeError(
            "The 'neo4j' package is not installed. Run: pip install neo4j"
        )

    uri = os.getenv("NEO4J_URI")
    username = os.getenv("NEO4J_USER")
    password = os.getenv("NEO4J_PASSWORD")

    if not uri or not username or not password:
        raise ValueError(
            "Missing Neo4j credentials. Set NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD."
        )

    try:
        _driver = GraphDatabase.driver(
            uri,
            auth=(username, password),
            notifications_min_severity="OFF",
        )
    except TypeError:
        _driver = GraphDatabase.driver(uri, auth=(username, password))
    _driver.verify_connectivity()
    return _driver


def close() -> None:
    global _driver
    if _driver is not None:
        _driver.close()
        _driver = None


def create_user_if_not_exists() -> dict[str, Any]:
    """
    Create a single assistant user node if missing.
    Uses env vars: ASSISTANT_USER_ID, ASSISTANT_USER_NAME.
    """
    driver = connect()
    user_id = os.getenv("ASSISTANT_USER_ID", "default-user")
    user_name = os.getenv("ASSISTANT_USER_NAME", "Life Assistant User")

    query = """
    MERGE (u:User {user_id: $user_id})
    ON CREATE SET u.name = $user_name, u.created_at = datetime()
    ON MATCH SET u.name = coalesce(u.name, $user_name)
    RETURN u.user_id AS user_id, u.name AS name
    """
    with driver.session(**_session_kwargs()) as session:
        record = session.run(query, user_id=user_id, user_name=user_name).single()
        return dict(record) if record else {"user_id": user_id, "name": user_name}


def add_task_node(task: dict[str, Any]) -> dict[str, Any]:
    """Create or update a Task node with MERGE to prevent duplicates."""
    driver = connect()

    task_name = str(task.get("task") or task.get("title") or "").strip()
    task_key = str(task.get("id") or task.get("task_id") or task_name or "")
    if not task_key:
        raise ValueError("Task must include at least one of: id, task_id, or title.")

    query = """
    MERGE (t:Task {task_key: $task_key})
    ON CREATE SET t.created_at = datetime()
    SET t.name = $task_name,
        t.task = $task_name,
        t.title = $task_name,
        t.date = $date,
        t.start_time = $start_time,
        t.end_time = $end_time,
        t.status = $status,
        t.priority = $priority,
        t.due_date = $due_date,
        t.updated_at = datetime()
    RETURN t.task_key AS task_key, t.name AS name
    """
    params = {
        "task_key": task_key,
        "task_name": task_name,
        "date": task.get("date"),
        "start_time": task.get("start_time"),
        "end_time": task.get("end_time"),
        "status": task.get("status"),
        "priority": task.get("priority"),
        "due_date": task.get("due_date"),
    }
    with driver.session(**_session_kwargs()) as session:
        record = session.run(query, **params).single()
        return dict(record) if record else {"task_key": task_key}


def add_cooked_meal(meal: dict[str, Any]) -> dict[str, Any]:
    """Create or update a Meal node with MERGE to prevent duplicates."""
    driver = connect()

    meal_name = str(meal.get("name") or meal.get("meal") or "").strip()
    meal_key = str(meal.get("id") or meal.get("meal_id") or meal_name or "")
    if not meal_key:
        raise ValueError("Meal must include at least one of: id, meal_id, or name.")

    query = """
    MERGE (m:Meal {meal_key: $meal_key})
    ON CREATE SET m.created_at = datetime()
    SET m.name = $name,
        m.meal = $name,
        m.date = $date,
        m.cooked_on = $cooked_on,
        m.calories = $calories,
        m.meal_type = $meal_type,
        m.updated_at = datetime()
    RETURN m.meal_key AS meal_key, m.name AS name
    """
    params = {
        "meal_key": meal_key,
        "name": meal_name,
        "date": meal.get("date"),
        "cooked_on": meal.get("cooked_on"),
        "calories": meal.get("calories"),
        "meal_type": meal.get("meal_type"),
    }
    with driver.session(**_session_kwargs()) as session:
        record = session.run(query, **params).single()
        return dict(record) if record else {"meal_key": meal_key}


def link_recipe_ingredient(recipe: str, ingredient: str) -> dict[str, str]:
    """Create Recipe/Ingredient nodes and relationship without duplicates."""
    if not recipe or not ingredient:
        raise ValueError("Both recipe and ingredient are required.")

    driver = connect()
    query = """
    MERGE (r:Recipe {name: $recipe})
    MERGE (i:Ingredient {name: $ingredient})
    MERGE (r)-[:USES]->(i)
    RETURN r.name AS recipe, i.name AS ingredient
    """
    with driver.session(**_session_kwargs()) as session:
        record = session.run(query, recipe=recipe, ingredient=ingredient).single()
        return dict(record) if record else {"recipe": recipe, "ingredient": ingredient}
