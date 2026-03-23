
from __future__ import annotations

from datetime import date, datetime, timezone
import uuid
from typing import Any

from graph.graph_updates import sync_meal, sync_recipe_ingredients
from memory.json_memory import load_meals, log_meal as persist_meal


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def list_meals(limit: int | None = None) -> list[dict[str, Any]]:
    meals = load_meals()
    if limit is None or limit <= 0:
        return meals
    return meals[-limit:]


def add_meal(meal_data: dict[str, Any]) -> dict[str, Any]:
    meal_name = str(meal_data.get("meal") or meal_data.get("name") or "").strip().lower()
    meal_display_name = meal_name.title()
    meal_date = str(meal_data.get("date") or date.today().isoformat()).strip()

    meal_record = {
        "meal": meal_name,
        "date": meal_date,
    }
    if not meal_record["meal"]:
        raise ValueError("Meal name is required.")

    graph_payload = {
        "id": str(meal_data.get("id") or uuid.uuid4()),
        "meal": meal_name,
        "name": meal_display_name,
        "date": meal_date,
        "ingredients": meal_data.get("ingredients", []),
        "cooking_time": meal_data.get("cooking_time"),
        "meal_type": meal_data.get("meal_type"),
        "diet": meal_data.get("diet"),
        "cooked_on": meal_data.get("cooked_on") or meal_date,
        "notes": meal_data.get("notes", ""),
        "created_at": _utc_now_iso(),
    }

    persist_meal(meal_record)
    try:
        sync_meal(graph_payload)
        sync_recipe_ingredients({"title": graph_payload["name"], "ingredients": graph_payload.get("ingredients", [])})
    except Exception:
        pass
    return meal_record


def log_meal(meal_data: dict[str, Any]) -> dict[str, Any]:
    """
    Compatibility wrapper for agent tool routing.
    """
    return add_meal(meal_data)
