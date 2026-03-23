
from __future__ import annotations

from datetime import date, datetime, timedelta
import json
from pathlib import Path
import re
from typing import Any

from rag.hybrid_retrieval import retrieve_recipes
from tools.grocery_tools import list_groceries
from tools.meal_tools import list_meals
from tools.task_tools import list_tasks


_PRIORITY_RANK = {"high": 0, "medium": 1, "low": 2}


def _rank_task(task: dict[str, Any]) -> tuple[int, str]:
    priority = str(task.get("priority", "medium")).lower()
    due_date = str(task.get("due_date") or "9999-12-31")
    return (_PRIORITY_RANK.get(priority, 3), due_date)


def _normalize_relative_date(value: Any, *, today: date) -> str | None:
    text = str(value or "").strip().lower()
    if not text:
        return None
    if re.match(r"^\d{4}-\d{2}-\d{2}$", text):
        return text
    if text in {"today", "tonight"}:
        return today.isoformat()
    if text == "tomorrow":
        return (today + timedelta(days=1)).isoformat()
    if text == "yesterday":
        return (today - timedelta(days=1)).isoformat()
    return None


def _coerce_iso_date(value: Any, *, today: date) -> str | None:
    normalized_relative = _normalize_relative_date(value, today=today)
    if normalized_relative:
        return normalized_relative

    text = str(value or "").strip()
    if not text:
        return None

    # Accept common user/date-file formats and normalize to YYYY-MM-DD.
    for date_format in (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d %b %Y",
        "%d %B %Y",
        "%b %d %Y",
        "%B %d %Y",
    ):
        try:
            return datetime.strptime(text, date_format).date().isoformat()
        except ValueError:
            continue
    return None


def _to_minutes(value: Any) -> int | None:
    match = re.match(r"^\s*(\d{2}):(\d{2})\s*$", str(value or ""))
    if not match:
        return None
    hour = int(match.group(1))
    minute = int(match.group(2))
    if hour < 0 or hour > 23 or minute < 0 or minute > 59:
        return None
    return hour * 60 + minute


def _parse_minutes_from_cooking_time(value: Any) -> int | None:
    match = re.search(r"(\d+)", str(value or ""))
    if not match:
        return None
    try:
        return int(match.group(1))
    except (TypeError, ValueError):
        return None


def _target_date_string(input_date: str | None) -> str:
    today = datetime.now().date()
    if input_date:
        normalized = _coerce_iso_date(input_date, today=today)
        if normalized:
            return normalized
    return today.isoformat()


def _tasks_for_date(target_date: str) -> list[dict[str, Any]]:
    today = datetime.now().date()
    resolved_target_date = _coerce_iso_date(target_date, today=today) or str(target_date).strip()
    rows: list[dict[str, Any]] = []
    for task in list_tasks():
        task_date = _coerce_iso_date(task.get("date") or task.get("due_date"), today=today)
        if task_date != resolved_target_date:
            continue
        if str(task.get("status", "")).lower() == "completed":
            continue
        rows.append(task)
    rows.sort(key=_rank_task)
    return rows


def _busy_blocks(tasks_for_day: list[dict[str, Any]]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for task in tasks_for_day:
        start = str(task.get("start_time") or "").strip()
        end = str(task.get("end_time") or "").strip()
        if not start or not end:
            continue
        start_m = _to_minutes(start)
        end_m = _to_minutes(end)
        if start_m is None or end_m is None or start_m >= end_m:
            continue
        blocks.append(
            {
                "title": str(task.get("title") or task.get("task") or "Task").strip(),
                "start_time": start,
                "end_time": end,
                "start_minutes": start_m,
                "end_minutes": end_m,
            }
        )
    blocks.sort(key=lambda b: (int(b["start_minutes"]), int(b["end_minutes"])))
    return blocks


def _morning_is_free(blocks: list[dict[str, Any]]) -> bool:
    morning_start = 6 * 60
    morning_end = 12 * 60
    for block in blocks:
        start_m = int(block.get("start_minutes", -1))
        end_m = int(block.get("end_minutes", -1))
        if start_m < morning_end and end_m > morning_start:
            return False
    return True


def _has_evening_meeting(tasks_for_day: list[dict[str, Any]], blocks: list[dict[str, Any]]) -> bool:
    evening_start = 18 * 60
    titles = {
        str(task.get("title") or task.get("task") or "").strip().lower()
        for task in tasks_for_day
    }
    if any("meeting" in title for title in titles):
        for block in blocks:
            if int(block.get("start_minutes", 0)) >= evening_start:
                return True
    for block in blocks:
        if int(block.get("start_minutes", 0)) >= evening_start:
            return True
    return False


def _recent_meal_names() -> set[str]:
    names: set[str] = set()
    for row in list_meals(limit=30):
        name = str(row.get("meal") or row.get("name") or "").strip().lower()
        if name:
            names.add(name)
    return names


def _title_key(title: Any) -> str:
    return str(title or "").strip().lower()


def _is_slot_match(recipe: dict[str, Any], slot: str | None) -> bool:
    if not slot:
        return True
    slot_key = str(slot).strip().lower()
    title = _title_key(recipe.get("title"))
    meal_type = _title_key(recipe.get("meal_type"))
    if slot_key in meal_type:
        return True
    if slot_key in title:
        return True
    aliases = {
        "breakfast": {"morning"},
        "lunch": {"midday", "afternoon"},
        "dinner": {"supper", "evening"},
    }
    for alias in aliases.get(slot_key, set()):
        if alias in meal_type or alias in title:
            return True
    return False


def _dedupe_recipes_by_title(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        recipe = row.get("recipe", {}) if isinstance(row, dict) else {}
        if not isinstance(recipe, dict):
            continue
        title = _title_key(recipe.get("title"))
        if not title or title in seen:
            continue
        seen.add(title)
        deduped.append(row)
    return deduped


def _candidate_recipe_pool(*, evening_meeting: bool) -> list[dict[str, Any]]:
    if evening_meeting:
        queries = [
            "quick breakfast recipes under 15 minutes",
            "quick lunch recipes under 25 minutes",
            "quick dinner recipes under 25 minutes",
            "healthy quick vegetarian meals",
        ]
    else:
        queries = [
            "healthy breakfast recipes",
            "balanced lunch recipes",
            "easy dinner recipes",
            "healthy variety vegetarian recipes",
        ]

    pool: list[dict[str, Any]] = []
    for query in queries:
        try:
            rows = retrieve_recipes(query, top_k=12)
            if isinstance(rows, list):
                pool.extend([row for row in rows if isinstance(row, dict)])
        except Exception:
            continue
    deduped_pool = _dedupe_recipes_by_title(pool)
    if deduped_pool:
        return deduped_pool
    return _local_recipe_fallback_pool()


def _local_recipe_fallback_pool() -> list[dict[str, Any]]:
    dataset_path = Path(__file__).resolve().parents[1] / "recipes" / "recipe_dataset.json"
    if not dataset_path.exists():
        return []
    try:
        payload = json.loads(dataset_path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(payload, list):
        return []

    rows: list[dict[str, Any]] = []
    for row in payload:
        if not isinstance(row, dict):
            continue
        title = str(row.get("title", "")).strip()
        if not title:
            continue
        rows.append(
            {
                "id": str(row.get("id", title)),
                "score": 0.0,
                "vector_score": 0.0,
                "recipe": {
                    "title": title,
                    "ingredients": row.get("ingredients", []),
                    "cooking_time": row.get("cooking_time", ""),
                    "meal_type": row.get("meal_type", ""),
                    "diet": row.get("diet", ""),
                },
            }
        )
    return _dedupe_recipes_by_title(rows)


def _choose_recipe(
    *,
    recipes: list[dict[str, Any]],
    used_titles: set[str],
    avoid_meals: set[str],
    min_minutes: int | None = None,
    max_minutes: int | None = None,
    slot: str | None = None,
) -> dict[str, Any] | None:
    try:
        results = recipes
    except Exception:
        results = []
    inventory = _build_inventory_set()

    scored_candidates = []

    for row in results:

        recipe = row.get("recipe", {}) if isinstance(row, dict) else {}
        if not isinstance(recipe, dict):
            continue

        title = str(recipe.get("title", "")).strip()
        if not title:
            continue

        title_key = title.lower()

        if title_key in used_titles or title_key in avoid_meals:
            continue

        ingredients = recipe.get("ingredients", [])

        inventory_matches = [
            item for item in ingredients
            if str(item).lower() in inventory
        ]

        match_score = len(inventory_matches)
        

        minutes = _parse_minutes_from_cooking_time(recipe.get("cooking_time"))

        if min_minutes is not None and (minutes is None or minutes < min_minutes):
            continue

        if max_minutes is not None and (minutes is None or minutes > max_minutes):
            continue

        total_ingredients = len(ingredients) if isinstance(ingredients, list) else 0
        if total_ingredients > 0 and (match_score / total_ingredients) > 0.5:
            match_score += 5

        if _is_slot_match(recipe, slot):
            match_score += 3

        scored_candidates.append(
            {
                "score": match_score,
                "recipe": recipe,
            }
        )
    
    if not scored_candidates:
        return None

    scored_candidates.sort(key=lambda x: x["score"], reverse=True)
    recipe = scored_candidates[0]["recipe"]

    title = str(recipe.get("title", "")).strip()
    used_titles.add(title.lower())

    return {
        "title": title,
        "cooking_time": str(recipe.get("cooking_time", "")).strip() or "N/A",
        "ingredients": recipe.get("ingredients", []),
        "minutes": _parse_minutes_from_cooking_time(recipe.get("cooking_time")),
    }



def _build_meal_plan(tasks_for_day: list[dict[str, Any]]) -> dict[str, Any]:

    blocks = _busy_blocks(tasks_for_day)
    morning_free = _morning_is_free(blocks)
    evening_meeting = _has_evening_meeting(tasks_for_day, blocks)

    avoid_meals = _recent_meal_names()
    used_titles: set[str] = set()

    candidate_recipes = _candidate_recipe_pool(evening_meeting=evening_meeting)

    breakfast = _choose_recipe(
        recipes=candidate_recipes,
        used_titles=used_titles,
        avoid_meals=avoid_meals,
        min_minutes=None,
        max_minutes=20,
        slot="breakfast",
    )

    lunch = _choose_recipe(
        recipes=candidate_recipes,
        used_titles=used_titles,
        avoid_meals=avoid_meals,
        max_minutes=30,
        slot="lunch",
    )

    dinner = _choose_recipe(
        recipes=candidate_recipes,
        used_titles=used_titles,
        avoid_meals=avoid_meals,
        max_minutes=25 if evening_meeting else 45,
        slot="dinner",
    )

    return {
        "breakfast": breakfast or {"title": "No suitable breakfast found"},
        "lunch": lunch or {"title": "No suitable lunch found"},
        "dinner": dinner or {"title": "No suitable dinner found"},
        "busy_blocks": [
            {
                "title": block["title"],
                "start_time": block["start_time"],
                "end_time": block["end_time"],
            }
            for block in blocks
        ],
        "morning_free": morning_free,
        "evening_meeting": evening_meeting,
    }

def _build_inventory_set() -> set[str]:
    names: set[str] = set()
    for row in list_groceries():
        item = str(row.get("item", "")).strip().lower()
        if not item:
            continue
        try:
            quantity = float(row.get("quantity", 0))
        except (TypeError, ValueError):
            quantity = 0.0
        if quantity > 0:
            names.add(item)
    return names


def _missing_grocery_count_for_plan(meal_plan: dict[str, Any], inventory: set[str]) -> int:
    missing: set[str] = set()
    for slot in ("breakfast", "lunch", "dinner"):
        recipe = meal_plan.get(slot, {})
        if not isinstance(recipe, dict):
            continue
        ingredients = recipe.get("ingredients", [])
        if not isinstance(ingredients, list):
            continue
        for ingredient in ingredients:
            item = str(ingredient or "").strip().lower()
            if item and item not in inventory:
                missing.add(item)
    return len(missing)


def _recipe_complexity_score(meal_plan: dict[str, Any]) -> float:
    minutes_values: list[int] = []
    for slot in ("breakfast", "lunch", "dinner"):
        recipe = meal_plan.get(slot, {})
        if not isinstance(recipe, dict):
            continue
        minutes = recipe.get("minutes")
        if isinstance(minutes, int):
            minutes_values.append(minutes)
    if not minutes_values:
        return 0.0
    average_minutes = sum(minutes_values) / len(minutes_values)
    # Map avg cooking minutes to 0-10 scale.
    return min(10.0, max(0.0, average_minutes / 10.0))


def _mental_load(tasks_count: int, missing_groceries: int, recipe_complexity: float) -> tuple[float, str]:
    load_score = (tasks_count * 0.4) + (missing_groceries * 0.3) + (recipe_complexity * 0.3)
    load_score = max(0.0, min(10.0, load_score))
    
    # NEW: More descriptive suggestions
    if load_score > 7:
        suggestion = "High load detected. Stick to 15-min meals to avoid burnout."
    elif tasks_count > 4:
        suggestion = "Heavy task list today. Choosing low-complexity recipes."
    else:
        suggestion = "System load is nominal. Balanced meals are recommended."
        
    return load_score, suggestion


def build_daily_plan(
    *,
    date: str | None = None,
    task_limit: int = 5,
    recipe_query: str = "healthy quick meal",
    recipe_limit: int = 3,
) -> dict[str, Any]:
    target_date = _target_date_string(date)
    pending_tasks = _tasks_for_date(target_date)

    groceries = list_groceries()
    low_stock = [item for item in groceries if float(item.get("quantity", 0) or 0) <= 1]
    recent_meals = list_meals(limit=15)
    meal_plan = _build_meal_plan(pending_tasks)

    # Preserve backward-compatible generic suggestions too.
    
    recipe_suggestions = []

    inventory = _build_inventory_set()
    missing_groceries = _missing_grocery_count_for_plan(meal_plan, inventory)
    recipe_complexity = _recipe_complexity_score(meal_plan)
    mental_load_score, suggestion = _mental_load(
        tasks_count=len(pending_tasks),
        missing_groceries=missing_groceries,
        recipe_complexity=recipe_complexity,
    )

    return {
        "date": target_date,
        "tasks": pending_tasks[:task_limit],
        "low_stock_groceries": low_stock,
        "recent_meals": recent_meals,
        "suggested_recipes": [item.get("recipe", {}) for item in recipe_suggestions],
        "meal_plan": {
        "breakfast": meal_plan["breakfast"].get("title", "No suitable breakfast found"),
        "lunch": meal_plan["lunch"].get("title", "No suitable lunch found"),
        "dinner": meal_plan["dinner"].get("title", "No suitable dinner found"),
    },
        "busy_blocks": meal_plan["busy_blocks"],
        "rules_applied": {
            "morning_free": meal_plan["morning_free"],
            "evening_meeting": meal_plan["evening_meeting"],
            "avoid_repeated_meals": True,
        },
        "mental_load": {
            "score": round(mental_load_score, 1),
            "tasks_count": len(pending_tasks),
            "missing_groceries": missing_groceries,
            "recipe_complexity": round(recipe_complexity, 1),
            "suggestion": suggestion,
        },
    }


def generate_daily_plan(
    *,
    date: str | None = None,
    task_limit: int = 5,
    recipe_query: str = "healthy quick meal",
    recipe_limit: int = 3,
) -> dict[str, Any]:
    """
    Compatibility wrapper for agent tool routing.
    """
    return build_daily_plan(
        date=date,
        task_limit=task_limit,
        recipe_query=recipe_query,
        recipe_limit=recipe_limit,
    )


def general_chat_context() -> dict[str, Any]:
    """
    Lightweight context tool for GENERAL_CHAT intent.
    """
    tasks = list_tasks()
    groceries = list_groceries()
    meals = list_meals(limit=5)
    return {
        "task_count": len(tasks),
        "pending_task_count": sum(
            1 for task in tasks if str(task.get("status", "")).lower() != "completed"
        ),
        "grocery_count": len(groceries),
        "meal_count": len(meals),
        "recent_tasks": tasks[-3:],
        "recent_meals": meals[-3:],
    }
