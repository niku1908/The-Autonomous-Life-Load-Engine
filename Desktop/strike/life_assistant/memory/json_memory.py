
from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any


_LOCK = threading.RLock()
_BASE_DIR = Path(__file__).resolve().parent.parent
_DATA_DIR = _BASE_DIR / "data"

_TASKS_FILE = _DATA_DIR / "tasks.json"
_GROCERIES_FILE = _DATA_DIR / "groceries.json"
_MEALS_FILE = _DATA_DIR / "meals.json"
_PROFILE_FILE = _DATA_DIR / "profile.json"

_GROCERY_ALIASES = {
    "egg": "eggs",
    "eggs": "eggs",
}


def normalize_grocery_item(item: Any) -> str:
    name = str(item or "").strip().lower()
    if not name:
        return ""
    return _GROCERY_ALIASES.get(name, name)


def _ensure_file_unlocked(path: Path, default: Any) -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        _write_json_unlocked(path, default)


def _read_json_unlocked(path: Path, default: Any) -> Any:
    _ensure_file_unlocked(path, default)
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def _write_json_unlocked(path: Path, payload: Any) -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=True)
    temp_path.replace(path)


def load_tasks() -> list[dict[str, Any]]:
    with _LOCK:
        data = _read_json_unlocked(_TASKS_FILE, [])
        return data if isinstance(data, list) else []


def add_task(task_data: dict[str, Any]) -> list[dict[str, Any]]:
    with _LOCK:
        tasks = _read_json_unlocked(_TASKS_FILE, [])
        if not isinstance(tasks, list):
            tasks = []
        tasks.append(task_data)
        _write_json_unlocked(_TASKS_FILE, tasks)
        return tasks


def save_tasks(tasks: list[dict[str, Any]]) -> None:
    with _LOCK:
        _write_json_unlocked(_TASKS_FILE, tasks)


def load_groceries() -> list[dict[str, Any]]:
    with _LOCK:
        data = _read_json_unlocked(_GROCERIES_FILE, {})
        grocery_map = _normalize_grocery_map(data)
        return _grocery_map_to_items(grocery_map)


def update_grocery(item: str, quantity: float | int) -> list[dict[str, Any]]:
    with _LOCK:
        raw = _read_json_unlocked(_GROCERIES_FILE, {})
        grocery_map = _normalize_grocery_map(raw)
        normalized_item = normalize_grocery_item(item)
        if not normalized_item:
            return _grocery_map_to_items(grocery_map)
        grocery_map[normalized_item] = quantity
        _write_json_unlocked(_GROCERIES_FILE, grocery_map)
        return _grocery_map_to_items(grocery_map)


def save_groceries(groceries: list[dict[str, Any]]) -> None:
    with _LOCK:
        grocery_map = _normalize_grocery_map(groceries)
        _write_json_unlocked(_GROCERIES_FILE, grocery_map)


def load_meals() -> list[dict[str, Any]]:
    with _LOCK:
        data = _read_json_unlocked(_MEALS_FILE, [])
        return data if isinstance(data, list) else []


def log_meal(meal_data: dict[str, Any]) -> list[dict[str, Any]]:
    with _LOCK:
        meals = _read_json_unlocked(_MEALS_FILE, [])
        if not isinstance(meals, list):
            meals = []
        meals.append(meal_data)
        _write_json_unlocked(_MEALS_FILE, meals)
        return meals


def save_meals(meals: list[dict[str, Any]]) -> None:
    with _LOCK:
        _write_json_unlocked(_MEALS_FILE, meals)


def load_profile() -> dict[str, Any]:
    with _LOCK:
        data = _read_json_unlocked(_PROFILE_FILE, {})
        return data if isinstance(data, dict) else {}


def save_profile(profile: dict[str, Any]) -> None:
    with _LOCK:
        _write_json_unlocked(_PROFILE_FILE, profile)


def _normalize_grocery_map(data: Any) -> dict[str, float | int]:
    """
    Normalize groceries from either legacy list format:
    [{"item":"milk","quantity":2}]
    or dict format:
    {"milk":2}
    into a consistent dict format.
    """
    normalized: dict[str, float | int] = {}

    if isinstance(data, dict):
        for key, value in data.items():
            item = normalize_grocery_item(key)
            if not item:
                continue
            normalized[item] = _to_number(value)
        return normalized

    if isinstance(data, list):
        for row in data:
            if not isinstance(row, dict):
                continue
            item = normalize_grocery_item(row.get("item", ""))
            if not item:
                continue
            normalized[item] = _to_number(row.get("quantity", 0))
        return normalized

    return normalized


def _grocery_map_to_items(grocery_map: dict[str, float | int]) -> list[dict[str, Any]]:
    return [{"item": item, "quantity": quantity} for item, quantity in grocery_map.items()]


def _to_number(value: Any) -> float | int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0
    if number.is_integer():
        return int(number)
    return number
