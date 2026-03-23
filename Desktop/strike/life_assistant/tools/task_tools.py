
from __future__ import annotations

from datetime import datetime, timezone, timedelta
import re
import uuid
from typing import Any

from graph.graph_updates import sync_task
# from planner_tools import _normalize_relative_date
from memory.json_memory import add_task as persist_task, load_tasks, save_tasks

_TIME_RANGE_PATTERN = re.compile(r"^\s*\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}\s*$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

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

def _to_24h(time_text: str) -> str | None:
    text = time_text.strip().lower()
    match = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", text)
    if not match:
        return None

    hour = int(match.group(1))
    minute = int(match.group(2) or "0")
    meridiem = match.group(3)

    if minute < 0 or minute > 59:
        return None

    if meridiem:
        if hour < 1 or hour > 12:
            return None
        if meridiem == "am":
            hour = 0 if hour == 12 else hour
        else:  # pm
            hour = 12 if hour == 12 else hour + 12
    else:
        if hour > 23:
            return None

    return f"{hour:02d}:{minute:02d}"


def _normalize_title(value: Any) -> str:
    text = str(value or "").strip().lower()
    return re.sub(r"\s+", " ", text)


def _time_to_minutes(time_text: str) -> int | None:
    match = re.match(r"^(\d{2}):(\d{2})$", str(time_text or "").strip())
    if not match:
        return None
    hour = int(match.group(1))
    minute = int(match.group(2))
    if hour < 0 or hour > 23 or minute < 0 or minute > 59:
        return None
    return hour * 60 + minute


def _is_corrupted_time_field(value: Any) -> bool:
    if value is None:
        return False
    text = str(value).strip()
    if not text:
        return False
    return bool(_TIME_RANGE_PATTERN.match(text))


def _normalize_task_payload(task: dict[str, Any]) -> dict[str, Any] | None:
    normalized = dict(task)

    task_title = str(normalized.get("task") or normalized.get("title") or "").strip()
    if not task_title:
        return None
    normalized["task"] = task_title
    normalized["title"] = task_title

    task_date = normalized.get("date") or normalized.get("due_date")
    task_date_text = str(task_date).strip() if task_date is not None else ""
    normalized["date"] = task_date_text or None
    normalized["due_date"] = str(normalized.get("due_date") or task_date_text).strip() or None

    raw_start = normalized.get("start_time")
    raw_end = normalized.get("end_time")

    if _is_corrupted_time_field(raw_start) or _is_corrupted_time_field(raw_end):
        return None

    normalized_start = (
        _to_24h(str(raw_start).strip())
        if raw_start is not None and str(raw_start).strip()
        else None
    )
    normalized_end = (
        _to_24h(str(raw_end).strip())
        if raw_end is not None and str(raw_end).strip()
        else None
    )

    if raw_start is not None and str(raw_start).strip() and normalized_start is None:
        return None
    if raw_end is not None and str(raw_end).strip() and normalized_end is None:
        return None
    # REVISION: If start exists but end is missing, default to 60 mins
    if normalized_start and not normalized_end:
        start_m = _time_to_minutes(normalized_start)
        if start_m is not None:
            end_m = (start_m + 60) % 1440  # Wrap around midnight
            h, m = divmod(end_m, 60)
            normalized_end = f"{h:02d}:{m:02d}"

    if normalized_start and normalized_end:
        start_minutes = _time_to_minutes(normalized_start)
        end_minutes = _time_to_minutes(normalized_end)
        if start_minutes is None or end_minutes is None or start_minutes >= end_minutes:
            return None

    normalized["start_time"] = normalized_start
    normalized["end_time"] = normalized_end
    return normalized


def _task_identity_key(task: dict[str, Any]) -> tuple[str, str, str] | None:
    title = _normalize_title(task.get("task") or task.get("title"))
    date_value = str(task.get("date") or "").strip()
    start_time = str(task.get("start_time") or "").strip()
    if not title or not date_value or not start_time:
        return None
    return (title, date_value, start_time)


def _sanitize_and_dedupe_tasks(tasks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    cleaned: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    changed = False

    for row in tasks:
        if not isinstance(row, dict):
            changed = True
            continue

        normalized = _normalize_task_payload(row)
        if normalized is None:
            changed = True
            continue

        key = _task_identity_key(normalized)
        if key is not None and key in seen:
            changed = True
            continue
        if key is not None:
            seen.add(key)

        if normalized != row:
            changed = True
        cleaned.append(normalized)

    return cleaned, changed


def _load_clean_tasks(*, persist: bool = True) -> list[dict[str, Any]]:
    raw_tasks = load_tasks()
    cleaned, changed = _sanitize_and_dedupe_tasks(raw_tasks)
    if persist and changed:
        save_tasks(cleaned)
    return cleaned


def create_task(task_data: dict[str, Any]) -> dict[str, Any]:
    # REVISION: Use the normalize_title helper immediately
    raw_title = task_data.get("task") or task_data.get("title") or ""
    task_name = _normalize_title(raw_title) 
    
    if not task_name:
        raise ValueError("Task name is required.")

    normalized_start = _to_24h(str(task_data.get("start_time", "")).strip()) if task_data.get("start_time") else None
    normalized_end = _to_24h(str(task_data.get("end_time", "")).strip()) if task_data.get("end_time") else None
    if task_data.get("start_time") and normalized_start is None:
        raise ValueError("Invalid start_time format. Use values like '2 pm' or '14:00'.")
    if task_data.get("end_time") and normalized_end is None:
        raise ValueError("Invalid end_time format. Use values like '3 pm' or '15:00'.")
    if task_data.get("start_time") and _is_corrupted_time_field(task_data.get("start_time")):
        raise ValueError("Invalid start_time value.")
    if task_data.get("end_time") and _is_corrupted_time_field(task_data.get("end_time")):
        raise ValueError("Invalid end_time value.")
    if normalized_start and normalized_end:
        start_minutes = _time_to_minutes(normalized_start)
        end_minutes = _time_to_minutes(normalized_end)
        if start_minutes is None or end_minutes is None or start_minutes >= end_minutes:
            raise ValueError("start_time must be before end_time.")

    from datetime import date as dt_date # Ensure this import is at the top
    raw_date = str(task_data.get("date") or task_data.get("due_date") or "").strip()
    
    # Use the helper to turn "tomorrow" into "2026-03-21"
    # Note: You might need to move _normalize_relative_date to a shared utils file 
    # or redefine it slightly here.
    normalized_date = _normalize_relative_date(raw_date, today=dt_date.today()) or raw_date
    existing_tasks = _load_clean_tasks(persist=True)
    incoming_key = (
        _normalize_title(task_name),
        str(normalized_date or ""),
        str(normalized_start or ""),
    )
    for existing in existing_tasks:
        existing_key = _task_identity_key(existing)
        if existing_key is None:
            continue
        if existing_key == incoming_key:
            duplicate = dict(existing)
            duplicate["duplicate"] = True
            duplicate["message"] = "Task already exists."
            return duplicate
    priority_map = {"high": 3, "medium": 2, "low": 1}
    priority_val = str(task_data.get("priority", "medium")).lower()
    task = {
        "id": str(task_data.get("id") or uuid.uuid4()),
        "task": task_name,
        "title": task_name,
        "date": normalized_date,
        "start_time": normalized_start,
        "end_time": normalized_end,
        "description": str(task_data.get("description", "")).strip(),
        "priority": str(task_data.get("priority", "medium")).lower(),
        "priority_weight": priority_map.get(priority_val, 2),
        "status": str(task_data.get("status", "pending")).lower(),
        "due_date": task_data.get("due_date") or normalized_date,
        "created_at": task_data.get("created_at") or _utc_now_iso(),
        "updated_at": _utc_now_iso(),
    }

    persist_task(task)
    task["graph_sync"] = False
    try:
        task["graph_sync"] = bool(sync_task(task))
    except Exception as exc:
        task["graph_sync_error"] = str(exc)
    return task


def add_task(task_data: dict[str, Any]) -> dict[str, Any]:
    """
    Compatibility wrapper for agent tool routing.
    """
    return create_task(task_data)


def list_tasks(status: str | None = None) -> list[dict[str, Any]]:
    tasks = _load_clean_tasks(persist=True)
    if status is None:
        return tasks
    normalized_status = status.lower().strip()
    return [task for task in tasks if str(task.get("status", "")).lower() == normalized_status]


def complete_task(task_id: str) -> dict[str, Any] | None:
    tasks = _load_clean_tasks(persist=True)
    for task in tasks:
        if str(task.get("id")) == str(task_id):
            task["status"] = "completed"
            task["completed_at"] = _utc_now_iso()
            task["updated_at"] = _utc_now_iso()
            save_tasks(tasks)
            try:
                task["graph_sync"] = bool(sync_task(task))
            except Exception as exc:
                task["graph_sync_error"] = str(exc)
            return task
    return None


def delete_task(task_id: str) -> bool:
    tasks = _load_clean_tasks(persist=True)
    filtered = [task for task in tasks if str(task.get("id")) != str(task_id)]
    if len(filtered) == len(tasks):
        return False
    save_tasks(filtered)
    return True
