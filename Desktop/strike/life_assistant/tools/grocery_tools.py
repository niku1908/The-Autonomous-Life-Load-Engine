
from __future__ import annotations

from typing import Any

from graph.graph_updates import sync_user_inventory
from memory.json_memory import (
    load_groceries,
    normalize_grocery_item,
    save_groceries,
    update_grocery,
)


def list_groceries() -> list[dict[str, Any]]:
    return load_groceries()


def set_grocery(item: str, quantity: float | int) -> list[dict[str, Any]]:
    normalized_item = normalize_grocery_item(item)
    if not normalized_item:
        raise ValueError("Grocery item name is required.")
    groceries = update_grocery(normalized_item, quantity)
    try:
        sync_user_inventory(groceries)
    except Exception:
        pass
    return groceries


def update_inventory(updates: list[dict[str, Any]] | dict[str, Any]) -> dict[str, Any]:
    normalized_updates = []
    if isinstance(updates, dict):
        normalized_updates = [updates]
    elif isinstance(updates, list):
        normalized_updates = [row for row in updates if isinstance(row, dict)]

    applied = []
    errors = []
    
    # Load current groceries once
    current_groceries = load_groceries()
    
    for row in normalized_updates:
        item = normalize_grocery_item(row.get("item", ""))
        if not item:
            continue
        try:
            quantity = float(row.get("quantity", 0))
            normalized_qty = int(quantity) if quantity.is_integer() else quantity
            
            # Update local list instead of calling set_grocery (IO) every time
            found = False
            for entry in current_groceries:
                if str(entry.get("item", "")).lower() == item:
                    entry["quantity"] = normalized_qty
                    found = True
                    break
            if not found:
                current_groceries.append({"item": item, "quantity": normalized_qty})
                
            applied.append({"item": item, "quantity": normalized_qty})
        except (TypeError, ValueError):
            errors.append(f"Invalid quantity for {item}")

    # Save once
    save_groceries(current_groceries)
    
    # Sync Graph once
    try:
        sync_user_inventory(current_groceries)
    except Exception as e:
        print(f"Graph Sync Error: {e}")

    return {
        "updated": applied, 
        "errors": errors, 
        "groceries": current_groceries
    }

def check_groceries() -> dict[str, Any]:
    groceries = list_groceries()
    # Items with 0 are 'out', items with 1 are 'low'
    out_of_stock = [row for row in groceries if float(row.get("quantity", 0)) <= 0]
    low_stock = [row for row in groceries if 0 < float(row.get("quantity", 0)) <= 1]
    
    return {
        "groceries": groceries, 
        "low_stock": low_stock,
        "out_of_stock": out_of_stock
    }


def bulk_set_groceries(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groceries = load_groceries()
    index_by_item = {normalize_grocery_item(entry.get("item", "")): entry for entry in groceries}

    for payload in items:
        item_name = normalize_grocery_item(payload.get("item", ""))
        if not item_name:
            continue
        quantity = payload.get("quantity", 1)
        key = item_name
        if key in index_by_item:
            index_by_item[key]["quantity"] = quantity
        else:
            entry = {"item": item_name, "quantity": quantity}
            groceries.append(entry)
            index_by_item[key] = entry

    save_groceries(groceries)
    try:
        sync_user_inventory(groceries)
    except Exception:
        pass
    return groceries


def remove_grocery(item: str) -> bool:
    item_name = normalize_grocery_item(item)
    if not item_name:
        return False

    groceries = load_groceries()
    filtered = [
        entry for entry in groceries if normalize_grocery_item(entry.get("item", "")) != item_name
    ]
    if len(filtered) == len(groceries):
        return False

    save_groceries(filtered)
    try:
        sync_user_inventory(filtered)
    except Exception:
        pass
    return True
