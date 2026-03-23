from __future__ import annotations

from pathlib import Path
import sys

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from graph.graph_updates import sync_user_inventory  # noqa: E402
from memory.json_memory import load_groceries  # noqa: E402


def main() -> None:
    if load_dotenv is not None:
        load_dotenv(BASE_DIR / ".env")

    groceries = load_groceries()
    linked = sync_user_inventory(groceries)
    print(
        f"Groceries synced to Neo4j. "
        f"Source rows: {len(groceries)} | Active HAS_INGREDIENT links: {linked}"
    )


if __name__ == "__main__":
    main()
