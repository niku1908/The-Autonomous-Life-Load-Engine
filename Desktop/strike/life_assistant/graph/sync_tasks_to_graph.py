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

from graph.graph_updates import sync_task  # noqa: E402
from memory.json_memory import load_tasks  # noqa: E402


def main() -> None:
    if load_dotenv is not None:
        load_dotenv(BASE_DIR / ".env")

    tasks = load_tasks()
    success = 0
    failed = 0

    for task in tasks:
        try:
            if sync_task(task):
                success += 1
            else:
                failed += 1
        except Exception:
            failed += 1

    print(
        f"Tasks synced to Neo4j. Source rows: {len(tasks)} | "
        f"Synced: {success} | Failed: {failed}"
    )


if __name__ == "__main__":
    main()
