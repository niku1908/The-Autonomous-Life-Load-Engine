
from __future__ import annotations

from pathlib import Path

from agent import LifeAssistantAgent

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]


def main() -> None:
    if load_dotenv is not None:
        load_dotenv(Path(__file__).resolve().parent / ".env")

    agent = LifeAssistantAgent()

    print("Life Assistant CLI")
    print("Type 'exit' to quit.")
    print("Quick commands:")
    print("- add task <title>")
    print("- complete task <task_id>")
    print("- set grocery <item>:<quantity>")
    print("- log meal <meal_name>")
    print("- find recipe <query>")
    print("- plan day")

    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        if not user_input:
            continue

        response = agent.respond(user_input)
        print(f"Assistant> {response}")


if __name__ == "__main__":
    main()
