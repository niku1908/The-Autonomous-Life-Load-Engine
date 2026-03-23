from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import json
from pathlib import Path
import re
from typing import Any

from llm_client import call_grok
from rag.hybrid_retrieval import find_recipe
from tools.grocery_tools import check_groceries, list_groceries, update_inventory
from tools.meal_tools import log_meal
from tools.planner_tools import general_chat_context, generate_daily_plan
from tools.task_tools import add_task, complete_task, list_tasks

SUPPORTED_INTENTS = {
    "ADD_TASK",
    "COMPLETE_TASK",
    "GET_TASKS",
    "UPDATE_GROCERY",
    "LOG_MEAL",
    "FIND_RECIPE",
    "PLAN_DAY",
    "CHECK_GROCERIES",
    "GENERAL_CHAT",
}


INTENT_TO_TOOL = {
    "ADD_TASK": "task_tools.add_task",
    "COMPLETE_TASK": "task_tools.complete_task",
    "GET_TASKS": "task_tools.list_tasks",
    "UPDATE_GROCERY": "grocery_tools.update_inventory",
    "LOG_MEAL": "meal_tools.log_meal",
    "FIND_RECIPE": "hybrid_retrieval.find_recipe",
    "PLAN_DAY": "planner_tools.generate_daily_plan",
    "CHECK_GROCERIES": "grocery_tools.check_groceries",
    "GENERAL_CHAT": "planner_tools.general_chat_context",
}


TOOL_ALIAS_MAP = {
    "add_task": "task_tools.add_task",
    "complete_task": "task_tools.complete_task",
    "list_tasks": "task_tools.list_tasks",
    "task_tools.list_tasks": "task_tools.list_tasks",
    "update_inventory": "grocery_tools.update_inventory",
    "update_grocery": "grocery_tools.update_inventory",
    "log_meal": "meal_tools.log_meal",
    "find_recipe": "hybrid_retrieval.find_recipe",
    "plan_day": "planner_tools.generate_daily_plan",
    "check_groceries": "grocery_tools.check_groceries",
    "general_chat": "planner_tools.general_chat_context",
}


TOOL_TO_INTENT = {tool: intent for intent, tool in INTENT_TO_TOOL.items()}

TOOL_DESCRIPTIONS = """
task_tools.add_task
- Description: Add a work or personal task to the system.
- Input: task name, date, start_time, end_time.
- Action: updates tasks.json and creates/updates Task node in Neo4j.

task_tools.complete_task
- Description: Mark a task completed.
- Input: task_id or exact task title.

grocery_tools.update_inventory
- Description: Update grocery quantities.
- Input: updates [{item, quantity}] (supports set/update/add/reduce patterns).
- Action: updates groceries.json and syncs inventory graph.

meal_tools.log_meal
- Description: Record that the user cooked a meal.
- Input: meal name, optional date.
- Action: updates meals.json and graph COOKED relationship.

hybrid_retrieval.find_recipe
- Description: Suggest recipes using hybrid retrieval.
- Input: query, optional top_k.
- Action: vector search + ingredient matching.

planner_tools.generate_daily_plan
- Description: Generate tomorrow meal plan based on tasks, groceries, and meal history.
- Input: optional date.

grocery_tools.check_groceries
- Description: Show grocery inventory and low-stock items.

planner_tools.general_chat_context
- Description: Lightweight context for out-of-scope chat.
""".strip()


def _load_text_file(filename: str, fallback: str) -> str:
    path = Path(__file__).resolve().parent / filename
    if not path.exists():
        return fallback
    return path.read_text(encoding="utf-8-sig").strip()


SYSTEM_PROMPT = _load_text_file(
    "system_prompt.txt",
    "You are Life Assistant. Keep responses concise and grounded in tool results.",
)
_HISTORY_FILE = Path(__file__).resolve().parent / "data" / "conversation_history.json"


@dataclass
class IntentDecision:
    intent: str
    parameters: dict[str, Any]
    raw_text: str


@dataclass
class AgentPlan:
    intent: str
    tools: list[str]
    constraints: dict[str, Any]
    raw_text: str


def _to_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=True)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
        return payload if isinstance(payload, dict) else None
    except json.JSONDecodeError:
        return None


def _normalize_item_name(item: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\s_-]", " ", item or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _to_numeric(value: Any) -> float | int | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if numeric.is_integer():
        return int(numeric)
    return numeric


def _looks_like_task_id(value: Any) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    # UUID-style ids (with/without hyphens) or pure numeric ids.
    if re.fullmatch(r"[0-9a-fA-F]{32}", text):
        return True
    if re.fullmatch(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
        text,
    ):
        return True
    if re.fullmatch(r"\d+", text):
        return True
    return False


def _normalize_relative_date(value: Any) -> str | None:
    text = _normalized_date_text(value)
    if not text:
        return None
    if re.match(r"^\d{4}-\d{2}-\d{2}$", text):
        return text
    today = date.today()
    if text in {"today", "tonight"}:
        return today.isoformat()
    if text == "yesterday":
        return (today - timedelta(days=1)).isoformat()
    if text == "tomorrow":
        return (today + timedelta(days=1)).isoformat()
    return None


def _normalized_date_text(value: Any) -> str:
    return str(value or "").strip().lower()


def _extract_explicit_day_reference(query: str) -> str | None:
    text = str(query or "").strip().lower()
    if not text:
        return None
    if "tomorrow" in text:
        return "tomorrow"
    if "today" in text or "for now" in text:
        return "today"
    if "yesterday" in text:
        return "yesterday"
    date_match = re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
    if date_match:
        return date_match.group(0)
    return None


def _read_history_file() -> list[dict[str, str]]:
    if not _HISTORY_FILE.exists():
        return []
    try:
        payload = json.loads(_HISTORY_FILE.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, list):
            return []
        output: list[dict[str, str]] = []
        for row in payload:
            if not isinstance(row, dict):
                continue
            role = str(row.get("role", "")).strip()
            content = str(row.get("content", "")).strip()
            if role and content:
                output.append({"role": role, "content": content})
        return output
    except (json.JSONDecodeError, OSError):
        return []


def _write_history_file(history: list[dict[str, str]]) -> None:
    _HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    _HISTORY_FILE.write_text(_to_json(history), encoding="utf-8")


class LifeAssistantAgent:
    def __init__(self) -> None:
        self.history: list[dict[str, str]] = _read_history_file()
        self.max_history = 40

    def _log(self, event: str, detail: Any | None = None) -> None:
        if detail is None:
            print(f"[Agent] {event}")
            return
        print(f"[Agent] {event}: {detail}")

    def _add_history(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history :]
        try:
            _write_history_file(self.history)
        except OSError:
            pass

    def _history_snippet(self, limit: int = 10) -> list[dict[str, str]]:
        return self.history[-limit:]

    def _split_compound_query(self, query: str) -> list[str]:
        text = str(query or "").strip()
        if not text:
            return []
        parts = re.split(
            r"\b(?:and then|then|after that)\b",
            text,
            maxsplit=3,
            flags=re.IGNORECASE,
        )
        cleaned = [
            re.sub(r"^[,\s]+|[,\s]+$", "", part or "").strip()
            for part in parts
            if str(part or "").strip()
        ]
        return cleaned or [text]

    def _run_single_query(self, query: str) -> str:
        self._log("Planning phase started")
        plan = self._plan_query(query)
        self._log("Intent detected", plan.intent)
        self._log("Tools selected", ", ".join(plan.tools))

        self._log("Execution phase started")
        execution = self._execute_plan(plan, query)
        self._log("Tool executed", ", ".join(execution.get("executed_tools", [])))

        context = self._build_context(query, plan, execution)
        self._log("Context returned")

        self._log("Reflection phase started")
        response = self._reflect_response(context)
        self._log("Response generated")
        return response

    def respond(self, prompt: str) -> str:
        query = str(prompt or "").strip()
        if not query:
            return "Please enter a request."

        self._add_history("user", query)
        segments = self._split_compound_query(query)
        if len(segments) == 1:
            response = self._run_single_query(query)
            self._add_history("assistant", response)
            return response

        responses: list[str] = []
        for index, segment in enumerate(segments, start=1):
            self._log("Compound step", f"{index}/{len(segments)} -> {segment}")
            segment_response = self._run_single_query(segment)
            if str(segment_response or "").strip():
                responses.append(segment_response.strip())

        response = "\n".join(responses).strip() or "Done."
        self._add_history("assistant", response)
        return response

    def _tool_name_for_intent(self, intent: str) -> str:
        return INTENT_TO_TOOL.get(intent, "unknown")

    def _normalize_tool_name(self, tool_name: Any) -> str | None:
        key = str(tool_name or "").strip().lower()
        if not key:
            return None
        return TOOL_ALIAS_MAP.get(key)

    def _normalized_tools(self, raw_tools: Any, intent: str) -> list[str]:
        normalized: list[str] = []
        if isinstance(raw_tools, list):
            for row in raw_tools:
                tool_name = self._normalize_tool_name(row)
                if tool_name and tool_name not in normalized:
                    normalized.append(tool_name)
        if not normalized:
            default_tool = INTENT_TO_TOOL.get(intent)
            if default_tool:
                normalized.append(default_tool)
        return normalized

    def _plan_query(self, query: str) -> AgentPlan:
        plan_prompt = (
            "You are the Planning phase of a Plan -> Execute -> Reflect agent.\n"
            "Pick intent, tools, and constraints for execution.\n"
            "Return strict JSON only.\n\n"
            f"Supported intents: {', '.join(sorted(SUPPORTED_INTENTS))}\n\n"
            "Available tools and behaviors:\n"
            f"{TOOL_DESCRIPTIONS}\n\n"
            "Output schema:\n"
            "{\n"
            '  "intent": "ADD_TASK|COMPLETE_TASK|UPDATE_GROCERY|LOG_MEAL|FIND_RECIPE|PLAN_DAY|CHECK_GROCERIES|GENERAL_CHAT",\n'
            '  "tools": ["tool_name"],\n'
            '  "constraints": {}\n'
            "}\n\n"
            "Planning rules:\n"
            "- Always return at least one tool.\n"
            "- Use tool names from the provided list.\n"
            "- For UPDATE_GROCERY include constraints.updates as list of {item, quantity} when possible.\n"
            "- For LOG_MEAL include meal and optional date.\n"
            "- For FIND_RECIPE include query and optional top_k.\n"
            "- For PLAN_DAY include optional date.\n"
            "- If out of scope, use GENERAL_CHAT with planner_tools.general_chat_context.\n\n"
            f"Recent history:\n{_to_json(self._history_snippet(limit=5))}\n\n"
            f"User query:\n{query}"
        )

        raw = ""
        try:
            raw = call_grok(
                plan_prompt,
                temperature=0.0,
                max_tokens=380,
                system_prompt=SYSTEM_PROMPT,
            )
            payload = _extract_json_object(raw) or {}
            intent = str(payload.get("intent", "")).strip().upper()
            constraints = payload.get("constraints", {})
            if not isinstance(constraints, dict):
                constraints = {}

            if intent not in SUPPORTED_INTENTS:
                intent = "GENERAL_CHAT"
            tools = self._normalized_tools(payload.get("tools", []), intent)
            if not tools:
                tools = [INTENT_TO_TOOL["GENERAL_CHAT"]]
                intent = "GENERAL_CHAT"

            return AgentPlan(
                intent=intent,
                tools=tools,
                constraints=constraints,
                raw_text=raw,
            )
        except Exception as exc:
            raw = f"{raw}\n[plan_error]{exc}".strip()
            fallback_plan = self._heuristic_plan(query)
            fallback_plan.raw_text = f"{raw}\n{fallback_plan.raw_text}".strip()
            return fallback_plan

    def _heuristic_plan(self, query: str) -> AgentPlan:
        text = str(query or "").strip()
        lowered = text.lower()

        regex_decision = self._parse_grocery_command_regex(text)
        if regex_decision is not None:
            return AgentPlan(
                intent="UPDATE_GROCERY",
                tools=[INTENT_TO_TOOL["UPDATE_GROCERY"]],
                constraints=regex_decision.parameters,
                raw_text="[heuristic:update_grocery]",
            )

        if lowered.startswith("add task"):
            return AgentPlan(
                intent="ADD_TASK",
                tools=[INTENT_TO_TOOL["ADD_TASK"]],
                constraints={"task": text.replace("add task", "", 1).strip()},
                raw_text="[heuristic:add_task]",
            )
        if lowered.startswith("complete task"):
            return AgentPlan(
                intent="COMPLETE_TASK",
                tools=[INTENT_TO_TOOL["COMPLETE_TASK"]],
                constraints={"task_id": text.replace("complete task", "", 1).strip()},
                raw_text="[heuristic:complete_task]",
            )
        if lowered.startswith("complete ") or (
            "complete" in lowered and "task" in lowered
        ):
            normalized_title = re.sub(
                r"^\s*complete\s+",
                "",
                text,
                flags=re.IGNORECASE,
            ).strip()
            return AgentPlan(
                intent="COMPLETE_TASK",
                tools=[INTENT_TO_TOOL["COMPLETE_TASK"]],
                constraints={"task": normalized_title},
                raw_text="[heuristic:complete_task_natural]",
            )
        if lowered.startswith("log meal"):
            return AgentPlan(
                intent="LOG_MEAL",
                tools=[INTENT_TO_TOOL["LOG_MEAL"]],
                constraints={"meal": text.replace("log meal", "", 1).strip()},
                raw_text="[heuristic:log_meal]",
            )
        if "recipe" in lowered or lowered.startswith("find ") or "cook" in lowered:
            return AgentPlan(
                intent="FIND_RECIPE",
                tools=[INTENT_TO_TOOL["FIND_RECIPE"]],
                constraints={"query": text, "top_k": 3},
                raw_text="[heuristic:find_recipe]",
            )
        if "plan" in lowered and ("day" in lowered or "tomorrow" in lowered or "meal" in lowered):
            date_hint = _extract_explicit_day_reference(text)
            constraints: dict[str, Any] = {}
            if date_hint:
                constraints["date"] = date_hint
            return AgentPlan(
                intent="PLAN_DAY",
                tools=[INTENT_TO_TOOL["PLAN_DAY"]],
                constraints=constraints,
                raw_text="[heuristic:plan_day]",
            )
        if "grocery" in lowered or "groceries" in lowered or "inventory" in lowered:
            return AgentPlan(
                intent="CHECK_GROCERIES",
                tools=[INTENT_TO_TOOL["CHECK_GROCERIES"]],
                constraints={},
                raw_text="[heuristic:check_groceries]",
            )

        return AgentPlan(
            intent="GENERAL_CHAT",
            tools=[INTENT_TO_TOOL["GENERAL_CHAT"]],
            constraints={"message": text},
            raw_text="[heuristic:general_chat]",
        )

    def _constraints_for_tool(
        self,
        constraints: dict[str, Any],
        tool_name: str,
    ) -> dict[str, Any]:
        if not isinstance(constraints, dict):
            return {}

        short_name = tool_name.split(".")[-1]
        for key in (tool_name, short_name):
            value = constraints.get(key)
            if isinstance(value, dict):
                return value
            if short_name == "update_inventory" and isinstance(value, list):
                return {"updates": value}

        if short_name == "update_inventory":
            updates = constraints.get("updates")
            if isinstance(updates, list):
                return {"updates": updates}
            if isinstance(updates, dict):
                return {"updates": [updates]}
        return constraints

    def _execute_plan(self, plan: AgentPlan, query: str) -> dict[str, Any]:
        tool_outputs: dict[str, Any] = {}
        executed_tools: list[str] = []
        for tool_name in plan.tools:
            intent = TOOL_TO_INTENT.get(tool_name, plan.intent)
            tool_params = self._constraints_for_tool(plan.constraints, tool_name)

            # Keep regex parsing as a high-confidence override for grocery updates.
            if intent == "UPDATE_GROCERY":
                regex_decision = self._parse_grocery_command_regex(query)
                if regex_decision is not None:
                    decision = regex_decision
                else:
                    decision = IntentDecision(intent=intent, parameters=tool_params, raw_text=plan.raw_text)
            else:
                decision = IntentDecision(intent=intent, parameters=tool_params, raw_text=plan.raw_text)

            output = self._execute_tool(decision, query)
            tool_outputs[tool_name] = output
            executed_tools.append(tool_name)

        primary_tool = INTENT_TO_TOOL.get(plan.intent, executed_tools[0] if executed_tools else "")
        primary_result = tool_outputs.get(primary_tool, {})
        if not primary_result and executed_tools:
            primary_result = tool_outputs.get(executed_tools[0], {})

        return {
            "intent": plan.intent,
            "tool_outputs": tool_outputs,
            "executed_tools": executed_tools,
            "primary_tool": primary_tool,
            "primary_tool_result": primary_result,
        }

    def _current_grocery_quantity(self, item: str) -> float:
        item_name = _normalize_item_name(item)
        if not item_name:
            return 0.0
        for row in list_groceries():
            row_item = _normalize_item_name(str(row.get("item", "")))
            if row_item != item_name:
                continue
            try:
                return float(row.get("quantity", 0))
            except (TypeError, ValueError):
                return 0.0
        return 0.0

    def _parse_grocery_command_regex(self, query: str) -> IntentDecision | None:
        """
        Regex-first parser for high-confidence grocery update commands.
        Runs before LLM classification to avoid misclassification.
        Supported:
        - set grocery milk:2
        - update grocery milk to 2
        - add 2 milk
        - reduce pasta by 1
        """
        text = str(query or "").strip()
        if not text:
            return None
        actionable_text = re.split(
            r"\b(?:and then|then|after that)\b",
            text,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" ,.")

        # set grocery pasta:0 and milk:0
        bulk_match = re.match(
            r"^\s*set\s+grocery\s+(.+?)\s*$",
            actionable_text,
            flags=re.IGNORECASE,
        )
        if bulk_match:
            body = bulk_match.group(1)
            updates: list[dict[str, Any]] = []
            for item_raw, qty_raw in re.findall(
                r"([a-zA-Z][a-zA-Z0-9\s_-]*?)\s*:\s*([0-9]+(?:\.[0-9]+)?)\b",
                body,
                flags=re.IGNORECASE,
            ):
                cleaned_item = re.sub(
                    r"^(?:and|,)\s+",
                    "",
                    str(item_raw or "").strip(),
                    flags=re.IGNORECASE,
                )
                item = _normalize_item_name(cleaned_item)
                qty = _to_numeric(qty_raw)
                if item and qty is not None:
                    updates.append({"item": item, "quantity": qty})
            if updates:
                return IntentDecision(
                    intent="UPDATE_GROCERY",
                    parameters={"updates": updates},
                    raw_text="[regex:set_grocery_bulk]",
                )

        # set grocery milk:2
        match = re.match(
            r"^\s*set\s+grocery\s+(.+?)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
            actionable_text,
            flags=re.IGNORECASE,
        )
        if match:
            item = _normalize_item_name(match.group(1))
            qty = _to_numeric(match.group(2))
            if item and qty is not None:
                return IntentDecision(
                    intent="UPDATE_GROCERY",
                    parameters={"updates": [{"item": item, "quantity": qty}]},
                    raw_text="[regex:set_grocery]",
                )

        # update grocery milk to 2
        match = re.match(
            r"^\s*update\s+grocery\s+(.+?)\s+to\s+([0-9]+(?:\.[0-9]+)?)\s*$",
            actionable_text,
            flags=re.IGNORECASE,
        )
        if match:
            item = _normalize_item_name(match.group(1))
            qty = _to_numeric(match.group(2))
            if item and qty is not None:
                return IntentDecision(
                    intent="UPDATE_GROCERY",
                    parameters={"updates": [{"item": item, "quantity": qty}]},
                    raw_text="[regex:update_grocery]",
                )

        # add 2 milk
        match = re.match(
            r"^\s*add\s+([0-9]+(?:\.[0-9]+)?)\s+(.+?)\s*$",
            actionable_text,
            flags=re.IGNORECASE,
        )
        if match:
            qty = _to_numeric(match.group(1))
            item = _normalize_item_name(match.group(2))
            if item and qty is not None:
                return IntentDecision(
                    intent="UPDATE_GROCERY",
                    parameters={"updates": [{"item": item, "quantity": qty}]},
                    raw_text="[regex:add_quantity_item]",
                )

        # reduce pasta by 1
        match = re.match(
            r"^\s*reduce\s+(.+?)\s+by\s+([0-9]+(?:\.[0-9]+)?)\s*$",
            actionable_text,
            flags=re.IGNORECASE,
        )
        if match:
            item = _normalize_item_name(match.group(1))
            decrement = _to_numeric(match.group(2))
            if item and decrement is not None:
                current = self._current_grocery_quantity(item)
                new_quantity = max(0.0, current - float(decrement))
                normalized_new_quantity: float | int
                if float(new_quantity).is_integer():
                    normalized_new_quantity = int(new_quantity)
                else:
                    normalized_new_quantity = new_quantity
                return IntentDecision(
                    intent="UPDATE_GROCERY",
                    parameters={"updates": [{"item": item, "quantity": normalized_new_quantity}]},
                    raw_text="[regex:reduce_item]",
                )

        return None

    def _classify_intent(self, query: str) -> IntentDecision:
        prompt = (
            "Classify user query into exactly one supported intent and extract parameters.\n"
            "Return strict JSON only.\n\n"
            f"Supported intents: {', '.join(sorted(SUPPORTED_INTENTS))}\n"
            f"Tool mapping:\n{TOOL_DESCRIPTIONS}\n\n"
            f"Recent history:\n{_to_json(self._history_snippet())}\n\n"
            "JSON schema:\n"
            "{\n"
            '  "intent": "ADD_TASK|COMPLETE_TASK|UPDATE_GROCERY|LOG_MEAL|FIND_RECIPE|PLAN_DAY|CHECK_GROCERIES|GENERAL_CHAT",\n'
            '  "parameters": {}\n'
            "}\n\n"
            "Parameter hints:\n"
            "- ADD_TASK: task/title, date, start_time, end_time, priority, description\n"
            "- COMPLETE_TASK: task_id (or title)\n"
            "- UPDATE_GROCERY: updates [{item, quantity}]\n"
            "- LOG_MEAL: meal/name, date\n"
            "- FIND_RECIPE: query, top_k (final results count, default 3)\n"
            "- PLAN_DAY: date, recipe_query, recipe_limit\n"
            "- CHECK_GROCERIES: no parameters needed\n"
            "- GENERAL_CHAT: optional message\n\n"
            "Examples:\n"
            "Input: I cooked pasta today\n"
            'Output: {"intent":"LOG_MEAL","parameters":{"meal":"pasta","date":"today"}}\n\n'
            f"User query:\n{query}"
        )

        raw = ""
        try:
            raw = call_grok(
                prompt,
                temperature=0.0,
                max_tokens=320,
                system_prompt=SYSTEM_PROMPT,
            )
            payload = _extract_json_object(raw) or {}
            intent = str(payload.get("intent", "")).strip().upper()
            parameters = payload.get("parameters", {})
            if intent in SUPPORTED_INTENTS and isinstance(parameters, dict):
                if intent != "LOG_MEAL":
                    inferred = self._infer_log_meal_signal(query)
                    if inferred.get("is_log_meal") and inferred.get("meal"):
                        return IntentDecision(
                            intent="LOG_MEAL",
                            parameters={
                                "meal": inferred.get("meal"),
                                "date": inferred.get("date"),
                            },
                            raw_text=f"{raw}\n[override_to_log_meal]",
                        )
                return IntentDecision(intent=intent, parameters=parameters, raw_text=raw)
        except Exception as exc:
            raw = f"{raw}\n[intent_error]{exc}".strip()

        inferred = self._infer_log_meal_signal(query)
        if inferred.get("is_log_meal") and inferred.get("meal"):
            return IntentDecision(
                intent="LOG_MEAL",
                parameters={
                    "meal": inferred.get("meal"),
                    "date": inferred.get("date"),
                },
                raw_text=f"{raw}\n[fallback_to_log_meal]",
            )

        return IntentDecision(
            intent="GENERAL_CHAT",
            parameters={"message": query},
            raw_text=raw,
        )

    def _get_load_explanation(self, score: float) -> str:
        """Helper to explain the metric to the user."""
        if score > 7: 
            return "High: You're juggling a lot. I suggest sticking to quick, low-effort meals."
        if score > 4: 
            return "Moderate: A typical busy workday. Balanced meals are a good choice."
        return "Low: You have space to breathe! Perfect time to try a new recipe."

    def _infer_log_meal_signal(self, query: str) -> dict[str, Any]:
        prompt = (
            "Determine if the user message indicates they cooked/prepared a meal and wants it logged.\n"
            "Return strict JSON only with schema:\n"
            '{"is_log_meal": true, "meal": "pasta", "date": "YYYY-MM-DD or today or yesterday or tomorrow or empty"}\n'
            "Rules:\n"
            "- If this is not a meal logging statement, return is_log_meal=false and meal=\"\".\n"
            "- Extract only the meal name (no extra words).\n"
            "- Keep date empty if unavailable.\n\n"
            f"Message:\n{query}"
        )
        try:
            raw = call_grok(
                prompt,
                temperature=0.0,
                max_tokens=180,
                system_prompt=SYSTEM_PROMPT,
            )
            payload = _extract_json_object(raw) or {}
            is_log_meal = bool(payload.get("is_log_meal", False))
            meal = _normalize_item_name(str(payload.get("meal", "")))
            resolved_date = _normalize_relative_date(payload.get("date"))
            return {
                "is_log_meal": is_log_meal,
                "meal": meal,
                "date": resolved_date,
            }
        except Exception:
            return {"is_log_meal": False, "meal": "", "date": None}

    def _extract_grocery_updates_with_llm(self, query: str) -> list[dict[str, Any]]:
        extract_prompt = (
            "Extract grocery updates from user text.\n"
            "Return strict JSON only in this shape:\n"
            '{"updates":[{"item":"milk","quantity":2}]}\n'
            "If none found, return {\"updates\":[]}.\n\n"
            "Input:\n"
            f"{query}"
        )
        try:
            raw = call_grok(
                extract_prompt,
                temperature=0.0,
                max_tokens=180,
                system_prompt=SYSTEM_PROMPT,
            )
            payload = _extract_json_object(raw) or {}
            rows = payload.get("updates", [])
            if not isinstance(rows, list):
                return []
            normalized: list[dict[str, Any]] = []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                item = _normalize_item_name(str(row.get("item", "")))
                if not item:
                    continue
                try:
                    quantity_float = float(row.get("quantity"))
                except (TypeError, ValueError):
                    continue
                quantity: float | int = int(quantity_float) if quantity_float.is_integer() else quantity_float
                normalized.append({"item": item, "quantity": quantity})
            return normalized
        except Exception:
            return []

    def _title_tokens(self, value: str) -> set[str]:
        stopwords = {
            "the",
            "task",
            "tasks",
            "complete",
            "completed",
            "added",
            "earlier",
            "previous",
            "before",
            "my",
            "your",
            "please",
            "from",
            "that",
            "this",
        }
        tokens = re.findall(r"[a-z0-9]+", str(value or "").lower())
        return {token for token in tokens if len(token) > 2 and token not in stopwords}

    def _task_exists_by_id(self, task_id: str, *, status: str | None = None) -> bool:
        if not task_id:
            return False
        rows = list_tasks(status=status) if status else list_tasks()
        for row in rows:
            if str(row.get("id", "")).strip() == str(task_id).strip():
                return True
        return False

    def _task_by_id(self, task_id: str, *, status: str | None = None) -> dict[str, Any] | None:
        if not task_id:
            return None
        rows = list_tasks(status=status) if status else list_tasks()
        for row in rows:
            if str(row.get("id", "")).strip() == str(task_id).strip():
                return row
        return None

    def _find_task_id_from_title(
        self,
        title: str,
        query: str = "",
        *,
        status: str | None = "pending",
    ) -> str | None:
        target = str(title or "").strip().lower()
        tasks = list_tasks(status=status) if status else list_tasks()
        if not tasks:
            return None

        if target:
            for task in reversed(tasks):
                task_title = str(task.get("title") or task.get("task") or "").strip().lower()
                if task_title == target:
                    return str(task.get("id", ""))
            substring_matches = []
            for task in reversed(tasks):
                task_title = str(task.get("title") or task.get("task") or "").strip().lower()
                if target in task_title or task_title in target:
                    substring_matches.append(str(task.get("id", "")))
            if len(substring_matches) == 1:
                return substring_matches[0]

        search_tokens = self._title_tokens(f"{title} {query}".strip())
        best_task_id = ""
        best_overlap = 0.0
        if search_tokens:
            for task in reversed(tasks):
                task_title = str(task.get("title") or task.get("task") or "").strip().lower()
                task_tokens = self._title_tokens(task_title)
                if not task_tokens:
                    continue
                overlap = len(search_tokens & task_tokens) / max(1, len(search_tokens))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_task_id = str(task.get("id", ""))
            if best_task_id and best_overlap >= 0.4:
                return best_task_id

        if len(tasks) == 1:
            return str(tasks[0].get("id", ""))

        if search_tokens:
            token_hits: list[str] = []
            for task in reversed(tasks):
                task_title = str(task.get("title") or task.get("task") or "").strip().lower()
                if any(token in task_title for token in search_tokens):
                    token_hits.append(str(task.get("id", "")))
            if len(token_hits) == 1:
                return token_hits[0]

        return None

    def _execute_tool(self, decision: IntentDecision, query: str) -> dict[str, Any]:
        params = decision.parameters
        try:
            if decision.intent == "GET_TASKS":
                tasks = list_tasks()
                if not tasks:
                    return {"tasks": []}
                return {"tasks": tasks}
            if decision.intent == "ADD_TASK":
    # Ensure we check ALL possible keys the LLM might send
                title = str(params.get("task") or params.get("title") or params.get("task_name") or "").strip()
                if not title:
                    return {"error": "Missing task title."}
                # Pass 'task' specifically to create_task
                task = add_task({
                    "task": title, 
                    "date": params.get("date"),
                    "start_time": params.get("start_time"),
                    "end_time": params.get("end_time"),
                    "priority": params.get("priority", "medium")
                })
                return {"task": task}

            if decision.intent == "COMPLETE_TASK":
                raw_task_id = str(params.get("task_id") or "").strip()
                title = str(params.get("title") or params.get("task") or "").strip()

                task_id = ""
                if raw_task_id:
                    if self._task_exists_by_id(raw_task_id, status="pending"):
                        task_id = raw_task_id
                    elif not _looks_like_task_id(raw_task_id):
                        merged_title = f"{title} {raw_task_id}".strip()
                        task_id = self._find_task_id_from_title(merged_title, query=query) or ""
                    elif self._task_exists_by_id(raw_task_id):
                        # Existing id but not pending (still attempt completion path).
                        task_id = raw_task_id

                if not task_id:
                    task_id = self._find_task_id_from_title(title, query=query) or ""
                if not task_id:
                    completed_match_id = self._find_task_id_from_title(
                        title,
                        query=query,
                        status="completed",
                    )
                    if completed_match_id:
                        already_completed = self._task_by_id(completed_match_id, status="completed")
                        completed_title = str(
                            (already_completed or {}).get("title")
                            or (already_completed or {}).get("task")
                            or "Task"
                        ).strip()
                        return {"error": f"Task is already completed: {completed_title}."}
                    pending_count = len(list_tasks(status="pending"))
                    if pending_count == 0:
                        return {"error": "No pending tasks to complete."}
                    return {
                        "error": "Could not identify the task to complete. Please provide task ID or exact title."
                    }
                completed = complete_task(task_id)
                if completed is None:
                    return {"error": f"Task not found: {task_id}"}
                return {"task": completed}

            if decision.intent == "UPDATE_GROCERY":
                updates = params.get("updates", [])
                if isinstance(updates, dict):
                    updates = [updates]
                if not isinstance(updates, list) or not updates:
                    if not updates:
                        return {
                            "error": "Invalid grocery format. Use: update grocery milk to 2"
                        }
                else:
                    normalized: list[dict[str, Any]] = []
                    for row in updates:
                        if not isinstance(row, dict):
                            continue
                        item = _normalize_item_name(str(row.get("item", "")))
                        if not item:
                            continue
                        try:
                            qty_float = float(row.get("quantity"))
                        except (TypeError, ValueError):
                            continue
                        quantity: float | int = int(qty_float) if qty_float.is_integer() else qty_float
                        normalized.append({"item": item, "quantity": quantity})
                    updates = normalized
                if not updates:
                    return {"error": "No valid grocery updates found."}
                return update_inventory(updates)

            if decision.intent == "LOG_MEAL":
                meal_name = _normalize_item_name(str(params.get("meal") or params.get("name") or ""))

                if not meal_name or len(meal_name) < 3:
                    return {"error": "Invalid meal name."}
                meal_date = _normalize_relative_date(params.get("date"))
                if not meal_name:
                    inferred = self._infer_log_meal_signal(query)
                    meal_name = str(inferred.get("meal") or "").strip()
                    if not meal_date:
                        meal_date = _normalize_relative_date(inferred.get("date"))
                if not meal_name:
                    return {"error": "Missing meal name. Please tell me which meal you cooked."}
                meal = log_meal(
                    {
                        "meal": meal_name,
                        "date": meal_date,
                        "ingredients": params.get("ingredients", []),
                        "cooking_time": params.get("cooking_time"),
                        "meal_type": params.get("meal_type"),
                        "diet": params.get("diet"),
                    }
                )
                return {"meal": meal}

            if decision.intent == "FIND_RECIPE":
                recipe_query = str(params.get("query") or query).strip()
                top_k = max(1, min(_safe_int(params.get("top_k"), 3), 10))
                recipes = find_recipe(recipe_query, top_k=top_k)
                
                # NEW: If no recipes found with strict matching, 
                # the find_recipe function should be called with a "relaxed" flag 
                # (we will fix this in hybrid_retrieval.py next)
                
                recipes_metadata = []
                for row in recipes[:3]:
                    # Ensure row is a dict to avoid errors
                    if not isinstance(row, dict): continue
                    
                    recipe = row.get("recipe", {})
                    # Use .get(..., []) to prevent crashes if key is missing
                    matching = row.get("matching_ingredients") or row.get("matched_ingredients") or []
                    missing = row.get("missing_ingredients") or []
                    
                    recipes_metadata.append({
                        "title": recipe.get("title", "Unknown Recipe"),
                        "ingredients": recipe.get("ingredients", []),
                        "cooking_time": recipe.get("cooking_time", "20 mins"),
                        "matching_ingredients": matching,
                        "missing_ingredients": missing,
                    })
                return {
                    "query": recipe_query,
                    "recipes_metadata": recipes_metadata,
                }

            if decision.intent == "PLAN_DAY":
                recipe_limit = max(1, min(_safe_int(params.get("recipe_limit"), 3), 10))
                requested_date = params.get("date") or _extract_explicit_day_reference(query)
                plan = generate_daily_plan(
                    date=requested_date,
                    recipe_query=str(params.get("recipe_query") or "healthy quick meal"),
                    recipe_limit=recipe_limit,
                )
                return {"plan": plan}

            if decision.intent == "CHECK_GROCERIES":
                return check_groceries()

            # GENERAL_CHAT
            return {"chat_context": general_chat_context()}
        except Exception as exc:
            return {"error": str(exc)}

    def _build_context(
        self,
        query: str,
        plan: AgentPlan,
        execution: dict[str, Any],
    ) -> dict[str, Any]:
        primary_tool_result = execution.get("primary_tool_result", {})
        return {
            "query": query,
            "intent": plan.intent,
            "plan": {
                "intent": plan.intent,
                "tools": plan.tools,
                "constraints": plan.constraints,
                "raw": plan.raw_text,
            },
            "tool_outputs": execution.get("tool_outputs", {}),
            "tool_result": primary_tool_result,
            "executed_tools": execution.get("executed_tools", []),
            "history": self._history_snippet(),
        }

    def _reflect_response(self, context: dict[str, Any]) -> str:
        intent = str(context.get("intent", "")).strip().upper()
        tool_outputs = context.get("tool_outputs", {})
        tool_result = context.get("tool_result", {})
        if intent in {"COMPLETE_TASK", "PLAN_DAY"}:
            return self._sanitize_response(self._deterministic_reflection(context))
        data_required_intents = {
            "ADD_TASK",
            "COMPLETE_TASK",
            "UPDATE_GROCERY",
            "LOG_MEAL",
            "FIND_RECIPE",
            "PLAN_DAY",
            "CHECK_GROCERIES",
        }
        if intent in data_required_intents and (
            not isinstance(tool_outputs, dict) or not tool_outputs
        ):
            return "I could not fetch required data."

        # Inside _reflect_response, update the prompt:
        # Around line 560 in agent.py
        reflection_prompt = (
        "You are Life Assistant. Your ONLY goal is to summarize the Tool Outputs for the user.\n"
        "RESPONSE RULES:\n"
        "- Use the provided data to give a direct, helpful answer.\n"
        "- If a tool output contains a list (like 'tasks' or 'groceries'), summarize the items.\n"
        "- If 'mental_load' is present, report the score and the suggestion.\n"
        "- NEVER explain your internal logic or say 'I will follow the policy.'\n"
        "- If no data is found for a request, simply say 'No records found.'\n\n"
        f"User Query: {context.get('query')}\n"
        f"Tool Outputs: {_to_json(tool_outputs)}\n"
        "Final Assistant Response:"
    )
        try:
            response = call_grok(
                reflection_prompt,
                temperature=0.1,
                max_tokens=260,
                system_prompt=SYSTEM_PROMPT,
            )
            if str(response or "").strip():
                return self._sanitize_response(response)
        except Exception:
            pass

        # Fallback path still uses executed tool results.
        if isinstance(tool_result, dict) and tool_result.get("error"):
            return self._sanitize_response(f"Error: {tool_result['error']}")
        return self._sanitize_response(self._deterministic_reflection(context))

    def _deterministic_reflection(self, context: dict[str, Any]) -> str:
        intent = str(context.get("intent", "")).strip().upper()
        if intent == "UPDATE_GROCERY":
            return self._generate_update_grocery_response(context)
        if intent == "ADD_TASK":
            return self._generate_add_task_response(context)
        if intent == "COMPLETE_TASK":
            return self._generate_complete_task_response(context)
        if intent == "CHECK_GROCERIES":
            return self._generate_check_groceries_response(context)
        if intent == "LOG_MEAL":
            return self._generate_log_meal_response(context)
        if intent == "FIND_RECIPE":
            return self._generate_recipe_response(context)
        if intent == "PLAN_DAY":
            return self._generate_plan_day_response(context)

        tool_result = context.get("tool_result", {})
        chat_context = tool_result.get("chat_context", {}) if isinstance(tool_result, dict) else {}
        if isinstance(chat_context, dict):
            pending = int(chat_context.get("pending_task_count", 0) or 0)
            groceries = int(chat_context.get("grocery_count", 0) or 0)
            return f"Pending tasks: {pending}. Tracked groceries: {groceries}."
        return "Done."

    def _sanitize_response(self, text: str) -> str:
        response = str(text or "").strip()
        if not response:
            return response

        blocked_patterns = [
            r"^\s*if you need help.*$",
            r"^\s*let me know if you need.*$",
            r"^\s*feel free to ask.*$",
        ]
        kept_lines: list[str] = []
        for line in response.splitlines():
            line_text = line.strip()
            if not line_text:
                continue
            if any(re.match(pattern, line_text, flags=re.IGNORECASE) for pattern in blocked_patterns):
                continue
            kept_lines.append(line_text)

        if not kept_lines:
            return response
        return "\n".join(kept_lines).strip()

    def _generate_update_grocery_response(self, context: dict[str, Any]) -> str:
        tool_result = context.get("tool_result", {})
        if not isinstance(tool_result, dict):
            return "Grocery update failed."
        if tool_result.get("error"):
            return f"Error: {tool_result['error']}"

        updated = tool_result.get("updated", [])
        if not isinstance(updated, list) or not updated:
            return "No grocery items were updated."

        if len(updated) == 1 and isinstance(updated[0], dict):
            item = str(updated[0].get("item", "item")).strip().title()
            qty = updated[0].get("quantity", "")
            return f"{item} updated to {qty}."

        parts: list[str] = []
        for row in updated:
            if not isinstance(row, dict):
                continue
            item = str(row.get("item", "")).strip().title()
            qty = row.get("quantity", "")
            if item:
                parts.append(f"{item} to {qty}")
        if not parts:
            return "Grocery items updated."
        return f"Updated: {', '.join(parts)}."

    def _generate_add_task_response(self, context):
        result = context.get("tool_result", {})

        if result.get("error"):
            return f"Error: {result['error']}"

        task = result.get("task", {})
        if not task:
            return "Task added."

        title = task.get("title") or task.get("task")
        date = task.get("date")
        start = task.get("start_time")

        if date and start:
            return f"Task added: {title} at {start} on {date}."

        return f"Task added: {title}."

    def _generate_get_tasks_response(self, context):

        result = context.get("tool_result", {})
        tasks = result.get("tasks", [])

        if not tasks:
            return "No tasks scheduled."

        lines = ["Tasks:"]
        for t in tasks[:5]:
            title = t.get("title") or t.get("task")
            time = t.get("start_time", "")
            date = t.get("date", "")

            if time:
                lines.append(f"- {title} ({time})")
            else:
                lines.append(f"- {title}")

        return "\n".join(lines)

    def _generate_complete_task_response(self, context: dict[str, Any]) -> str:
        tool_result = context.get("tool_result", {})
        if not isinstance(tool_result, dict):
            return "Task completion failed."
        if tool_result.get("error"):
            return f"Error: {tool_result['error']}"
        task = tool_result.get("task", {})
        if not isinstance(task, dict):
            return "Task completed."
        title = str(task.get("title") or task.get("task") or "Task").strip()
        return f"Task completed: {title}."

    def _generate_check_groceries_response(self, context):

        result = context.get("tool_result", {})
        groceries = result.get("groceries", [])

        if not groceries:
            return "No groceries tracked."

        items = []
        for row in groceries:
            item = row.get("item")
            qty = row.get("quantity")
            items.append(f"{item}: {qty}")

        return "Groceries:\n" + "\n".join(items)

    def _generate_final_response(self, context: dict[str, Any]) -> str:
        intent = str(context.get("intent"))
        if intent == "GET_TASKS":
            return self._sanitize_response(self._generate_get_tasks_response(context))
        if intent == "UPDATE_GROCERY":
            return self._sanitize_response(self._generate_update_grocery_response(context))
        if intent == "ADD_TASK":
            return self._sanitize_response(self._generate_add_task_response(context))
        if intent == "COMPLETE_TASK":
            return self._sanitize_response(self._generate_complete_task_response(context))
        if intent == "CHECK_GROCERIES":
            return self._sanitize_response(self._generate_check_groceries_response(context))
        if intent == "LOG_MEAL":
            return self._sanitize_response(self._generate_log_meal_response(context))
        if intent == "FIND_RECIPE":
            return self._sanitize_response(self._generate_recipe_response(context))
        if intent == "PLAN_DAY":
            return self._sanitize_response(self._generate_plan_day_response(context))

        prompt = (
            "Generate the final assistant response.\n"
            "Rules:\n"
            "- Use ONLY the data present in tool_result.\n"
            "- Never invent facts not returned by tools.\n"
            "- If data is missing, say it is unavailable.\n"
            "- Keep response concise and helpful.\n"
            "- Use at most 2 short sentences.\n"
            "- Do not include generic closers.\n\n"
            f"Context:\n{_to_json(context)}"
        )
        try:
            response = call_grok(
                prompt,
                temperature=0,
                max_tokens=140,
                system_prompt=SYSTEM_PROMPT,
            )
            if response.strip():
                return self._sanitize_response(response)
        except Exception:
            pass

        tool_result = context.get("tool_result", {})
        if isinstance(tool_result, dict) and tool_result.get("error"):
            return self._sanitize_response(f"Error: {tool_result['error']}")
        return "Done."

    def _generate_log_meal_response(self, context: dict[str, Any]) -> str:
        tool_result = context.get("tool_result", {})
        if not isinstance(tool_result, dict):
            return "Meal logging failed."
        if tool_result.get("error"):
            return f"Error: {tool_result['error']}"
        meal_payload = tool_result.get("meal", {})
        if not isinstance(meal_payload, dict):
            return "Meal logged."
        meal_name = str(meal_payload.get("meal", "")).strip()
        meal_date = str(meal_payload.get("date", "")).strip()
        if meal_name and meal_date:
            return f"Logged meal: {meal_name} on {meal_date}."
        if meal_name:
            return f"Logged meal: {meal_name}."
        return "Meal logged."

    def _generate_recipe_response(self, context: dict[str, Any]) -> str:
        tool_result = context.get("tool_result", {})
        if not isinstance(tool_result, dict):
            return "No recipes found."
        if tool_result.get("error"):
            return f"Error: {tool_result['error']}"

        metadata = tool_result.get("recipes_metadata", [])
        if not isinstance(metadata, list) or not metadata:
            return "No recipes found."

        lines: list[str] = []
        for row in metadata[:3]:
            if not isinstance(row, dict):
                continue
            title = str(row.get("title", "")).strip() or "Unknown"
            cooking_time = str(row.get("cooking_time", "")).strip() or "N/A"
            have_raw = row.get("matching_ingredients", [])
            missing_raw = row.get("missing_ingredients", [])
            all_ingredients_raw = row.get("ingredients", [])

            have_items: list[str] = []
            if isinstance(have_raw, list):
                have_items = [str(x).strip() for x in have_raw if str(x).strip()]

            missing_items: list[str] = []
            if isinstance(missing_raw, list):
                missing_items = [str(x).strip() for x in missing_raw if str(x).strip()]

            if not missing_items and isinstance(all_ingredients_raw, list):
                all_ingredients = [str(x).strip() for x in all_ingredients_raw if str(x).strip()]
                have_set = set(item.lower() for item in have_items)
                missing_items = [item for item in all_ingredients if item.lower() not in have_set]

            lines.append(f"Recipe: {title}")
            lines.append(f"Cooking Time: {cooking_time}")
            lines.append("")
            lines.append("Ingredients you already have:")
            lines.append("")
            if have_items:
                for item in have_items:
                    lines.append(f"* {item}")
            else:
                lines.append("* None")
            lines.append("")
            lines.append("Missing ingredients:")
            lines.append("")
            if missing_items:
                for item in missing_items:
                    lines.append(f"* {item}")
            else:
                lines.append("* None")
            lines.append("")
        return "\n".join(lines) if lines else "No recipes found."

    def _generate_plan_day_response(self, context: dict[str, Any]) -> str:
        tool_result = context.get("tool_result", {})
        if not isinstance(tool_result, dict):
            return "Could not generate meal plan."
        if tool_result.get("error"):
            return f"Error: {tool_result['error']}"

        plan = tool_result.get("plan", {})
        if not isinstance(plan, dict):
            return "Could not generate meal plan."

        meal_plan = plan.get("meal_plan", {})
        if not isinstance(meal_plan, dict):
            meal_plan = {}

        breakfast = meal_plan.get("breakfast", "")
        lunch = meal_plan.get("lunch", "")
        dinner = meal_plan.get("dinner", "")
        breakfast_name = (
            str(breakfast.get("title", "")).strip()
            if isinstance(breakfast, dict)
            else str(breakfast or "").strip()
        ) or "No suitable breakfast found"
        lunch_name = (
            str(lunch.get("title", "")).strip()
            if isinstance(lunch, dict)
            else str(lunch or "").strip()
        ) or "No suitable lunch found"
        dinner_name = (
            str(dinner.get("title", "")).strip()
            if isinstance(dinner, dict)
            else str(dinner or "").strip()
        ) or "No suitable dinner found"

        mental_load = plan.get("mental_load", {})
        score = 0
        try:
            score = float(mental_load.get("score", 0))
        except (TypeError, ValueError):
            pass

        suggestion_text = str(mental_load.get("suggestion") or "").strip() or self._get_load_explanation(score)

        plan_date = str(plan.get("date") or "").strip()
        today_iso = date.today().isoformat()
        tomorrow_iso = (date.today() + timedelta(days=1)).isoformat()
        if plan_date == today_iso:
            plan_header = "Today's plan:"
        elif plan_date == tomorrow_iso:
            plan_header = "Tomorrow's plan:"
        elif plan_date:
            plan_header = f"Plan for {plan_date}:"
        else:
            plan_header = "Daily plan:"

        tasks = plan.get("tasks", [])
        if not isinstance(tasks, list):
            tasks = []

        task_lines: list[str] = []
        if tasks:
            for task in tasks[:8]:
                if not isinstance(task, dict):
                    continue
                title = str(task.get("title") or task.get("task") or "Task").strip()
                start_time = str(task.get("start_time") or "").strip()
                end_time = str(task.get("end_time") or "").strip()
                if start_time and end_time:
                    task_lines.append(f"- {start_time}-{end_time}: {title}")
                elif start_time:
                    task_lines.append(f"- {start_time}: {title}")
                else:
                    task_lines.append(f"- {title}")
        if not task_lines:
            task_lines = ["- No pending tasks."]

        low_stock_rows = plan.get("low_stock_groceries", [])
        if not isinstance(low_stock_rows, list):
            low_stock_rows = []
        low_stock_lines: list[str] = []
        for row in low_stock_rows:
            if not isinstance(row, dict):
                continue
            item = str(row.get("item", "")).strip().title()
            quantity = row.get("quantity", 0)
            if item:
                low_stock_lines.append(f"- {item} (quantity: {quantity})")
        if not low_stock_lines:
            low_stock_lines = ["- None"]

        lines = [
            plan_header,
            "**Tasks:**",
            *task_lines,
            "**Meal Plan:**",
            f"- Breakfast: {breakfast_name}",
            f"- Lunch: {lunch_name}",
            f"- Dinner: {dinner_name}",
            "**Low Stock Groceries:**",
            *low_stock_lines,
            "**Mental Load:**",
            f"- Score: {round(score, 1)}",
            f"- Suggestion: {suggestion_text}",
        ]
        return "\n".join(lines)
