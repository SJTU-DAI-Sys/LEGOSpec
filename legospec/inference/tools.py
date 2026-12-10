"""Shared tool-call execution and budgeted conversation lifecycle.

Executors are supplied by callers; this module never implements shell or network tools.
"""

import importlib
import json


def load_tool_executor(spec):
    if spec is None:
        return None
    module, name = spec.split(":", 1)
    return getattr(importlib.import_module(module), name)


def chat_message(message):
    return {
        key: message[key]
        for key in (
            "role",
            "content",
            "reasoning_content",
            "tool_calls",
            "tool_call_id",
            "name",
        )
        if key in message and message[key] is not None
    }


def run_tool_loop(
    generate,
    messages,
    *,
    tools=None,
    executor=None,
    max_tool_rounds=8,
    max_new_tokens=1024,
    context_budget=None,
):
    """Generate assistant messages and optionally execute declared tools.

    generate(history, remaining_tokens) returns an assistant message with usage.
    The token budget covers every assistant continuation in this invocation.
    """
    history = [chat_message(message) for message in messages]
    events, rounds, remaining = [], 0, max_new_tokens
    declared = {tool["function"]["name"] for tool in tools or []}
    while True:
        limit = (
            remaining
            if context_budget is None
            else min(remaining, context_budget(history))
        )
        if limit <= 0:
            return events, "context_length"
        assistant = generate(list(history), limit)
        events.append(assistant)
        history.append(chat_message(assistant))
        calls = assistant.get("tool_calls") or []
        if assistant.get("finish_reason") == "length":
            return events, "length"
        if not calls:
            return events, "stop"
        if executor is None:
            return events, "tool_calls"
        remaining -= assistant["usage"]["completion_tokens"]
        if remaining <= 0:
            return events, "length"
        if rounds >= max_tool_rounds:
            return events, "max_tool_rounds"
        for call in calls:
            function = call["function"]
            name = function["name"]
            if name not in declared:
                raise ValueError(f"Model requested undeclared tool: {name}")
            arguments = function["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            value = executor(name, arguments)
            response = {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": name,
                "content": value
                if isinstance(value, str)
                else json.dumps(value, ensure_ascii=False),
            }
            events.append(response)
            history.append(response)
        rounds += 1
