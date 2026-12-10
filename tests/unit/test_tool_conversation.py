import copy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from legospec.inference.tools import run_tool_loop
from scripts.data import regenerate_train_data as regeneration

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            },
        },
    }
]
CALL = {
    "id": "one",
    "type": "function",
    "function": {"name": "add", "arguments": '{"a":2,"b":3}'},
}


def assistant(*, calls=None, count=3):
    return {
        "role": "assistant",
        "content": "" if calls else "5",
        "tool_calls": calls or [],
        "finish_reason": "tool_calls" if calls else "stop",
        "usage": {"completion_tokens": count},
    }


def test_tool_execution_and_shared_budget_preserve_input():
    messages = [{"role": "user", "content": "add"}]
    before = copy.deepcopy(messages)
    limits = []

    def generate(history, limit):
        limits.append(limit)
        if len(limits) == 1:
            return assistant(calls=[CALL])
        assert history[-1] == {
            "role": "tool",
            "tool_call_id": "one",
            "name": "add",
            "content": "5",
        }
        return assistant()

    events, reason = run_tool_loop(
        generate,
        messages,
        tools=TOOLS,
        executor=lambda name, args: args["a"] + args["b"],
        max_new_tokens=10,
    )
    assert limits == [10, 7] and reason == "stop"
    assert [event["role"] for event in events] == ["assistant", "tool", "assistant"]
    assert messages == before


@pytest.mark.parametrize(
    "executor,rounds,count,reason",
    [
        (None, 8, 3, "tool_calls"),
        (lambda *a: 5, 0, 3, "max_tool_rounds"),
        (lambda *a: 5, 8, 10, "length"),
    ],
)
def test_tool_round_and_token_limits(executor, rounds, count, reason):
    events, actual = run_tool_loop(
        lambda *a: assistant(calls=[CALL], count=count),
        [],
        tools=TOOLS,
        executor=executor,
        max_tool_rounds=rounds,
        max_new_tokens=10,
    )
    assert actual == reason and len(events) == 1


def test_undeclared_tool_never_executes():
    executed = []
    with pytest.raises(ValueError, match="undeclared"):
        run_tool_loop(
            lambda *a: assistant(calls=[CALL]),
            [],
            tools=[],
            executor=lambda *a: executed.append(a),
        )
    assert not executed


def test_length_stop_never_executes_even_complete_looking_calls():
    message = assistant(calls=[CALL])
    message["finish_reason"] = "length"
    events, reason = run_tool_loop(
        lambda *a: message,
        [],
        tools=TOOLS,
        executor=lambda *a: pytest.fail("budget stop executed tool"),
    )
    assert reason == "length"


def test_tool_context_exhaustion_keeps_observed_events():
    events, reason = run_tool_loop(
        lambda *a: assistant(calls=[CALL]),
        [],
        tools=TOOLS,
        executor=lambda *a: 5,
        context_budget=lambda history: 0 if history else 10,
    )
    assert reason == "context_length" and events[-1]["role"] == "tool"


def test_regeneration_retains_tools_and_continues_tool_response(monkeypatch):
    args = regeneration.parse_args(
        [
            "--model",
            "target",
            "--input-file-path",
            "unused",
            "--server-address",
            "http://test",
            "--tool-executor",
            "fixture:execute",
            "--max-tokens",
            "12",
        ]
    )
    import legospec.inference.tools as tools_module

    monkeypatch.setattr(
        tools_module,
        "load_tool_executor",
        lambda spec: lambda name, args: args["a"] + args["b"],
    )
    requests = []

    def respond(**kwargs):
        requests.append(copy.deepcopy(kwargs))
        message = SimpleNamespace(
            content=None if len(requests) == 1 else "5",
            tool_calls=[CALL] if len(requests) == 1 else None,
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=message,
                    finish_reason="tool_calls" if len(requests) == 1 else "stop",
                )
            ],
            usage=SimpleNamespace(
                model_dump=lambda: {"prompt_tokens": 10, "completion_tokens": 3}
            ),
        )

    client = MagicMock()
    client.__enter__.return_value = client
    client.chat.completions.create.side_effect = respond
    import openai

    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: client)
    row = {
        "id": "one",
        "source": "fixture",
        "category": None,
        "tools": TOOLS,
        "conversations": [{"role": "user", "content": "add"}],
    }
    result = regeneration.regenerate_record(args, "http://test", row)
    assert "error" not in result
    assert [turn["role"] for turn in result["conversations"]] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert requests[0]["tools"] == TOOLS and requests[1]["tools"] == TOOLS
    assert (
        requests[1]["max_tokens"] == 9
        and requests[1]["messages"][-1]["tool_call_id"] == "one"
    )


def test_regeneration_tool_prefix_is_preserved_without_replaying_changed_calls(
    monkeypatch,
):
    args = regeneration.parse_args(
        [
            "--model",
            "target",
            "--input-file-path",
            "unused",
            "--server-address",
            "http://test",
        ]
    )
    prefix = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": None, "tool_calls": [CALL]},
        {"role": "tool", "content": "5", "tool_call_id": "one"},
    ]
    row = regeneration.validate_record(
        {"id": "x", "source": "fixture", "tools": TOOLS, "conversations": prefix}, 1
    )
    client = MagicMock()
    client.__enter__.return_value = client
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="5", tool_calls=None),
                finish_reason="stop",
            )
        ],
        usage=None,
    )
    import openai

    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: client)
    result = regeneration.regenerate_record(args, "http://test", row)
    assert "error" not in result and len(result["conversations"]) == 4
    assert (
        client.chat.completions.create.call_args.kwargs["messages"][-1]["tool_call_id"]
        == "one"
    )
    assert result["conversations"][1]["tool_calls"] == [CALL]


def test_sglang_qwen4_parser_registration_and_schema_types():
    import json
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    from sglang.srt.entrypoints.openai.protocol import Tool
    from sglang.srt.parser.reasoning_parser import ReasoningParser

    tools = [
        Tool(
            type="function",
            function={
                "name": "echo",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                },
            },
        )
    ]
    text = "<tool_call>\n<function=echo>\n<parameter=text>\n1e3\n</parameter>\n</function>\n</tool_call>"
    parser = FunctionCallParser(tools, "qwen4")
    normal, calls = parser.parse_non_stream(text)
    assert not normal and json.loads(calls[0].parameters) == {"text": "1e3"}
    parser = FunctionCallParser(tools, "qwen4")
    streamed = []
    for chunk in [text[:8], text[8:29], text[29:]]:
        _, calls = parser.parse_stream_chunk(chunk)
        streamed.extend(calls)
    _, calls = parser.parse_stream_end()
    streamed.extend(calls)
    assert json.loads("".join(call.parameters for call in streamed)) == {"text": "1e3"}
    assert "qwen4" in ReasoningParser.DetectorMap
