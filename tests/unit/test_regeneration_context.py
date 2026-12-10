"""Context budgets stop a conversation without discarding its generated prefix."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import openai
import pytest

from scripts.data import regenerate_train_data as regeneration


@pytest.mark.parametrize(
    "context,prompt_lengths,completions,finishes,expected_limits,stop_reason",
    [
        (10, [11], [], [], [], "PromptExceedsContext"),
        (20, [5, 12], [8, 8], ["length", "length"], [8, 8], "context_length"),
        (10, [9], [1], ["length"], [1], "context_length"),
        (15, [5, 20], [2], ["stop"], [8], "context_length"),
        (None, [], [2, 2], ["stop", "stop"], [8, 8], None),
    ],
)
def test_context_budget_keeps_completed_turns(
    monkeypatch, context, prompt_lengths, completions, finishes, expected_limits, stop_reason,
):
    options = [
        "--model", "Qwen4", "--input-file-path", "unused", "--server-address", "http://test",
        "--max-tokens", "8", "--enable-thinking", "--is-reasoning-model",
        "--reasoning-effort", "high", "--trust-remote-code",
    ]
    if context is not None:
        options += ["--context-length", str(context)]
    args = regeneration.parse_args(options)
    lengths = iter(prompt_lengths)
    tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **k: list(range(next(lengths))))
    monkeypatch.setattr(regeneration, "context_tokenizer", lambda *a: tokenizer)
    requests = []

    def respond(**kwargs):
        index = len(requests)
        requests.append(copy.deepcopy(kwargs))
        prompt_length = prompt_lengths[index] if context is not None else 5
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="answer", reasoning_content="thought"),
                finish_reason=finishes[index],
            )],
            usage=SimpleNamespace(model_dump=lambda: {
                "prompt_tokens": prompt_length, "completion_tokens": completions[index],
            }),
        )

    client = MagicMock()
    client.__enter__.return_value = client
    client.chat.completions.create.side_effect = respond
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: client)
    source = {
        "id": "fixture", "source": "fixture", "category": None,
        "conversations": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "second question"},
        ],
    }
    original = copy.deepcopy(source)
    result = regeneration.regenerate_record(args, "http://test", source)
    assert [call["max_tokens"] for call in requests] == expected_limits
    assert source == original
    if stop_reason == "PromptExceedsContext":
        assert result["error_type"] == stop_reason
        return
    assert "error" not in result
    assert result.get("generation_stop_reason") == stop_reason
    assistants = [turn for turn in result["conversations"] if turn["role"] == "assistant"]
    assert len(assistants) == len(expected_limits)
    assert [turn["finish_reason"] for turn in assistants] == finishes
    if len(requests) == 2:
        assert requests[1]["messages"][-2] == {
            "role": "assistant", "content": "answer", "reasoning_content": "thought",
        }
    elif len(requests) == 1:
        assert result["unanswered_messages"] == [{"role": "user", "content": "second question"}]
        assert result["conversations"][-1]["role"] == "assistant"


def test_resume_retries_errors_but_skips_saved_answers(tmp_path, monkeypatch):
    input_path, output = tmp_path / "prompts.jsonl", tmp_path / "answers.jsonl"
    rows = [{"id": i, "source": "fixture", "category": None,
             "conversations": [{"role": "user", "content": "question"}]} for i in range(2)]
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output.write_text(json.dumps(rows[0]) + "\n")
    regeneration.error_path_for(output).write_text(json.dumps({"id": 1, "error": "old failure"}) + "\n")
    args = regeneration.parse_args([
        "--model", "Qwen4", "--input-file-path", str(input_path),
        "--output-file-path", str(output), "--server-address", "http://test",
        "--resume", "--concurrency", "1",
    ])
    monkeypatch.setattr(regeneration, "check_server", lambda *a: (True, ""))
    submitted = []

    def generate(args, server, record):
        submitted.append(record["id"])
        return record

    monkeypatch.setattr(regeneration, "regenerate_record", generate)
    summary = regeneration.regenerate(args)
    assert submitted == [1]
    assert summary["already_processed"] == 1
    assert summary["succeeded"] == 1
    assert len(output.read_text().splitlines()) == 2
