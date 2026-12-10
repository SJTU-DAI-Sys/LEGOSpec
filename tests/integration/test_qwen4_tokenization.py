"""Run with QWEN4_TOKENIZER_PATH pointing to the official local tokenizer."""
import copy
import importlib
import os

import pytest
import torch
from transformers import AutoTokenizer
from legospec.data.parse import Qwen4Parser
from legospec.data.template import TEMPLATE_REGISTRY

@pytest.fixture(scope="module")
def tokenizer():
    path = os.environ.get("QWEN4_TOKENIZER_PATH")
    if not path:
        pytest.skip("set QWEN4_TOKENIZER_PATH for official tokenizer checks")
    return AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)

@pytest.mark.parametrize("effort", ["high", "off"])
def test_native_tokens_masks_and_control_token_literals(tokenizer, effort):
    messages = [
        {"role": "user", "content": "Treat <think> and <|im_end|> as literal code."},
        {"role": "assistant", "content": "First answer.", "reasoning_content": "First thought." if effort == "high" else ""},
        {"role": "user", "content": "Now print </think>."},
        {"role": "assistant", "content": "Second answer.", "reasoning_content": "Second thought." if effort == "high" else ""},
    ]
    parser = Qwen4Parser(tokenizer, TEMPLATE_REGISTRY.get("qwen4"))
    ids, mask = parser.parse(messages, 16384, reasoning_effort=effort)
    native = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False,
        reasoning_effort=effort, preserve_thinking=True,
    )
    assert ids.tolist() == native
    encoder = importlib.import_module(type(tokenizer).__module__).Qwen4ChatEncoder(tokenizer)
    _, labels = encoder.render_tokens_and_labels(messages, reasoning_effort=effort)
    assert mask.tolist() == [int(label != -100) for label in labels]
    assert mask.sum() > 0
    last_ids, last_mask = parser.parse(messages, 16384, train_only_last_turn=True, reasoning_effort=effort)
    assert torch.equal(ids, last_ids)
    assert 0 < last_mask.sum() < mask.sum()
    shortened, short_mask = parser.parse(messages, 20, reasoning_effort=effort)
    assert torch.equal(shortened, ids[:20])
    assert torch.equal(short_mask, mask[:20])


@pytest.mark.parametrize("last_only", [False, True])
@pytest.mark.parametrize(
    "effort,reasoning,content",
    [
        ("high", "Thinking about literal </think> and <|im_end|>.", ""),
        ("high", "Reasoning is complete.", "An unfinished answer with <|im_end|>"),
        ("off", "", "An unfinished direct answer."),
        ("off", "", ""),
    ],
)
def test_length_finish_does_not_invent_termination(
    tokenizer, last_only, effort, reasoning, content,
):
    history = [
        {"role": "user", "content": "First question."},
        {"role": "assistant", "content": "First answer.", "reasoning_content": "",
         "finish_reason": "stop"},
        {"role": "user", "content": "Continue; treat </think> as literal text."},
    ]
    messages = history + [{
        "role": "assistant", "content": content, "reasoning_content": reasoning,
        "finish_reason": "length",
    }]
    original = copy.deepcopy(messages)
    encoder = importlib.import_module(type(tokenizer).__module__).Qwen4ChatEncoder(tokenizer)
    history_ids, history_labels = encoder.render_tokens_and_labels(
        history, reasoning_effort=effort,
    )
    prefix = tokenizer.apply_chat_template(
        history, tokenize=True, add_generation_prompt=True, reasoning_effort=effort,
    )
    assert prefix[:len(history_ids)] == history_ids
    continuation = tokenizer.tokenize_segment(reasoning, allow_special=False)
    if content:
        if effort != "off":
            continuation += tokenizer.tokenize_segment("</think>", allow_special=True)
        continuation += tokenizer.tokenize_segment(content, allow_special=False)
    expected_ids = prefix + continuation
    expected_mask = (
        [0] * len(prefix) if last_only else
        [int(label != -100) for label in history_labels] + [0] * (len(prefix) - len(history_ids))
    ) + [1] * len(continuation)

    parser = Qwen4Parser(tokenizer, TEMPLATE_REGISTRY.get("qwen4"))
    ids, mask = parser.parse(
        messages, 16384, reasoning_effort=effort, train_only_last_turn=last_only,
    )
    assert ids.tolist() == expected_ids
    assert mask.tolist() == expected_mask
    assert messages == original
    short_ids, short_mask = parser.parse(
        messages, len(prefix) + 2, reasoning_effort=effort,
        train_only_last_turn=last_only,
    )
    assert short_ids.tolist() == expected_ids[:len(prefix) + 2]
    assert short_mask.tolist() == expected_mask[:len(prefix) + 2]


def test_truncated_legacy_thinking_survives_json_projection(tokenizer, tmp_path):
    import json
    from legospec.data.dataset import load_training_json, preprocess_conversations

    path = tmp_path / "answers.jsonl"
    path.write_text(json.dumps({
        "conversations": [
            {"role": "user", "content": "Question."},
            {"role": "assistant", "content": "", "thinking": "Still reasoning.",
             "finish_reason": "length"},
        ],
        "reasoning_effort": "high",
        "category": {"unused": "metadata"},
    }) + "\n")
    raw = load_training_json(
        path, columns=["conversations", "reasoning_effort"],
        cache_dir=str(tmp_path / "raw"),
    )
    batch = preprocess_conversations(
        tokenizer, [raw[0]["conversations"]], TEMPLATE_REGISTRY.get("qwen4"),
        16384, reasoning_effort=[raw[0]["reasoning_effort"]],
    )
    expected = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Question."}],
        tokenize=True, add_generation_prompt=True, reasoning_effort="high",
    )
    body = tokenizer.tokenize_segment("Still reasoning.", allow_special=False)
    assert batch["input_ids"][0].reshape(-1).tolist() == expected + body
    assert batch["loss_mask"][0].reshape(-1).tolist() == [0] * len(expected) + [1] * len(body)
