"""Official local tokenizer checks; no target weights or external tools are needed."""

import importlib
import json
import os

import pytest
from PIL import Image

from legospec.data.dataset import (
    load_training_json,
    build_training_dataset,
    preprocess_image_dialogue,
)
from legospec.data.parse import Qwen4Parser
from legospec.data.template import TEMPLATE_REGISTRY
from legospec.inference.sglang import (
    generate_conversation,
    render_messages,
    decode_assistant,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "echo",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
            },
        },
    }
]
CALL = {
    "id": "call0",
    "type": "function",
    "function": {"name": "echo", "arguments": json.dumps({"text": "1e3"})},
}


@pytest.fixture(scope="module")
def tokenizer():
    path = os.environ.get("QWEN4_TOKENIZER_PATH")
    if not path:
        pytest.skip("set QWEN4_TOKENIZER_PATH")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        path, trust_remote_code=True, local_files_only=True
    )


def test_structured_tools_use_native_ids_masks_and_last_turn(tokenizer):
    messages = [
        {"role": "user", "content": "call echo"},
        {"role": "assistant", "content": None, "tool_calls": [CALL]},
        {"role": "tool", "content": "1e3", "tool_call_id": "call0"},
        {"role": "assistant", "content": "done"},
    ]
    parser = Qwen4Parser(tokenizer, TEMPLATE_REGISTRY.get("qwen4"))
    ids, mask = parser.parse(messages, 4096, tools=TOOLS, reasoning_effort="off")
    encoder = importlib.import_module(type(tokenizer).__module__).Qwen4ChatEncoder(
        tokenizer
    )
    expected, labels = encoder.render_tokens_and_labels(
        messages, TOOLS, reasoning_effort="off", preserve_thinking=True
    )
    assert ids.tolist() == expected and mask.tolist() == [
        int(x != -100) for x in labels
    ]
    same, last = parser.parse(
        messages, 4096, tools=TOOLS, reasoning_effort="off", train_only_last_turn=True
    )
    assert same.tolist() == expected and 0 < last.sum() < mask.sum()


def test_native_tool_loop_schema_types_and_original_training_traces(
    tokenizer, tmp_path
):
    executed = []

    class Engine:
        def generate(self, *, input_ids, sampling_params, **kwargs):
            if not executed:
                history = [{"role": "user", "content": "echo 1e3"}]
                answer = {"role": "assistant", "content": "", "tool_calls": [CALL]}
            else:
                history = self.history
                answer = {"role": "assistant", "content": "done"}
            prefix = render_messages(
                tokenizer, history, tools=TOOLS, reasoning_effort="off"
            )
            assert input_ids == [prefix]
            complete = tokenizer.apply_chat_template(
                history + [answer],
                tools=TOOLS,
                tokenize=True,
                add_generation_prompt=False,
                reasoning_effort="off",
            )
            assert complete[: len(prefix)] == prefix
            output = complete[len(prefix) :]
            result = {
                "text": tokenizer.decode(output),
                "output_ids": output,
                "meta_info": {
                    "completion_tokens": len(output),
                    "finish_reason": {"type": "stop"},
                },
            }
            message = decode_assistant(tokenizer, prefix, result, tools=TOOLS)
            if message.get("tool_calls"):
                message["tool_calls"][0]["id"] = "call_0_0"
                self.history = history + [
                    message,
                    {
                        "role": "tool",
                        "content": "1e3",
                        "name": "echo",
                        "tool_call_id": "call_0_0",
                    },
                ]
            return [result]

    def execute(name, args):
        assert name == "echo" and args == {"text": "1e3"}
        executed.append(args)
        return args["text"]

    result = generate_conversation(
        Engine(),
        tokenizer,
        [{"role": "user", "content": "echo 1e3"}],
        {"max_new_tokens": 512},
        tools=TOOLS,
        executor=execute,
        reasoning_effort="off",
    )
    assert result["generation_stop_reason"] == "stop" and len(executed) == 1
    path = tmp_path / "traces.jsonl"
    path.write_text("".join(json.dumps(trace) + "\n" for trace in result["traces"]))
    raw = load_training_json(
        path,
        columns=["input_ids", "generated_ids"],
        expected_model=tokenizer.name_or_path,
    )
    dataset = build_training_dataset(
        raw,
        tokenizer,
        chat_template="qwen4",
        max_length=4096,
        shuffle_seed=None,
        num_proc=1,
    )
    for row, trace in zip(dataset, result["traces"], strict=True):
        assert (
            row["input_ids"].reshape(-1).tolist()
            == trace["input_ids"] + trace["generated_ids"]
        )
        assert row["loss_mask"].reshape(-1).tolist() == [False] * len(
            trace["input_ids"]
        ) + [True] * len(trace["generated_ids"])


def test_image_tool_projection_preserves_protocol_and_masks(tokenizer, tmp_path):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        tokenizer.name_or_path, trust_remote_code=True, local_files_only=True
    )
    image = tmp_path / "tiny.png"
    Image.new("RGB", (32, 32)).save(image)
    messages = [
        {"role": "user", "content": "<image> echo"},
        {"role": "assistant", "content": None, "tool_calls": [CALL]},
        {"role": "tool", "content": "1e3", "tool_call_id": "call0"},
        {"role": "assistant", "content": "done", "finish_reason": "length"},
    ]
    path = tmp_path / "input.jsonl"
    path.write_text(
        json.dumps(
            {
                "conversations": messages,
                "image": [str(image)],
                "tools": TOOLS,
                "reasoning_effort": "off",
            }
        )
        + "\n"
    )
    raw = load_training_json(path, multimodal=True)
    assert (
        raw[0]["conversations"][1]["tool_calls"]
        and raw[0]["conversations"][-1]["finish_reason"] == "length"
    )
    row = preprocess_image_dialogue(
        processor,
        raw[0]["conversations"],
        [str(image)],
        TEMPLATE_REGISTRY.get("qwen4"),
        4096,
        tools=raw[0]["tools"],
        reasoning_effort="off",
    )
    ids = row["input_ids"][0]
    mask = row["loss_mask"][0]
    assert (
        ids.eq(processor.image_token_id).any()
        and not mask[ids == processor.image_token_id].any()
    )
    assert mask.any()
