import argparse
from types import SimpleNamespace

import pytest

from legospec.inference.sglang import add_arguments, engine_options
from scripts.eval.sglang_benchmark import evaluate_batches


def test_qwen4_eval_trust_is_explicit():
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(["--target-model", "target", "--trust-remote-code"])
    assert engine_options(args, speculative=False)["trust_remote_code"] is True
    args = parser.parse_args(["--target-model", "target"])
    assert engine_options(args, speculative=False)["trust_remote_code"] is False


def test_qwen4_native_spec_capture_keeps_training_layer_indices():
    import torch
    from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

    model = object.__new__(Qwen4ExpForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.model = SimpleNamespace(layers=[SimpleNamespace() for _ in range(40)])
    selected = [4, 12, 20, 28, 36]
    model.set_dflash_layers_to_capture(selected)
    assert model._dflux_capture_layer_ids == selected
    assert [
        i for i, layer in enumerate(model.model.layers) if layer._capture_attn_mixed
    ] == selected


class Qwen4Tokenizer:
    def tokenize_segment(self, text, *, allow_special):
        assert allow_special
        return [
            {
                "<think>": 1,
                "</think>": 2,
                "<|im_end|>": 3,
                "<tool_call>": 4,
                "</tool_call>": 5,
            }[text]
        ]

    def decode(self, ids):
        return "".join(
            {7: "literal </think> in thought", 8: "final answer", 9: "\n"}[i]
            for i in ids
        )


@pytest.mark.parametrize(
    "output_ids,reasoning,content",
    [
        ([7, 2, 8, 3], "\nliteral </think> in thought", "final answer"),
        ([7], "\nliteral </think> in thought", ""),
    ],
)
def test_qwen4_history_uses_control_ids_and_keeps_open_thinking(
    tmp_path, output_ids, reasoning, content, monkeypatch
):
    import importlib

    def parse(ids, tokenizer):
        close = ids.index(2)
        return {
            "reasoning_content": tokenizer.decode(ids[1:close]),
            "content": tokenizer.decode(ids[close + 1 :]),
            "tool_calls": [],
        }

    native = SimpleNamespace(
        Qwen4ChatEncoder=SimpleNamespace(__module__="fixture"),
        parse_assistant_response_ids=parse,
    )
    monkeypatch.setattr(importlib, "import_module", lambda name: native)

    class Engine:
        def generate(self, **kwargs):
            return [{"text": "special-token-stripped text", "output_ids": output_ids}]

    messages = [{"role": "user", "content": "question"}]
    row = {
        "id": "test",
        "turn": 0,
        "category": "test",
        "input_ids": [0, 1, 9],
        "messages": messages,
    }
    evaluate_batches(
        Engine(),
        [[row]],
        {"max_new_tokens": 32},
        output=tmp_path / "output.jsonl",
        warmup=0,
        tokenizer=Qwen4Tokenizer(),
    )
    assert messages[-1] == {
        "role": "assistant",
        "content": content,
        "reasoning_content": reasoning,
    }


def test_native_segment_tokenizer_binds_images_without_a_jinja_processor():
    from legospec.inference.sglang import render_messages

    class NativeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert messages[0]["content"][0]["type"] == "image"
            assert messages[0]["content"][0]["image"] == "/tmp/image.png"
            assert "chat_template" not in kwargs
            assert kwargs["reasoning_effort"] == "high"
            return [42]

    assert render_messages(
        NativeTokenizer(),
        [{"role": "user", "content": "<image> Describe it."}],
        images=["/tmp/image.png"],
        enable_thinking=True,
        reasoning_effort="high",
    ) == [42]
