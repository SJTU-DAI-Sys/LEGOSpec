"""Native SGLang options, shared prompt replay, and throughput accounting."""

import argparse
import json

import pytest

from legospec.inference.sglang import add_arguments, engine_options, sampling_options
from scripts.eval import sglang_benchmark as benchmark


def test_native_options_preserve_checkpoint_window_and_sampling(tmp_path):
    draft = tmp_path / "draft"
    draft.mkdir()
    (draft / "config.json").write_text(
        json.dumps({"model_type": "legospec", "block_size": 6})
    )
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(
        [
            "--target-model",
            "target",
            "--draft-model",
            str(draft),
            "--tp-size",
            "2",
            "--attention-backend",
            "triton",
        ]
    )
    spec = engine_options(args, speculative=True)
    ar = engine_options(args, speculative=False)
    assert spec["speculative_num_draft_tokens"] == 6
    assert spec["speculative_draft_attention_backend"] == "fa3"
    assert spec["attention_backend"] == ar["attention_backend"] == "triton"
    assert spec["tp_size"] == ar["tp_size"] == 2
    assert spec["disable_radix_cache"] and spec["page_size"] == 1
    assert not any(key.startswith("speculative_") for key in ar)
    assert sampling_options(args) == {
        "temperature": 1.0,
        "top_p": 0.9,
        "top_k": -1,
        "min_p": 0.0,
        "max_new_tokens": 1024,
        "ignore_eos": False,
    }
    args.draft_model = None
    with pytest.raises(ValueError, match="draft-model"):
        engine_options(args, speculative=True)


class TextTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {
            "tokenize": True,
            "return_dict": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        return list(json.dumps(messages).encode())


class Engine:
    def __init__(self):
        self.calls = []

    def generate(self, *, input_ids, sampling_params):
        self.calls.append((input_ids, dict(sampling_params)))
        return [
            {
                "text": f"answer-{len(self.calls)}",
                "output_ids": [1, 2, 3],
                "meta_info": {
                    "completion_tokens": 3,
                    "spec_verify_ct": 1,
                    "spec_num_correct_drafts": 2,
                    "spec_num_proposed_drafts": 7,
                },
            }
            for _ in input_ids
        ]


def test_multiturn_history_batch_warmup_and_exact_ar_replay(tmp_path):
    records = [
        {"id": "a", "category": "chat", "turns": ["first", "follow-up"]},
        {"id": "b", "category": "math", "turns": ["problem"]},
        {
            "id": "c",
            "category": "chat",
            "messages": [
                {"role": "system", "content": "brief"},
                {"role": "user", "content": "hello"},
            ],
        },
    ]
    sampling = {"temperature": 1, "top_p": 0.9, "max_new_tokens": 32}
    engine = Engine()
    path = tmp_path / "spec.jsonl"
    benchmark.evaluate_batches(
        engine,
        benchmark.request_batches(records, TextTokenizer(), 2),
        sampling,
        output=path,
        warmup=1,
    )
    rows = benchmark.read_rows(path)
    assert [(row["id"], row["turn"]) for row in rows] == [
        ("a", 0),
        ("b", 0),
        ("a", 1),
        ("c", 0),
    ]
    assert len(engine.calls) == 5  # three real batches, two warmup batch sizes
    assert [params["max_new_tokens"] for _, params in engine.calls] == [
        16,
        32,
        16,
        32,
        32,
    ]
    history = json.loads(bytes(rows[2]["input_ids"]))
    assert history[-2] == {"role": "assistant", "content": "answer-2"}
    assert history[-1] == {"role": "user", "content": "follow-up"}
    assert records[0]["turns"] == ["first", "follow-up"]
    ar = Engine()
    ar_path = tmp_path / "ar.jsonl"
    benchmark.evaluate_batches(
        ar, benchmark.replay_batches(rows), sampling, output=ar_path, warmup=0
    )
    replay = benchmark.read_rows(ar_path)
    for left, right in zip(rows, replay, strict=True):
        assert left["input_ids"] == right["input_ids"]
        assert left["input_ids_sha256"] == right["input_ids_sha256"]
        assert left["batch_index"] == right["batch_index"]


def test_summary_counts_batch_time_once_and_uses_native_counters():
    rows = [
        {
            "batch_index": batch,
            "batch_elapsed_seconds": seconds,
            "output": {
                "meta_info": {
                    "completion_tokens": tokens,
                    "spec_verify_ct": cycles,
                    "spec_num_correct_drafts": correct,
                    "spec_num_proposed_drafts": proposed,
                }
            },
        }
        for batch, seconds, tokens, cycles, correct, proposed in [
            (0, 2.0, 10, 3, 5, 21),
            (0, 2.0, 20, 4, 10, 28),
            (1, 1.0, 5, 1, 2, 7),
        ]
    ]
    result = benchmark.summarize(rows)
    assert result["total_seconds"] == 3
    assert result["output_tokens"] == 35
    assert result["tokens_per_second"] == pytest.approx(35 / 3)
    assert result["native_acceptance_rate"] == pytest.approx(17 / 56)
    assert result["native_mean_accept_length"] == pytest.approx(35 / 8)
    ar = benchmark.summarize(
        [
            {
                "batch_index": 0,
                "batch_elapsed_seconds": 1,
                "output": {"meta_info": {"completion_tokens": 1}},
            }
        ]
    )
    assert ar["native_acceptance_rate"] is None
    assert ar["native_mean_accept_length"] is None


def test_render_messages_returns_native_engine_token_list():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from legospec.inference.sglang import render_messages

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]")
        ),
        unk_token="[UNK]",
        chat_template="{{ messages[-1]['content'] }}",
    )
    assert render_messages(tokenizer, [{"role": "user", "content": "hello"}]) == [1]


def test_image_thinking_inputs_survive_native_generation_and_replay(tmp_path):
    from types import SimpleNamespace

    from scripts.eval.datasets import load_records

    image = str(tmp_path / "picture.jpg")
    path = tmp_path / "prompts.jsonl"
    path.write_text(
        json.dumps(
            {"id": "image-question", "prompt": "<image> describe", "image": image}
        )
        + "\n"
    )
    records, _ = load_records(path)

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is True
            assert kwargs["reasoning_effort"] == "medium"
            assert kwargs["chat_template"] == "vision-template"
            assert messages[0]["content"][0] == {"type": "image", "image": image}
            return [10, 20, 30]

    class VisionEngine(Engine):
        def generate(self, *, image_data, **kwargs):
            assert image_data == [[image]]
            return super().generate(**kwargs)

    batches = benchmark.request_batches(
        records,
        Tokenizer(),
        1,
        processor=SimpleNamespace(chat_template="vision-template"),
        enable_thinking=True,
        reasoning_effort="medium",
    )
    output = tmp_path / "results.jsonl"
    benchmark.evaluate_batches(
        VisionEngine(), batches, {"max_new_tokens": 8}, output=output, warmup=1
    )
    rows = benchmark.read_rows(output)
    assert rows[0]["image_data"] == [image]
    benchmark.evaluate_batches(
        VisionEngine(),
        benchmark.replay_batches(rows),
        {"max_new_tokens": 8},
        output=tmp_path / "replay.jsonl",
        warmup=0,
    )


@pytest.mark.parametrize("effort,budget", [("medium", 2048), ("xhigh", 4096)])
def test_reasoning_effort_and_generation_budget_reach_native_template(effort, budget):
    from legospec.inference.sglang import render_messages

    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(
        [
            "--target-model",
            "target",
            "--enable-thinking",
            "--reasoning-effort",
            effort,
            "--max-new-tokens",
            str(budget),
        ]
    )

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is True
            assert kwargs["reasoning_effort"] == effort
            assert kwargs["add_generation_prompt"] is True
            return [1, 2, 3]

    assert render_messages(
        Tokenizer(),
        [{"role": "user", "content": "question"}],
        enable_thinking=args.enable_thinking,
        reasoning_effort=args.reasoning_effort,
    ) == [1, 2, 3]
    assert sampling_options(args)["max_new_tokens"] == budget
