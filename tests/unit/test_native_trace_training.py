import json
from types import SimpleNamespace
import pytest
import torch
from legospec.data.dataset import (
    load_training_json,
    build_training_dataset,
    preprocess_native_trace,
)
from legospec.training.data.loader import _has_valid_anchor_supervision


class Tokenizer:
    def __len__(self):
        return 256

    def apply_chat_template(self, *a, **kw):
        raise AssertionError("Native IDs must not be rendered")


def record(prefix=None, output=None):
    return {
        "messages": [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "x",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"},
                    }
                ],
            },
        ],
        "tools": [
            {
                "type": "function",
                "function": {"name": "f", "parameters": {"type": "object"}},
            }
        ],
        "input_ids": prefix or [1, 2, 3],
        "generated_ids": output or [7, 8, 9],
        "generation": {
            "model": {"id": "Qwen/Qwen4-35B-A3B"},
            "native_prefix_verified": True,
            "finish_reason": "tool_calls",
        },
    }


def build(tmp_path, records, limit=40):
    p = tmp_path / "trace.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in records))
    raw = load_training_json(
        p, columns=["input_ids", "generated_ids"], cache_dir=str(tmp_path / "raw")
    )
    ds = build_training_dataset(
        raw,
        Tokenizer(),
        chat_template="qwen4",
        max_length=limit,
        num_proc=1,
        shuffle_seed=None,
    )
    return raw, ds


def test_native_ids_and_tool_only_supervision(tmp_path):
    r = record()
    r["messages"].insert(
        1, {"role": "assistant", "content": None, "tool_calls": [{"id": "old"}]}
    )
    r["messages"].insert(
        2, {"role": "tool", "content": "old result", "tool_call_id": "old"}
    )
    raw, ds = build(tmp_path, [r])
    x = ds[0]
    assert set(raw.column_names) == {"input_ids", "generated_ids"}
    assert x["input_ids"].tolist() == [[1, 2, 3, 7, 8, 9]]
    assert x["loss_mask"].tolist() == [[False, False, False, True, True, True]]
    assert x["attention_mask"].all()


def test_cutoff_preserves_observed_tokens_without_inventing_endings(tmp_path):
    r = record()
    r["generation"]["finish_reason"] = "length"
    r["messages"][-1] = {
        "role": "assistant",
        "content": None,
        "reasoning_content": "partial",
    }
    _, ds = build(tmp_path, [r], limit=5)
    assert ds[0]["input_ids"].tolist() == [[1, 2, 3, 7, 8]]
    assert ds[0]["loss_mask"].tolist() == [[False, False, False, True, True]]


def test_long_prefix_filter_only_after_truncation():
    x = preprocess_native_trace([1] * 50, [2] * 32, 20, vocab_size=256)
    assert not x["loss_mask"].any() and not _has_valid_anchor_supervision(
        x, block_size=8
    )
    x = preprocess_native_trace([1] * 4, [2] * 32, 20, vocab_size=256)
    assert _has_valid_anchor_supervision(x, block_size=8)


@pytest.mark.parametrize("ids", [[-1], [256], [1.5], [True]])
def test_reject_invalid_target_ids(ids):
    with pytest.raises(ValueError):
        preprocess_native_trace([1], ids, 20, vocab_size=256)


def test_unverified_trace_is_not_silently_trained(tmp_path):
    r = record()
    r["generation"]["native_prefix_verified"] = False
    with pytest.raises(Exception, match="generating the dataset"):
        build(tmp_path, [r])


def test_variable_metadata_does_not_affect_native_ids(tmp_path):
    rs = [record(), record()]
    rs[0]["extra"] = 3
    rs[1]["extra"] = {"nested": ["x"]}
    rs[1]["tools"] = []
    _, ds = build(tmp_path, rs)
    assert torch.equal(ds[0]["input_ids"], ds[1]["input_ids"])


def test_qwen4_structured_parser_passes_tools(monkeypatch):
    from legospec.data.parse import Qwen4Parser
    import importlib

    seen = []

    class Encoder:
        def __init__(self, t):
            pass

        def encode(self, messages, **kw):
            seen.append(kw)
            return []

        def to_tokens_and_labels(self, s):
            return [1, 2], [-100, 2]

    monkeypatch.setattr(
        importlib, "import_module", lambda n: SimpleNamespace(Qwen4ChatEncoder=Encoder)
    )
    parser = Qwen4Parser(Tokenizer(), SimpleNamespace(reasoning_effort="high"))
    tools = [{"type": "function", "function": {"name": "f"}}]
    parser.parse(
        [{"role": "assistant", "content": None, "tool_calls": [{}]}], 20, tools=tools
    )
    assert seen[0]["tools"] == tools


def test_native_projection_rejects_fractional_ids_before_arrow_cast(tmp_path):
    r = record()
    r["generated_ids"] = [1.5]
    with pytest.raises(Exception, match="generating the dataset"):
        build(tmp_path, [r])


def test_native_training_cache_changes_when_source_is_replaced(tmp_path):
    from legospec.training.data.loader import _build_processed_dataset

    p = tmp_path / "input.jsonl"
    args = SimpleNamespace(
        train_data_columns=["input_ids", "generated_ids"],
        multimodal=False,
        cache_dir=str(tmp_path / "cache"),
        max_length=40,
        chat_template="qwen4",
        target_model_path="Qwen/Qwen4-35B-A3B",
        is_preformatted=False,
        build_dataset_num_proc=1,
    )
    p.write_text(json.dumps(record()) + "\n")
    first = _build_processed_dataset(
        args, Tokenizer(), train_data_path=str(p), cache_namespace="test"
    )
    p.write_text(json.dumps(record(output=[21, 22, 23])) + "\n")
    second = _build_processed_dataset(
        args, Tokenizer(), train_data_path=str(p), cache_namespace="test"
    )
    assert first[0]["input_ids"].tolist() == [[1, 2, 3, 7, 8, 9]]
    assert second[0]["input_ids"].tolist() == [[1, 2, 3, 21, 22, 23]]


def test_native_trace_rejects_other_teacher_tokenizer(tmp_path):
    p = tmp_path / "other.jsonl"
    p.write_text(json.dumps(record()) + "\n")
    with pytest.raises(Exception, match="generating the dataset"):
        load_training_json(
            p, columns=["input_ids", "generated_ids"], expected_model="Qwen/Qwen3-4B"
        )
