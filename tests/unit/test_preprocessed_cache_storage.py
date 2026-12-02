import pyarrow as pa
import pytest
import torch
from datasets import Dataset

from legospec.data import dataset as data_module
from legospec.training.data.batch import prepare_sample_epoch_layout


def _tensors(length):
    return {
        "input_ids": torch.tensor([[248077] + list(range(1, length))]),
        "loss_mask": torch.tensor([[0] * 8 + [1] * (length - 8)]),
        "attention_mask": torch.ones((1, length), dtype=torch.long),
    }


def _text_batch(tokenizer, conversations, template, max_length, **kwargs):
    rows = [
        _tensors(32 if conversation[0]["content"] == "short" else 40)
        for conversation in conversations
    ]
    return {name: [row[name] for row in rows] for name in rows[0]}


def _image_row(processor, conversation, images, template, max_length, **kwargs):
    row = _tensors(32 if conversation[0]["content"] == "short" else 40)
    row["vision"] = {"image_paths": images, "prompt_ids": [248077, 10, 11]}
    return row


def _pixel_batch(processor, examples, template, max_length):
    result = _text_batch(None, examples["conversations"], template, max_length)
    result["pixel_values"] = [
        torch.tensor([[0.125, -0.25]], dtype=torch.float32)
        for _ in examples["conversations"]
    ]
    result["image_grid_thw"] = [
        torch.tensor([[1, 2, 2]]) for _ in examples["conversations"]
    ]
    return result


@pytest.mark.parametrize("mode", ["text", "multimodal", "vlm"])
@pytest.mark.parametrize("num_proc", [1, 2])
def test_compact_arrow_cache_roundtrip_and_training_layout(
    tmp_path, monkeypatch, mode, num_proc
):
    monkeypatch.setattr(data_module, "preprocess_conversations", _text_batch)
    monkeypatch.setattr(data_module, "preprocess_image_dialogue", _image_row)
    monkeypatch.setattr(data_module, "preprocess_vlm_conversations", _pixel_batch)
    raw = Dataset.from_dict(
        {
            "conversations": [
                [{"role": "user", "content": name}] for name in ["short", "long"]
            ],
            "image": [["a.jpg"], ["b.jpg"]],
        }
    )
    kwargs = {
        "dataset": raw,
        "tokenizer": None,
        "chat_template": "qwen3.8",
        "max_length": 64,
        "shuffle_seed": None,
        "num_proc": num_proc,
        "cache_dir": str(tmp_path / "processed"),
        "cache_key": "fixture",
        "multimodal": mode == "multimodal",
        "is_vlm": mode == "vlm",
        "processor": object(),
        "capture_errors": mode != "vlm",
    }
    dataset = data_module.build_training_dataset(**kwargs)
    assert len(dataset) == 2
    for cache in dataset.cache_files:
        assert cache["filename"].endswith(".arrow")
        with pa.memory_map(cache["filename"], "r") as source:
            mapped = source.read_buffer()
            table = pa.ipc.open_stream(mapped).read_all()
            for name, dtype in [
                ("input_ids", pa.int32()),
                ("attention_mask", pa.bool_()),
                ("loss_mask", pa.bool_()),
            ]:
                assert table.schema.field(name).type == pa.list_(pa.list_(dtype))
                # Primitive buffers remain inside the mapped file: no codec
                # decompression or materialization is needed to read them.
                for chunk in table.column(name).chunks:
                    for buffer in chunk.values.values.buffers():
                        if buffer is not None and buffer.size:
                            assert mapped.address <= buffer.address
                            assert (
                                buffer.address + buffer.size
                                <= mapped.address + mapped.size
                            )
            if mode == "multimodal":
                assert table.schema.field("vision").type.field(
                    "prompt_ids"
                ).type == pa.list_(pa.int32())

    expected = [_tensors(32), _tensors(40)]
    for index, length in enumerate([32, 40]):
        row = dataset[index]
        assert row["input_ids"].dtype == torch.int64
        assert row["input_ids"].shape == (1, length)
        for name in ["input_ids", "loss_mask", "attention_mask"]:
            assert torch.equal(row[name], expected[index][name])
        if mode == "multimodal":
            assert row["vision"]["prompt_ids"].tolist() == [248077, 10, 11]
            assert row["vision"]["image_paths"] == [["a.jpg"], ["b.jpg"]][index]
        if mode == "vlm":
            torch.testing.assert_close(
                row["pixel_values"], torch.tensor([[0.125, -0.25]])
            )
            torch.testing.assert_close(row["image_grid_thw"], torch.tensor([[1, 2, 2]]))
        if mode != "vlm":
            assert row["preprocessing_error"] == ""

    collator = data_module.DataCollatorWithPadding(pad_to_length=48)
    actual = collator([dataset[i] for i in range(2)])
    baseline = collator(expected)
    for name in ["input_ids", "loss_mask", "attention_mask"]:
        assert torch.equal(actual[name], baseline[name])
    layouts = [
        prepare_sample_epoch_layout(
            batch["input_ids"],
            batch["loss_mask"],
            batch["attention_mask"],
            block_size=8,
            num_anchors=8,
            seed=42,
            epoch=0,
        )
        for batch in [actual, baseline]
    ]
    for name in ["anchor_positions", "block_keep_mask", "prediction_mask"]:
        assert torch.equal(getattr(layouts[0], name), getattr(layouts[1], name))

    def unexpected_preprocessing(*args, **kwargs):
        raise AssertionError("Existing Arrow cache should be reused")

    for name in [
        "preprocess_conversations",
        "preprocess_image_dialogue",
        "preprocess_vlm_conversations",
    ]:
        monkeypatch.setattr(data_module, name, unexpected_preprocessing)
    cached = data_module.build_training_dataset(**kwargs)
    for index in range(2):
        for name in ["input_ids", "loss_mask", "attention_mask"]:
            assert torch.equal(cached[index][name], dataset[index][name])
