import json
import re
from types import SimpleNamespace

import pytest
from PIL import Image

from legospec.data.dataset import (
    DataCollatorWithPadding,
    build_training_dataset,
    load_training_json,
)
from legospec.data.template import TEMPLATE_REGISTRY


class TestTokenizer:
    __test__ = False

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        text = ""
        for turn in messages:
            content = turn["content"]
            if isinstance(content, list):
                content = "".join(
                    "[VISION]" if part["type"] == "image" else part["text"]
                    for part in content
                )
            if turn["role"] == "assistant":
                text += f"A:{turn.get('reasoning_content', '')}|{content}<|im_end|>\n"
            else:
                text += f"U:{content}<|im_end|>\n"
        return text + ("A:" if add_generation_prompt else "")

    def __call__(self, text, **kwargs):
        pieces = list(re.finditer(r"\[VISION\]|.", text, re.DOTALL))
        return {
            "input_ids": [
                1 if item[0] == "[VISION]" else ord(item[0]) for item in pieces
            ],
            "offset_mapping": [item.span() for item in pieces],
        }


class TestProcessor:
    __test__ = False
    image_token_id = 1
    chat_template = "fixture"
    tokenizer = TestTokenizer()

    def _get_num_multimodal_tokens(self, *, image_sizes):
        return SimpleNamespace(num_image_tokens=[width for _, width in image_sizes])


def test_jsonl_media_order_all_assistant_spans_and_text_only_rows(tmp_path):
    paths = [str(tmp_path / name) for name in ("a.jpg", "b.jpg")]
    for n, path in enumerate(paths, 2):
        Image.new("RGB", (n, 2)).save(path)
    turns = [
        {"role": "user", "content": "<image> first"},
        {"role": "assistant", "content": "reply", "thinking": "old"},
        {"role": "user", "content": "follow-up <image>"},
        {
            "role": "assistant",
            "content": "reply2",
            "reasoning_content": "new",
            "answer_tokens": 1000,
        },
    ]
    path = tmp_path / "answers.jsonl"
    rows = [
        {
            "conversations": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "there"},
            ]
        },
        {"image": paths[0], "image_id": "a", "conversations": turns[:2]},
        {"image": paths, "image_id": ["a", "b"], "conversations": turns},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    raw = load_training_json(path, multimodal=True, cache_dir=tmp_path / "raw")
    assert list(raw["image"]) == [[], paths[:1], paths]
    assert list(raw["image_id"]) == [[], ["a"], ["a", "b"]]
    assert raw[2]["conversations"][1]["reasoning_content"] == "old"
    processor = TestProcessor()
    data = build_training_dataset(
        raw,
        processor.tokenizer,
        "qwen3.8",
        max_length=256,
        shuffle_seed=None,
        num_proc=1,
        multimodal=True,
        processor=processor,
        capture_errors=True,
    )
    row = data[2]
    assert not row["preprocessing_error"]
    ids = row["input_ids"][0]
    mask = row["loss_mask"][0].bool()
    assert not mask[ids == 1].any()
    assert ids.eq(1).sum().item() == 5
    assert (
        "".join(chr(token) for token in ids[mask])
        == "old|reply<|im_end|>new|reply2<|im_end|>"
    )
    batch = DataCollatorWithPadding()([data[i] for i in range(len(data))])
    assert [item["image_paths"] for item in batch["vision"]] == [[], paths[:1], paths]
    assert batch["vision"][2]["prompt_ids"].count(1) == 2


@pytest.mark.parametrize("strict_length", [0, 1])
def test_malformed_image_alignment_and_length_fail_explicitly(tmp_path, strict_length):
    from legospec.data.multimodal import preprocess_image_dialogue

    path = tmp_path / "a.jpg"
    Image.new("RGB", (2, 2)).save(path)
    turns = [
        {"role": "user", "content": "<image> hi"},
        {"role": "assistant", "content": "a response"},
    ]
    with pytest.raises(
        ValueError, match="has.*tokens" if strict_length else "More user image markers"
    ):
        preprocess_image_dialogue(
            TestProcessor(),
            turns if strict_length else [{"role": "user", "content": "<image><image> hi"}, turns[1]],
            [str(path)],
            TEMPLATE_REGISTRY.get("qwen3.8"),
            3,
        )


def test_shifted_complete_blocks_never_supervise_prompt_images_or_padding(tmp_path):
    import torch
    from legospec.data.multimodal import preprocess_image_dialogue
    from legospec.training.data.batch import prepare_sample_epoch_layout

    path = tmp_path / "image.jpg"
    Image.new("RGB", (4, 2)).save(path)
    turns = [
        {"role": "system", "content": "system instruction"},
        {"role": "user", "content": "<image> private prompt"},
        {
            "role": "assistant",
            "content": "the complete assistant answer",
            "reasoning_content": "reasoning",
        },
        {"role": "user", "content": "follow-up prompt"},
        {"role": "assistant", "content": "second long assistant answer"},
    ]
    row = preprocess_image_dialogue(
        TestProcessor(), turns, [str(path)], TEMPLATE_REGISTRY.get("qwen3.8"), 512
    )
    row["vision"]["prompt_ids"] = torch.tensor(row["vision"]["prompt_ids"])
    batch = DataCollatorWithPadding(pad_to_length=512)([row])
    layout = prepare_sample_epoch_layout(
        batch["input_ids"],
        batch["loss_mask"],
        batch["attention_mask"],
        block_size=8,
        num_anchors=512,
        seed=42,
        epoch=0,
    )
    kept = layout.block_keep_mask[0]
    assert 0 < kept.sum() < 512
    anchors = layout.anchor_positions[0, kept]
    indices = anchors[:, None] + torch.arange(8)
    assert batch["loss_mask"][0, indices].all()
    assert batch["attention_mask"][0, indices].all()
    assert not batch["input_ids"][0, indices].eq(1).any()
    assert not layout.prediction_mask[0, ~kept].any()


def test_training_loader_filters_only_overlength_and_reports_counts(tmp_path, monkeypatch):
    from legospec.training.data import loader

    monkeypatch.setattr(loader, "load_image_processor", lambda *a, **kw: TestProcessor())
    path = tmp_path / "mixed.jsonl"
    rows = [
        {"conversations": [{"role": "user", "content": "short"},
                           {"role": "assistant", "content": "a valid answer"}]},
        {"conversations": [{"role": "user", "content": "long " * 100},
                           {"role": "assistant", "content": "another answer"}]},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = SimpleNamespace(multimodal=True, train_data_columns=None,
        target_model_path="fixture", trust_remote_code=False, max_length=128,
        chat_template="qwen3.8", is_preformatted=False, cache_dir=str(tmp_path / "cache"),
        build_dataset_num_proc=1)
    data = loader._build_processed_dataset(args, TestTokenizer(),
        train_data_path=str(path), cache_namespace="test")
    assert len(data) == 1
    report = json.loads(next((tmp_path / "cache/test").glob("preprocessing_*.json")).read_text())
    assert (report["raw_rows"], report["kept_rows"], report["excluded_over_length"]) == (2, 1, 1)

    broken = tmp_path / "broken.jsonl"
    rows[0]["conversations"][0]["content"] = "<image> missing image"
    rows[0]["image"] = str(tmp_path / "missing.jpg")
    broken.write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="FileNotFoundError"):
        loader._build_processed_dataset(args, TestTokenizer(),
            train_data_path=str(broken), cache_namespace="broken")


def test_error_capture_uses_a_separate_processed_cache(tmp_path):
    path = tmp_path / "text.jsonl"
    path.write_text(json.dumps({"conversations": [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "a complete answer"},
    ]}) + "\n")
    raw = load_training_json(path, multimodal=True, cache_dir=tmp_path / "raw")
    common = dict(dataset=raw, tokenizer=TestTokenizer(), chat_template="qwen3.8",
        max_length=256, num_proc=1, multimodal=True, processor=TestProcessor(),
        cache_dir=str(tmp_path / "processed"), cache_key="same_input")
    plain = build_training_dataset(**common, capture_errors=False)
    audited = build_training_dataset(**common, capture_errors=True)
    assert "preprocessing_error" not in plain.column_names
    assert list(audited["preprocessing_error"]) == [""]
    assert plain.cache_files != audited.cache_files


class EffortTokenizer(TestTokenizer):
    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        return f"mode={kwargs['reasoning_effort']}\n" + super().apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt, **kwargs
        )


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("train_only_last_turn", [False, True])
@pytest.mark.parametrize("explicit_columns", [False, True])
def test_mixed_reasoning_effort_reaches_all_turns_without_supervising_prompt(
    tmp_path, num_proc, train_only_last_turn, explicit_columns
):
    import torch

    image = tmp_path / "image.jpg"
    Image.new("RGB", (3, 2)).save(image)
    turns = [
        {"role": "system", "content": "system instructions"},
        {"role": "user", "content": "<image> first question"},
        {
            "role": "assistant",
            "reasoning_content": "first thought",
            "content": "first answer",
        },
        {"role": "user", "content": "follow-up"},
        {
            "role": "assistant",
            "reasoning_content": "second thought",
            "content": "second answer",
        },
    ]
    modes = [
        {"reasoning_effort": "medium"},
        {"reasoning_effort": "xhigh"},
        {},
        {"reasoning_effort": None},
        {"reasoning_effort": "medium"},
    ]
    path = tmp_path / "mixed.jsonl"
    path.write_text(
        "".join(
            json.dumps({"image": str(image), "conversations": turns, **mode}) + "\n"
            for mode in modes
        )
    )
    columns = (
        ["conversations", "image", "reasoning_effort"] if explicit_columns else None
    )
    raw = load_training_json(
        path, columns=columns, multimodal=True, cache_dir=tmp_path / "raw"
    )
    assert list(raw["reasoning_effort"]) == ["medium", "xhigh", None, None, "medium"]
    processor = TestProcessor()
    processor.tokenizer = EffortTokenizer()
    data = build_training_dataset(
        raw,
        processor.tokenizer,
        "qwen3.8",
        max_length=512,
        shuffle_seed=None,
        num_proc=num_proc,
        multimodal=True,
        processor=processor,
        train_only_last_turn=train_only_last_turn,
        capture_errors=True,
    )
    expected = "second thought|second answer<|im_end|>"
    if not train_only_last_turn:
        expected = "first thought|first answer<|im_end|>" + expected
    batch = DataCollatorWithPadding(pad_to_length=512)(
        [data[i] for i in range(len(data))]
    )
    for index, mode in enumerate(["medium", "xhigh", "medium", "medium", "medium"]):
        row = data[index]
        assert row["preprocessing_error"] == ""
        prompt_ids = row["vision"]["prompt_ids"].tolist()
        assert "".join(chr(token) for token in prompt_ids).startswith(f"mode={mode}\n")
        ids, mask = row["input_ids"][0], row["loss_mask"][0].bool()
        assert "".join(chr(token) for token in ids[mask]) == expected
        assert not mask[ids == 1].any()
        assert not batch["loss_mask"][
            index, ~batch["attention_mask"][index].bool()
        ].any()
        assert batch["vision"][index]["prompt_ids"] == prompt_ids
    for index in [2, 3, 4]:
        torch.testing.assert_close(data[0]["input_ids"], data[index]["input_ids"])
        torch.testing.assert_close(data[0]["loss_mask"], data[index]["loss_mask"])
    assert TEMPLATE_REGISTRY.get("qwen3.8").reasoning_effort == "medium"


def test_training_loader_preserves_mixed_modes_and_refreshes_changed_data(
    tmp_path, monkeypatch
):
    from legospec.training.data import loader

    processor = TestProcessor()
    processor.tokenizer = EffortTokenizer()
    monkeypatch.setattr(loader, "load_image_processor", lambda *a, **kw: processor)
    path = tmp_path / "mixed.jsonl"
    turns = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "reasoning_content": "thinking", "content": "answer"},
    ]
    rows = [
        {"conversations": turns, "reasoning_effort": mode}
        for mode in ["medium", "xhigh"]
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = SimpleNamespace(
        multimodal=True,
        train_data_columns=None,
        target_model_path="fixture",
        trust_remote_code=False,
        max_length=128,
        chat_template="qwen3.8",
        is_preformatted=False,
        cache_dir=str(tmp_path / "cache"),
        build_dataset_num_proc=1,
    )
    data = loader._build_processed_dataset(
        args, processor.tokenizer, train_data_path=str(path), cache_namespace="test"
    )
    prompts = [
        "".join(chr(token) for token in data[i]["vision"]["prompt_ids"])
        for i in range(2)
    ]
    assert sorted(prompt.splitlines()[0] for prompt in prompts) == [
        "mode=medium",
        "mode=xhigh",
    ]
    rows[1]["reasoning_effort"] = "medium"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    changed = loader._build_processed_dataset(
        args, processor.tokenizer, train_data_path=str(path), cache_namespace="test"
    )
    assert data.cache_files != changed.cache_files
    assert all(
        "".join(chr(token) for token in changed[i]["vision"]["prompt_ids"]).startswith(
            "mode=medium\n"
        )
        for i in range(2)
    )
