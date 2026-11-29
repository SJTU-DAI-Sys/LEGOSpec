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
            turns,
            [str(path)] if strict_length else [],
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
