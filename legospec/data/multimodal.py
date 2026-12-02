"""Prepare ordered image references and token-aligned supervision for VLM targets."""

from pathlib import Path

import torch
from PIL import Image


def image_paths(value):
    """Normalize the scalar and list forms used by regenerated JSONL."""
    if value is None:
        return []
    paths = [value] if isinstance(value, str) else value
    if not isinstance(paths, list) or any(
        not isinstance(path, str) or not Path(path).is_absolute() for path in paths
    ):
        raise ValueError("image must contain absolute local paths")
    return paths


def bind_image_messages(conversation, images):
    """Bind ordered local images to user markers and retain assistant reasoning."""
    paths = iter(images)
    messages = []
    used = 0
    for turn in conversation:
        role, content = turn["role"], turn["content"]
        message = {"role": role, "content": content}
        if role == "user" and "<image>" in content:
            blocks = []
            for index, text in enumerate(content.split("<image>")):
                if index:
                    path = next(paths, None)
                    if path is None:
                        raise ValueError("More user image markers than image paths")
                    used += 1
                    blocks.append({"type": "image", "image": path})
                if text:
                    blocks.append({"type": "text", "text": text})
            message["content"] = blocks
        if role == "assistant":
            reasoning = turn.get("reasoning_content")
            if reasoning is None:
                reasoning = turn.get("thinking")
            if reasoning is not None:
                message["reasoning_content"] = reasoning
        messages.append(message)
    if used != len(images):
        raise ValueError("Fewer user image markers than image paths")

    return messages


def preprocess_image_dialogue(
    processor,
    conversation,
    images,
    template,
    max_length,
    *,
    train_only_last_turn=False,
    reasoning_effort: str | None = None,
):
    """Use the target template and processor's image sizing without storing pixels."""
    if not conversation:
        raise ValueError("Image dialogue has no messages")
    tokenizer = processor.tokenizer
    images = image_paths(images)
    image_token = processor.image_token_id
    messages = bind_image_messages(conversation, images)
    if template.system_prompt and conversation[0]["role"] != "system":
        messages.insert(0, {"role": "system", "content": template.system_prompt})

    options = {"enable_thinking": template.enable_thinking, "preserve_thinking": True}
    if reasoning_effort is None:
        reasoning_effort = template.reasoning_effort
    if reasoning_effort is not None:
        options["reasoning_effort"] = reasoning_effort

    def render(turns, *, generate=False):
        return tokenizer.apply_chat_template(
            turns,
            chat_template=processor.chat_template,
            tokenize=False,
            add_generation_prompt=generate,
            **options,
        )

    text = render(messages)
    spans = []
    for index, turn in enumerate(messages):
        if turn["role"] != "assistant":
            continue
        prompt = render(messages[:index], generate=True)
        completed = render(messages[: index + 1])
        if not (
            completed.startswith(prompt)
            and text.startswith(completed)
            and completed.endswith(template.end_of_turn_token)
        ):
            raise ValueError(
                "Target template does not preserve assistant turn boundaries"
            )
        spans.append((len(prompt), len(completed.rstrip("\n"))))
    if not spans:
        raise ValueError("Image dialogue has no assistant turn to supervise")
    if train_only_last_turn:
        spans = spans[-1:]

    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    prompt_ids = encoded["input_ids"]
    if prompt_ids.count(image_token) != len(images):
        raise ValueError("Rendered vision placeholders do not match image paths")
    image_sizes = []
    for path in images:
        with Image.open(path) as image:
            image_sizes.append((image.height, image.width))
    image_token_counts = (
        processor._get_num_multimodal_tokens(image_sizes=image_sizes).num_image_tokens
        if image_sizes
        else ()
    )
    counts = iter(image_token_counts)
    ids, mask = [], []
    for token, (start, end) in zip(prompt_ids, encoded["offset_mapping"], strict=True):
        if token == image_token:
            count = next(counts)
            ids.extend([token] * count)
            mask.extend([0] * count)
        else:
            ids.append(token)
            mask.append(int(any(end > left and start < right for left, right in spans)))
    if len(ids) > max_length:
        raise ValueError(
            f"Expanded multimodal dialogue has {len(ids)} tokens (limit {max_length})"
        )
    return {
        "input_ids": torch.tensor([ids], dtype=torch.long),
        "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        "loss_mask": torch.tensor([mask], dtype=torch.long),
        "vision": {"image_paths": images, "prompt_ids": prompt_ids},
    }


def load_image_processor(model_path, *, trust_remote_code=False, cache_dir=None):
    """Load a target processor supporting image-token size inference."""
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        cache_dir=cache_dir,
    )
    if not all(
        hasattr(processor, item)
        for item in (
            "image_token_id",
            "_get_num_multimodal_tokens",
            "chat_template",
        )
    ):
        raise ValueError(
            "Multimodal training requires a processor with native image-token sizing"
        )
    return processor
