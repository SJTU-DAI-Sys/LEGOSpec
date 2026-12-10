# coding=utf-8
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in HuggingFace Transformers.
# Portions of this code are adapted from:
#   - https://github.com/EleutherAI/gpt-neox (Apache License 2.0)
#   - https://github.com/huggingface/transformers (Apache License 2.0)
#   - https://github.com/SafeAILab/EAGLE (Apache License 2.0)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from datasets import Dataset, Features, Value, load_dataset
from datasets import Dataset as HFDataset
from datasets import List as DatasetList
from PIL import Image
from transformers import PreTrainedTokenizer, ProcessorMixin

from legospec.data.parse import GeneralParser, HarmonyParser, ThinkingParser, Qwen4Parser
from legospec.data.template import TEMPLATE_REGISTRY, ChatTemplate

# define a type called conversation
Conversation = List[Dict[str, str]]


# ==============================
# This file is for preprocessing the data
# ==============================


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
        message = dict(turn)
        if isinstance(message.get("tool_calls"), str):
            import json
            message["tool_calls"] = json.loads(message["tool_calls"])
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
    tools=None,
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
    if tools is not None:
        import json
        options["tools"] = json.loads(tools) if isinstance(tools, str) else tools

    def render(turns, *, generate=False):
        return tokenizer.apply_chat_template(
            turns,
            chat_template=processor.chat_template,
            tokenize=False,
            add_generation_prompt=generate,
            **options,
        )

    if template.parser_type == "qwen4":
        ids_tensor, mask_tensor = Qwen4Parser(tokenizer, template).parse(
            messages, max_length + 1, train_only_last_turn=train_only_last_turn,
            reasoning_effort=reasoning_effort, tools=tools,
        )
        prompt_ids = ids_tensor.tolist()
        token_mask = mask_tensor.tolist()
    else:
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
        token_mask = [int(any(end > left and start < right for left, right in spans))
                      for start, end in encoded["offset_mapping"]]
    if prompt_ids.count(image_token) != len(images):
        raise ValueError("Rendered vision placeholders do not match image paths")
    image_sizes = []
    for path in images:
        with Image.open(path) as image:
            image_sizes.append((image.height, image.width))
    if image_sizes and template.parser_type == "qwen4":
        pixels = []
        for path in images:
            with Image.open(path) as image:
                pixels.append(image.convert("RGB"))
        image_inputs = processor.image_processor(images=pixels, return_tensors="pt")
        image_token_counts = (image_inputs["image_grid_thw"].prod(dim=-1) // processor.image_processor.merge_size**2).tolist()
    else:
        image_token_counts = (
            processor._get_num_multimodal_tokens(image_sizes=image_sizes).num_image_tokens
            if image_sizes else ()
        )
    counts = iter(image_token_counts)
    ids, mask = [], []
    for token, supervised in zip(prompt_ids, token_mask, strict=True):
        if token == image_token:
            count = next(counts)
            ids.extend([token] * count)
            mask.extend([0] * count)
        else:
            ids.append(token)
            mask.append(supervised)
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
    native_qwen4 = type(processor.tokenizer).__name__ == "Qwen4Tokenizer"
    if not (native_qwen4 or hasattr(processor, "_get_num_multimodal_tokens")) or not all(
        hasattr(processor, item)
        for item in (
            "image_token_id",
            "chat_template",
        )
    ):
        raise ValueError(
            "Multimodal training requires a processor with native image-token sizing"
        )
    return processor


# Copied from https://github.com/SafeAILab/EAGLE/blob/main/eagle/traineagle3/cnets.py
def preprocess_conversations(
    tokenizer: PreTrainedTokenizer,
    conversations: Union[List[Conversation], List[str]],
    chat_template: ChatTemplate,
    max_length: int = 2048,
    is_preformatted: bool = False,
    train_only_last_turn: bool = False,
    **kwargs,
) -> Dict[str, List[torch.Tensor]]:
    """
    Preprocess a batch of ShareGPT style conversations or pre-formatted text.

    Args:
        tokenizer: The tokenizer to use for tokenization.
        conversations: A list of conversations (if is_preformatted=False) or
                      a list of pre-formatted text strings (if is_preformatted=True).
        chat_template: The chat template to use for formatting/identifying spans.
        max_length: The maximum length of the tokenized input.
        is_preformatted: Whether the input is already formatted text strings.
        train_only_last_turn: If True, only the last assistant turn contributes to the loss.

    Returns:
        A dictionary containing:
            - input_ids: List of tokenized input IDs.
            - loss_mask: List of loss masks indicating which tokens should contribute to the loss.
            - attention_mask: List of attention masks.
    """

    # prepare result
    results = {"input_ids": [], "loss_mask": [], "attention_mask": []}

    if chat_template.parser_type == "general":
        parser = GeneralParser(tokenizer, chat_template)
    elif chat_template.parser_type == "thinking":
        parser = ThinkingParser(tokenizer, chat_template)
    elif chat_template.parser_type == "qwen4":
        parser = Qwen4Parser(tokenizer, chat_template)
    elif chat_template.parser_type == "openai-harmony":
        parser = HarmonyParser(tokenizer, chat_template)
    else:
        raise ValueError(f"Invalid parser type: {chat_template.parser_type}")

    kwargs_list = [{} for _ in range(len(conversations))]
    for key, value_list in kwargs.items():
        for i, value in enumerate(value_list):
            kwargs_list[i][key] = value
    for source, kwargs_item in zip(conversations, kwargs_list):
        if not source:
            # if the source is None, skip it
            continue
        input_ids, loss_mask = parser.parse(
            source,
            max_length,
            preformatted=is_preformatted,
            train_only_last_turn=train_only_last_turn,
            **kwargs_item,
        )
        results["input_ids"].append(input_ids[None, :])
        results["loss_mask"].append(loss_mask[None, :])
        results["attention_mask"].append(torch.ones_like(loss_mask)[None, :])
    return results


def preprocess_native_trace(prefix_ids, generated_ids, max_length, *, vocab_size):
    """Keep engine token IDs verbatim; supervise only this invocation's continuation."""
    if not prefix_ids or not generated_ids:
        raise ValueError("Native trace needs nonempty input_ids and generated_ids")
    tokens = prefix_ids + generated_ids
    if any(type(token) is not int for token in tokens):
        raise ValueError("Native trace IDs must be integers in the target tokenizer vocabulary")
    ids = torch.tensor(tokens, dtype=torch.long)
    if ids.min() < 0 or ids.max() >= vocab_size:
        raise ValueError("Native trace IDs must be integers in the target tokenizer vocabulary")
    ids = ids[:max_length]
    mask = torch.arange(len(ids)) >= len(prefix_ids)
    return {"input_ids": ids[None, :], "loss_mask": mask[None, :],
            "attention_mask": torch.ones_like(mask)[None, :]}


def build_training_dataset(
    dataset: HFDataset,
    tokenizer: PreTrainedTokenizer,
    chat_template: Optional[str] = None,
    max_length: Optional[int] = 2048,
    shuffle_seed: Optional[int] = 42,
    num_proc: Optional[int] = 8,
    cache_dir: Optional[str] = None,
    cache_key: Optional[str] = None,
    processor: Optional[ProcessorMixin] = None,
    is_preformatted: Optional[bool] = False,
    train_only_last_turn: Optional[bool] = False,
    capture_errors: bool = False,
    multimodal: bool = False,
) -> HFDataset:
    """
    build training dataset

    Args:
        dataset: HF dataset to process.
        tokenizer: The tokenizer to use for tokenization.
        chat_template: The chat template to use for formatting conversations.
                        This includes the system prompt and user/assistant tokens
                        required to delineate different parts of the conversation
                        for loss mask generation.
        max_length: The maximum length of the tokenized input.
        shuffle_seed: The seed for shuffling the dataset.
        num_proc: The number of processes to use for multiprocessing.
        cache_dir: The directory to use for caching the processed dataset.
        cache_key: The key to use for caching the processed dataset.
        processor: The image processor to use for processing images.
        is_preformatted: Whether the dataset contains preformatted text of the conversation
                        (e.g. includes system prompt, user and assistant start and end tokens)
                        and doesn't need to have the chat template applied.
                        Note that the chat_template still needs to be specified to determine
                        the assistant spans for loss mask generation.
                        If True, expects "text" column with ready-to-train text.
                        If False, expects "conversations" column with ShareGPT format.
        train_only_last_turn: If True, only the last assistant turn contributes to the loss.
                             Useful for thinking models where history may not contain thoughts.
        capture_errors: If True, preserve one output row per input row, add
                        ``source_index`` and ``preprocessing_error``, and replace
                        failed tensor values with empty tensors. The default
                        remains strict for training callers.

    Returns:
        The processed HF dataset.
    """
    native_trace = {"input_ids", "generated_ids"} <= set(dataset.column_names)
    if native_trace and (multimodal or is_preformatted):
        raise ValueError("Native trace IDs are text tokens, not a multimodal or preformatted input")
    if multimodal:
        assert processor is not None, "image preprocessing requires a target processor"

    # Validate chat_template requirement
    if chat_template is None:
        raise ValueError("chat_template must be provided for all dataset types")

    assert chat_template in TEMPLATE_REGISTRY.get_all_template_names(), (
        f"Chat template {chat_template} not found in TEMPLATE_REGISTRY, you may need to register it first"
    )

    template: ChatTemplate = TEMPLATE_REGISTRY.get(chat_template)

    if shuffle_seed is not None:
        dataset = dataset.shuffle(seed=shuffle_seed)
    original_cols = dataset.column_names

    def preprocess_function(examples):
        # Native trace prefixes already include tools, history and the generation prompt.
        if native_trace:
            samples = [preprocess_native_trace(prefix, continuation, max_length,
                                               vocab_size=len(tokenizer))
                       for prefix, continuation in zip(examples["input_ids"],
                                                       examples["generated_ids"], strict=True)]
            return {name: [sample[name] for sample in samples] for name in samples[0]}
        if multimodal:
            samples = [
                preprocess_image_dialogue(
                    processor,
                    conversation,
                    images,
                    template,
                    max_length,
                    train_only_last_turn=train_only_last_turn,
                    reasoning_effort=reasoning_effort, tools=tools,
                )
                for conversation, images, reasoning_effort, tools in zip(
                    examples["conversations"],
                    examples["image"],
                    examples.get(
                        "reasoning_effort", [None] * len(examples["conversations"])
                    ),
                    examples.get("tools", [None] * len(examples["conversations"])),
                    strict=True,
                )
            ]
            return {name: [sample[name] for sample in samples] for name in samples[0]}
        if is_preformatted:
            # Handle pre-formatted text (should be in "text" column)
            if "text" not in examples:
                raise ValueError(
                    f"Expected 'text' column for is_preformatted=True, but found columns: {list(examples.keys())}"
                )
            processed = preprocess_conversations(
                tokenizer,
                examples["text"],
                template,
                max_length,
                is_preformatted=True,
                train_only_last_turn=train_only_last_turn,
            )
        else:
            # Handle ShareGPT conversations
            if "conversations" not in examples:
                raise ValueError(
                    f"Expected 'conversations' column for is_preformatted=False, but found columns: {list(examples.keys())}"
                )
            conversations = examples.pop("conversations")
            if "id" in examples:
                examples.pop("id")
            processed = preprocess_conversations(
                tokenizer,
                conversations,
                template,
                max_length,
                is_preformatted=False,
                train_only_last_turn=train_only_last_turn,
                **examples,
            )

        return processed

    # Process dataset only once
    if cache_dir and cache_key:
        load_from_cache_file = True
        os.makedirs(cache_dir, exist_ok=True)
        error_suffix = ".errors" if capture_errors else ""
        if native_trace:
            error_suffix += ".native_trace"
        cache_file_name = os.path.join(cache_dir, f"{cache_key}{error_suffix}.arrow")
        print(f"dataset is cached at {cache_file_name}")
    elif cache_dir is None and cache_key is None:
        load_from_cache_file = False
        cache_file_name = None
        print("dataset is not cached")
    else:
        warnings.warn(
            "cache_dir and cache_key must be provided together to make caching work"
        )

    # Disable tokenizers internal parallelism when using multiprocessing to avoid
    # deadlocks caused by forked Rust threads (see huggingface/tokenizers#1391).
    if num_proc is not None and num_proc > 1:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # adjust batch size based on dataset type
    if multimodal:
        batch_size = (
            200  # reduce batch size for VLM datasets to avoid PyArrow offset overflow
        )
    else:
        batch_size = 1000  # default for conversations
    map_function = preprocess_function
    map_kwargs = {}
    # Fix on-disk types instead of relying on Arrow's per-batch inference.
    features = {
        "input_ids": DatasetList(DatasetList(Value("int32"))),
        "loss_mask": DatasetList(DatasetList(Value("bool"))),
        "attention_mask": DatasetList(DatasetList(Value("bool"))),
    }
    if multimodal:
        features["vision"] = {
            "image_paths": DatasetList(Value("string")),
            "prompt_ids": DatasetList(Value("int32")),
        }
    if capture_errors:
        features.update(
            source_index=Value("int64"), preprocessing_error=Value("string")
        )
    map_kwargs["features"] = Features(features)
    if capture_errors:

        def preprocess_with_errors(examples, indices):
            results = {
                "input_ids": [],
                "loss_mask": [],
                "attention_mask": [],
                "source_index": [],
                "preprocessing_error": [],
            }
            if multimodal:
                results["vision"] = []
            for offset, source_index in enumerate(indices):
                single = {key: [values[offset]] for key, values in examples.items()}
                try:
                    processed = preprocess_function(single)
                    if len(processed["input_ids"]) != 1:
                        raise ValueError(
                            "preprocessing did not return exactly one sample"
                        )
                    for key in ("input_ids", "loss_mask", "attention_mask"):
                        results[key].append(processed[key][0])
                    if multimodal:
                        results["vision"].append(processed["vision"][0])
                    results["preprocessing_error"].append("")
                except Exception as exc:
                    empty = torch.empty((1, 0), dtype=torch.long)
                    for key in ("input_ids", "loss_mask", "attention_mask"):
                        results[key].append(empty.clone())
                    if multimodal:
                        results["vision"].append({"image_paths": [], "prompt_ids": []})
                    results["preprocessing_error"].append(
                        f"{type(exc).__name__}: {exc}"
                    )
                results["source_index"].append(source_index)
            return results

        map_function = preprocess_with_errors
        map_kwargs["with_indices"] = True

    dataset = dataset.map(
        map_function,
        batched=True,
        num_proc=num_proc,
        batch_size=batch_size,
        remove_columns=original_cols,
        # keep_in_memory=True,
        load_from_cache_file=load_from_cache_file,
        cache_file_name=cache_file_name,
        **map_kwargs,
    )

    dataset.set_format(type="torch")
    return dataset


def _project_jsonl(path, columns, source_identity, multimodal=False, expected_model=None):
    # source_identity participates in the generator cache fingerprint. A source
    # edited in place must not silently reuse an older Arrow dataset.
    import json

    try:
        import orjson

        decode = orjson.loads
    except ImportError:
        decode = json.loads
    with open(path, "rb") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = decode(line)
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            if {"input_ids", "generated_ids"} <= set(columns):
                for name in ("input_ids", "generated_ids"):
                    if not isinstance(record[name], list) or any(type(token) is not int for token in record[name]):
                        raise ValueError(f"Native trace {name} must be integer IDs at {path}:{line_number}")
                generation = record["generation"]
                if expected_model is not None and Path(generation["model"]["id"]).name != Path(expected_model).name:
                    raise ValueError(f"Native trace model differs from target {expected_model} at {path}:{line_number}")
                if generation.get("native_prefix_verified") is not True:
                    raise ValueError(f"Unverified native trace at {path}:{line_number}")
                if generation.get("parser_error") or generation.get("error"):
                    raise ValueError(f"Failed generation at {path}:{line_number}")
                if record["messages"][-1]["role"] != "assistant":
                    raise ValueError(f"Native trace has no assistant continuation at {path}:{line_number}")
            if multimodal:
                record["image"] = image_paths(record.get("image"))
                if "tools" in columns:
                    tools = record.get("tools")
                    record["tools"] = json.dumps(tools) if tools is not None and not isinstance(tools, str) else tools
                if "reasoning_effort" in columns:
                    record.setdefault("reasoning_effort", None)
                if "image_id" in columns:
                    ids = record.get("image_id")
                    record["image_id"] = (
                        [] if ids is None else [ids] if isinstance(ids, str) else ids
                    )
                if "conversations" in record:
                    record["conversations"] = [
                        {
                            "role": turn["role"],
                            "content": turn.get("content") or "",
                            "tool_calls": json.dumps(turn["tool_calls"]) if turn.get("tool_calls") is not None and not isinstance(turn["tool_calls"], str) else turn.get("tool_calls"),
                            "tool_call_id": turn.get("tool_call_id"),
                            "name": turn.get("name"),
                            "finish_reason": turn.get("finish_reason"),
                            "reasoning_content": turn.get("reasoning_content")
                            if turn.get("reasoning_content") is not None
                            else turn.get("thinking"),
                        }
                        for turn in record["conversations"]
                    ]
            missing = set(columns) - record.keys()
            if missing:
                raise ValueError(
                    f"Missing training columns {sorted(missing)} at {path}:{line_number}"
                )
            yield {column: record[column] for column in columns}


def load_training_json(data_files, *, columns=None, cache_dir=None, multimodal=False, expected_model=None):
    """Keep the standard loader unless explicit JSONL projection is requested.

    Projection preserves selected values and source order, including all turns.
    Auxiliary inputs such as tools can be selected alongside conversations.
    """
    features = None
    if multimodal:
        schema = {
            "conversations": DatasetList(
                {
                    "role": Value("string"),
                    "content": Value("string"),
                    "tool_calls": Value("string"),
                    "tool_call_id": Value("string"),
                    "name": Value("string"),
                    "finish_reason": Value("string"),
                    "reasoning_content": Value("string"),
                }
            ),
            "image": DatasetList(Value("string")),
            "image_id": DatasetList(Value("string")),
            "reasoning_effort": Value("string"),
            "tools": Value("string"),
        }
        columns = tuple(schema) if columns is None else tuple(columns)
        if (
            not {"conversations", "image"} <= set(columns)
            or set(columns) - schema.keys()
        ):
            raise ValueError(
                "Multimodal JSONL projection needs conversations and image, "
                "with optional image_id and reasoning_effort"
            )
        features = Features({name: schema[name] for name in columns})
    if columns is not None and {"input_ids", "generated_ids"} <= set(columns):
        if multimodal or set(columns) != {"input_ids", "generated_ids"}:
            raise ValueError("Native trace projection selects exactly input_ids and generated_ids")
        features = Features({name: DatasetList(Value("int32")) for name in columns})
    if columns is None:
        if isinstance(data_files, Path):
            data_files = str(data_files)
        return load_dataset("json", data_files=data_files)["train"]
    # HF treats list-valued gen_kwargs as input shards. Column names are one
    # atomic projection, rather than independent shards to split or iterate.
    columns = tuple(dict.fromkeys(columns))
    if not columns:
        raise ValueError("At least one training data column must be selected")
    path = Path(data_files).expanduser().resolve(strict=True)
    stat = path.stat()
    return Dataset.from_generator(
        _project_jsonl,
        gen_kwargs={
            "path": str(path),
            "columns": columns,
            "source_identity": (stat.st_size, stat.st_mtime_ns),
            **({"expected_model": expected_model} if expected_model is not None else {}),
            **({"multimodal": True} if multimodal else {}),
        },
        cache_dir=cache_dir,
        features=features,
    )


class DataCollatorWithPadding:
    """
    Datacollator that will dynamically pad the inputs for batching.
    """

    def __init__(
        self,
        pad_to_length: Optional[int] = None,
        *,
        sp_degree: int = 1,
        ulysses_degree: int = 1,
    ):
        self.sp_degree = sp_degree
        self.ulysses_degree = ulysses_degree
        self.pad_to_length = pad_to_length

    def paddingtensor(self, intensors: torch.Tensor, N: int) -> torch.Tensor:
        """
        Pad to the longest sequence in the batch.

        Args:
            intensors: (B, n, S)
            N: the length to pad to, N >= n

        Returns:
            outtensors: (B, N, S)
        """
        B, n, S = intensors.shape
        padding_tensor = torch.zeros(
            B, N - n, S, dtype=intensors.dtype, device=intensors.device
        )
        outtensors = torch.cat((intensors, padding_tensor), dim=1)
        return outtensors

    def paddingtensor2D(self, intensors: torch.Tensor, N: int) -> torch.Tensor:
        """
        Pad 2D tensor to the longest sequence in the batch.

        Args:
            intensors: (B, n)
            N: the length to pad to, N >= n

        Returns:
            outtensors: (B, N)
        """
        B, n = intensors.shape
        padding_tensor = torch.zeros(
            B, N - n, dtype=intensors.dtype, device=intensors.device
        )
        outtensors = torch.cat((intensors, padding_tensor), dim=1)
        return outtensors

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Collate a batch of features.

        Args:
            features: A list of features, where each feature is a dictionary containing:
                - input_ids: torch.Tensor of shape (n,)
                - attention_mask: torch.Tensor of shape (n,)
                - loss_mask: torch.Tensor of shape (n,)

        Returns:
            A dictionary containing:
                - input_ids: torch.Tensor of shape (B, N)
                - attention_mask: torch.Tensor of shape (B, N)
                - loss_mask: torch.Tensor of shape (B, N)
        """
        max_length = max(item["input_ids"].shape[1] for item in features)
        if self.pad_to_length is not None:
            if max_length > self.pad_to_length:
                raise ValueError(
                    f"Batch length {max_length} exceeds fixed padding length "
                    f"{self.pad_to_length}."
                )
            max_length = self.pad_to_length

        # pad for sequence parrel
        max_length = (
            (max_length + self.sp_degree - 1) // self.sp_degree
        ) * self.sp_degree
        # position max len, ulysses do not need chuck position ids
        position_max_len = max_length * self.ulysses_degree

        batch_input_ids = torch.cat(
            [self.paddingtensor2D(item["input_ids"], max_length) for item in features]
        )
        batch_attention_mask = torch.cat(
            [
                self.paddingtensor2D(item["attention_mask"], max_length)
                for item in features
            ]
        )
        batch_loss_mask = torch.cat(
            [self.paddingtensor2D(item["loss_mask"], max_length) for item in features]
        )
        if "position_ids" in features[0]:
            batch_position_ids = torch.cat(
                [
                    self.paddingtensor2D(item["position_ids"], position_max_len)
                    for item in features
                ]
            )
        else:
            batch_position_ids = None
        batch = {
            "input_ids": batch_input_ids,
            "attention_mask": batch_attention_mask,
            "loss_mask": batch_loss_mask,
            "hidden_state": None,
            "target": None,
        }
        if batch_position_ids is not None:
            batch["position_ids"] = batch_position_ids
        if "vision" in features[0]:
            batch["vision"] = [
                {
                    "image_paths": item["vision"]["image_paths"],
                    "prompt_ids": item["vision"]["prompt_ids"].tolist(),
                }
                for item in features
            ]
        if all("hidden_state" in item for item in features):
            assert all("target" in item for item in features), (
                "target is required when hidden_state is provided"
            )
            if self.sp_degree > 1:  # USP mode
                batch["hidden_state"] = torch.cat(
                    [item["hidden_state"] for item in features]
                )
            else:
                batch["hidden_state"] = torch.cat(
                    [
                        self.paddingtensor(item["hidden_state"], max_length)
                        for item in features
                    ]
                )
            batch["target"] = torch.cat(
                [self.paddingtensor(item["target"], max_length) for item in features]
            )
        return batch
