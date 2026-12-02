# coding=utf-8
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in HuggingFace Transformers.
# Portions of this code are adapted from:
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

"""Build online JSON and cached-hidden training loaders and collators."""

from __future__ import annotations

import hashlib
import math
import os
import random
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
from datasets import Dataset
from torch.utils.data import DataLoader, DistributedSampler, Sampler

from legospec.data import (
    RegenFullCollator,
    RegenFullDataset,
    build_training_dataset,
    load_hidden_cache_manifest,
)
from legospec.data.dataset import (
    DataCollatorWithPadding,
    VlmDataCollatorWithPadding,
    load_training_json,
)
from legospec.data.multimodal import load_image_processor
from legospec.distributed import get_dp_group, get_draft_sp_group, get_sp_ulysses_group
from legospec.modeling.config_utils import load_text_model_config
from legospec.training.target.setup import required_hidden_layer_ids


def _build_processed_dataset(
    args,
    tokenizer,
    *,
    train_data_path: str,
    cache_namespace: str,
    num_proc: Optional[int] = None,
):
    columns = getattr(args, "train_data_columns", None)
    multimodal = getattr(args, "multimodal", False)
    processor = (
        load_image_processor(
            args.target_model_path,
            trust_remote_code=args.trust_remote_code,
        )
        if multimodal
        else None
    )
    raw_dataset = load_training_json(
        train_data_path,
        columns=columns,
        multimodal=multimodal,
        cache_dir=os.path.join(args.cache_dir, cache_namespace, "raw_dataset"),
    )
    columns_key = f"-columns={columns!r}" if columns is not None else ""
    if multimodal:
        columns_key += f"-multimodal={raw_dataset._fingerprint}"
    cache_key = hashlib.md5(
        f"{train_data_path}-{args.max_length}-{args.chat_template}-{args.target_model_path}-preformatted={args.is_preformatted}{columns_key}".encode()
    ).hexdigest()
    dataset = build_training_dataset(
        dataset=raw_dataset,
        tokenizer=tokenizer,
        multimodal=multimodal,
        processor=processor,
        chat_template=args.chat_template,
        max_length=args.max_length,
        is_preformatted=args.is_preformatted,
        cache_dir=os.path.join(args.cache_dir, cache_namespace, "processed_dataset"),
        cache_key=cache_key,
        num_proc=args.build_dataset_num_proc if num_proc is None else int(num_proc),
        capture_errors=multimodal,
    )
    if multimodal:
        import json

        errors = {
            item["values"]: item["counts"]
            for item in dataset.data.column("preprocessing_error").value_counts().to_pylist()
        }
        unexpected = {
            error: count for error, count in errors.items()
            if error and not error.startswith("ValueError: Expanded multimodal dialogue has ")
        }
        if unexpected:
            raise ValueError(f"Multimodal preprocessing failed: {unexpected}")
        report = {
            "source": train_data_path,
            "max_length": args.max_length,
            "raw_rows": len(dataset),
            "kept_rows": errors.get("", 0),
            "excluded_over_length": sum(count for error, count in errors.items() if error),
            "errors": {error: count for error, count in errors.items() if error},
        }
        report_path = Path(args.cache_dir) / cache_namespace / f"preprocessing_{cache_key}.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Multimodal preprocessing: {report_path}: {report['kept_rows']}/{report['raw_rows']} kept")
        dataset = dataset.filter(
            lambda errors: [not error for error in errors],
            input_columns=["preprocessing_error"],
            batched=True,
        )
    return dataset


def _has_valid_anchor_supervision(value, *, block_size: int) -> bool:
    """Match the anchor sampler's per-example supervision requirements."""
    loss_mask = torch.as_tensor(value["loss_mask"]).reshape(-1)
    minimum = 2 * int(block_size)
    if int(loss_mask.sum().item()) < minimum:
        return False
    max_anchor = int(loss_mask.numel()) - int(block_size)
    if max_anchor < 0:
        return False
    return bool((loss_mask > 0.5).unfold(0, int(block_size), 1).all(-1).any().item())


def _prepare_dataloader(args, dataset, *, train_data_path: str):
    minimum = 2 * int(args.block_size)
    dataset = dataset.filter(
        _has_valid_anchor_supervision,
        fn_kwargs={"block_size": int(args.block_size)},
        num_proc=args.build_dataset_num_proc,
        desc=f"Filtering examples with at least {minimum} labels and one trainable anchor",
    )
    dataloader = prepare_dp_dataloaders(
        dataset,
        args.batch_size,
        num_workers=args.dataloader_num_workers,
        prefetch_factor=args.dataloader_prefetch_factor,
        shuffle=True,
        process_group=get_dp_group(),
        pad_to_length=args.max_length if args.pad_to_max_length else None,
    )
    if len(dataloader) == 0:
        raise ValueError(
            f"Training dataset {train_data_path!r} has no full batches after filtering."
        )
    return dataloader


def build_train_dataloader(
    args,
    tokenizer,
    *,
    train_data_path: Optional[str] = None,
    cache_namespace: str = "single",
    num_proc: Optional[int] = None,
    required_layer_ids: Optional[set[int]] = None,
):
    if args.train_hidden_states_path:
        if train_data_path is not None:
            raise ValueError("online train_data_path cannot be used in offline mode")
        return build_hidden_cache_dataloader(
            args, tokenizer, required_layer_ids=set(required_layer_ids or ())
        )
    train_data_path = train_data_path or args.train_data_path
    if not train_data_path:
        raise ValueError("A training data path is required.")
    dataloader = None
    if dist.get_rank() == 0:
        dataset = _build_processed_dataset(
            args,
            tokenizer,
            train_data_path=train_data_path,
            cache_namespace=cache_namespace,
            num_proc=num_proc,
        )
        dataloader = _prepare_dataloader(
            args, dataset, train_data_path=train_data_path
        )
    # Publish supervision-filter indices before other ranks open their cache.
    dist.barrier()
    if dataloader is None:
        dataset = _build_processed_dataset(
            args,
            tokenizer,
            train_data_path=train_data_path,
            cache_namespace=cache_namespace,
            num_proc=num_proc,
        )
        dataloader = _prepare_dataloader(
            args, dataset, train_data_path=train_data_path
        )
    return dataloader


def build_validation_loader(args, tokenizer):
    """Replay the held-out set on each TP replica; count each sample only once."""
    dataset = None
    if dist.get_rank() == 0:
        dataset = _build_processed_dataset(
            args,
            tokenizer,
            train_data_path=args.val_data_path,
            cache_namespace="validation",
            num_proc=1,
        )
    dist.barrier()
    if dataset is None:
        dataset = _build_processed_dataset(
            args,
            tokenizer,
            train_data_path=args.val_data_path,
            cache_namespace="validation",
            num_proc=1,
        )
    if not len(dataset):
        raise ValueError("Validation dataset is empty")
    if not all(
        _has_valid_anchor_supervision(row, block_size=args.block_size)
        for row in dataset
    ):
        raise ValueError("Each validation example must have trainable assistant labels")
    collator = DataCollatorWithPadding(
        pad_to_length=args.max_length if args.pad_to_max_length else None,
        sp_degree=dist.get_world_size(get_draft_sp_group()),
        ulysses_degree=dist.get_world_size(get_sp_ulysses_group()),
    )

    def collate(rows):
        count = len(rows)
        if args.shard_draft_by_tp:
            rows = rows + [rows[-1]] * (args.batch_size - count)
        batch = collator(rows)
        batch["_validation_keep"] = torch.arange(len(rows)) < count
        batch["_anchor_epoch"] = 0
        return batch

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
        drop_last=False,
        generator=torch.Generator().manual_seed(args.seed),
    )


def build_hidden_cache_dataloader(args, tokenizer, *, required_layer_ids: set[int]):
    target_config = load_text_model_config(
        args.target_model_path, trust_remote_code=args.trust_remote_code
    )
    verify = bool(getattr(args, "verify_hidden_cache_checksums", False)) and (
        not dist.is_initialized() or dist.get_rank() == 0
    )
    manifest = load_hidden_cache_manifest(
        args.train_hidden_states_path,
        target_model=args.target_model_path,
        num_hidden_layers=int(target_config.num_hidden_layers),
        hidden_size=int(target_config.hidden_size),
        required_layer_ids=required_layer_ids,
        max_length=int(args.max_length),
        verify_checksums=verify,
    )
    if dist.is_initialized():
        dist.barrier()
        if not verify:
            manifest = load_hidden_cache_manifest(
                args.train_hidden_states_path,
                target_model=args.target_model_path,
                num_hidden_layers=int(target_config.num_hidden_layers),
                hidden_size=int(target_config.hidden_size),
                required_layer_ids=required_layer_ids,
                max_length=int(args.max_length),
                verify_checksums=False,
            )
    dataset = RegenFullDataset(
        args.train_hidden_states_path,
        manifest,
        required_layer_ids=required_layer_ids,
        max_length=args.max_length,
        validation_mode=getattr(args, "hidden_cache_validation", "per-read"),
        audit_path=getattr(args, "hidden_cache_audit", None),
        selective_read=getattr(args, "hidden_cache_selective_read", True),
    )
    valid_indices = dataset.eligible_indices(
        block_size=args.block_size,
        complete_blocks=getattr(args, "complete_blocks", False),
    )
    process_group = get_dp_group()
    sampler = ShardAwareDistributedSampler(
        dataset,
        valid_indices,
        num_replicas=dist.get_world_size(process_group),
        rank=dist.get_rank(process_group),
        shuffle=True,
        seed=args.seed,
    )
    if args.dataloader_num_workers == 0:
        prefetch_factor = None
    else:
        prefetch_factor = int(getattr(args, "dataloader_prefetch_factor", 2))
        if prefetch_factor < 1:
            raise ValueError("dataloader-prefetch-factor must be positive")
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.dataloader_num_workers,
        prefetch_factor=prefetch_factor,
        pin_memory=True,
        persistent_workers=args.dataloader_num_workers > 0,
        collate_fn=RegenFullCollator(
            tokenizer.pad_token_id or 0,
            args.max_length if args.pad_to_max_length else None,
        ),
        drop_last=True,
    )
    if len(dataloader) == 0:
        raise ValueError(
            f"Training cache {args.train_hidden_states_path!r} has no full batches after filtering."
        )
    return dataloader


class FixedCollator:
    def __init__(self, max_length: int, pad_token_id: int):
        self.max_length = int(max_length)
        self.pad_token_id = int(pad_token_id)

    def _pad(self, value, *, fill=0, dtype=None):
        value = torch.as_tensor(value).reshape(-1)[: self.max_length]
        output = torch.full((self.max_length,), fill, dtype=dtype or value.dtype)
        output[: value.numel()].copy_(value.to(output.dtype))
        return output

    def __call__(self, features):
        return {
            "input_ids": torch.stack(
                [
                    self._pad(row["input_ids"], fill=self.pad_token_id)
                    for row in features
                ]
            ),
            "attention_mask": torch.stack(
                [self._pad(row["attention_mask"], fill=0) for row in features]
            ),
            "loss_mask": torch.stack(
                [
                    self._pad(row["loss_mask"], fill=0, dtype=torch.float32)
                    for row in features
                ]
            ),
        }


def _build_target_loader(args, tokenizer, topology):
    dataset = None
    if topology.rank == 0:
        dataset = _build_processed_dataset(
            args,
            tokenizer,
            train_data_path=args.train_data_path,
            cache_namespace="disaggregate",
            num_proc=args.build_dataset_num_proc,
        )
        dataset = dataset.filter(
            _has_valid_anchor_supervision,
            fn_kwargs={"block_size": int(args.block_size)},
        )
    dist.barrier()
    if topology.is_target_leader and topology.rank != 0:
        dataset = _build_processed_dataset(
            args,
            tokenizer,
            train_data_path=args.train_data_path,
            cache_namespace="disaggregate",
            num_proc=args.build_dataset_num_proc,
        )
        dataset = dataset.filter(
            _has_valid_anchor_supervision,
            fn_kwargs={"block_size": int(args.block_size)},
        )
    dataset_size = torch.tensor(
        [len(dataset) if topology.rank == 0 else 0], device="cuda", dtype=torch.long
    )
    dist.broadcast(dataset_size, src=0)
    producers_total = topology.nnodes * topology.target_replicas_per_node
    local_batch_size = int(args.node_batch_size) // topology.target_replicas_per_node
    steps_per_epoch = int(dataset_size.item()) // (producers_total * local_batch_size)
    if steps_per_epoch <= 0:
        raise ValueError("dataset is too small for one disaggregated global batch")
    dataloader = None
    if topology.is_target_leader:
        producer_rank = topology.node_rank * topology.target_replicas_per_node + int(
            topology.target_replica_local_rank
        )
        sampler = DistributedSampler(
            dataset,
            num_replicas=producers_total,
            rank=producer_rank,
            shuffle=True,
            drop_last=True,
        )
        dataloader = DataLoader(
            dataset,
            batch_size=local_batch_size,
            sampler=sampler,
            num_workers=args.dataloader_num_workers,
            collate_fn=FixedCollator(
                args.max_length, tokenizer.pad_token_id or tokenizer.eos_token_id or 0
            ),
            drop_last=True,
            prefetch_factor=2 if args.dataloader_num_workers else None,
        )
    return (dataloader, steps_per_epoch)


def build_feature_dataloader(args, tokenizer, draft, algorithm: str):
    required_layer_ids = required_hidden_layer_ids([draft])
    if args.require_target_last_hidden:
        required_layer_ids.add(int(draft.config.num_target_layers) - 1)
    return build_train_dataloader(
        args,
        tokenizer,
        train_data_path=args.train_data_path,
        cache_namespace=algorithm,
        num_proc=args.build_dataset_num_proc,
        required_layer_ids=required_layer_ids,
    )


def build_loader(session, tokenizer):
    return build_feature_dataloader(
        session.args, tokenizer, session.draft, "composable"
    )


def prepare_dp_dataloaders(
    dataset: Dataset,
    batch_size: int,
    num_workers: int = 4,
    process_group: Optional[dist.ProcessGroup] = None,
    pin_memory: Optional[bool] = False,
    shuffle: Optional[bool] = False,
    is_vlm: Optional[bool] = False,
    prefetch_factor: Optional[int] = 2,
    pad_to_length: Optional[int] = None,
    **dataloader_kwargs,
) -> DataLoader:
    """
    Prepare dataloader for distributed data parallel training.

    Args:
        dataset: The dataset to load data from.
        batch_size: The batch size for each GPU.
        num_workers: The number of workers for data loading.
        process_group: The process group for distributed training.
        pin_memory: Whether to pin memory for data loading.
        shuffle: Whether to shuffle the dataset.
        is_vlm: Whether the dataset is a vision-language model dataset.
        **dataloader_kwargs: Additional keyword arguments for the DataLoader.

    Returns:
        A DataLoader for the dataset.
    """
    world_size = dist.get_world_size(process_group)
    rank = dist.get_rank(process_group)
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=shuffle
    )
    if is_vlm:
        datacollator_cls = VlmDataCollatorWithPadding
    else:
        datacollator_cls = DataCollatorWithPadding

    if num_workers == 0:
        prefetch_factor = None

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
        collate_fn=(
            datacollator_cls(
                pad_to_length=pad_to_length,
                sp_degree=dist.get_world_size(get_draft_sp_group()),
                ulysses_degree=dist.get_world_size(get_sp_ulysses_group()),
            )
            if datacollator_cls is DataCollatorWithPadding
            else datacollator_cls()
        ),
        drop_last=True,
        **dataloader_kwargs,
    )
    return dataloader


class ShardAwareDistributedSampler(Sampler[int]):
    """Shuffle shards and their members; keep each shard grouped for locality."""

    ORDER_VERSION = 2

    def __init__(
        self,
        dataset: RegenFullDataset,
        eligible_indices: list[int],
        *,
        num_replicas: int,
        rank: int,
        shuffle: bool = True,
        seed: int = 0,
    ) -> None:
        if num_replicas <= 0 or rank < 0 or rank >= num_replicas:
            raise ValueError("invalid distributed sampler rank configuration")
        self.dataset = dataset
        self.eligible_indices = list(eligible_indices)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0
        self.num_samples = math.ceil(len(self.eligible_indices) / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _global_indices(self) -> list[int]:
        groups: dict[Path, list[int]] = {}
        for index in self.eligible_indices:
            groups.setdefault(self.dataset.shard_key(index), []).append(index)
        shard_keys = list(groups)
        if self.shuffle:
            generator = random.Random(self.seed + self.epoch)
            generator.shuffle(shard_keys)
            for key in shard_keys:
                generator.shuffle(groups[key])
        values = [index for key in shard_keys for index in groups[key]]
        if values and len(values) < self.total_size:
            values += [
                values[index % len(values)]
                for index in range(self.total_size - len(values))
            ]
        return values

    def __iter__(self):
        values = self._global_indices()
        start = self.rank * self.num_samples
        return iter(values[start : start + self.num_samples])
