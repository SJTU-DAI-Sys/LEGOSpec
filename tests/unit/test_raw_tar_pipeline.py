"""Raw-tar durable commits, recovery and cache contract."""

import hashlib
import io
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from legospec.data.hidden_cache import (
    HiddenCacheError,
    RawSample,
    StreamTar,
    StreamTarSink,
    finalize,
    load_hidden_cache_manifest,
    load_raw,
)
from legospec.data.hidden_capture import metadata
from legospec.data.hidden_dataset import (
    RegenFullDataset,
    audit_hidden_cache,
    validate_audit,
)


class Metrics:
    def time(self, *args):
        return nullcontext()


def args(resume=False):
    return SimpleNamespace(
        resume=resume,
        tar_buffer_bytes=4096,
        tar_shard_bytes=1024,
        tar_commit_workers=1,
        tar_pending_commits=2,
    )


def sample(index):
    return dict(
        sample_index=index,
        input_ids=torch.arange(3),
        attention_mask=torch.ones(3, dtype=torch.long),
        loss_mask=torch.ones(3),
        hidden_states={0: torch.full((3, 4), index, dtype=torch.bfloat16)},
        final_hidden_state=torch.full((3, 4), index + 10, dtype=torch.bfloat16),
    )


@pytest.mark.parametrize("audit_workers", [1, 2])
def test_stream_commit_resume_and_manifest_roundtrip(tmp_path, audit_workers):
    identity = {"source": "fixture"}
    sink = StreamTarSink(args(), tmp_path, identity, 0, Metrics())
    for index in range(3):
        value = sample(index)
        sink.add(index, RawSample(value), metadata(value))
    sink.finish()
    assert sink.done == {0, 1, 2}
    resumed = StreamTarSink(args(True), tmp_path, identity, 0, Metrics())
    assert resumed.done == sink.done
    value = sample(3)
    resumed.add(3, RawSample(value), metadata(value))
    resumed.finish()
    manifest = finalize(
        tmp_path,
        identity,
        dict(
            save_mode="regen_full",
            target_model="fixture",
            num_hidden_layers=1,
            hidden_size=4,
            max_length=3,
            final_norm_layer_id=0,
            stored_hidden_layer_ids=[0],
        ),
        4,
        Metrics(),
    )
    for shard in manifest["shards"]:
        assert (
            shard["sha256"]
            == hashlib.sha256((tmp_path / shard["path"]).read_bytes()).hexdigest()
        )
    checked = load_hidden_cache_manifest(
        tmp_path,
        target_model="fixture",
        required_layer_ids={0},
        max_length=3,
    )
    dataset = RegenFullDataset(tmp_path, checked, required_layer_ids={0}, max_length=3)
    try:
        for index in range(4):
            actual = dataset[index]
            torch.testing.assert_close(
                actual["hidden_states"][0], sample(index)["hidden_states"][0]
            )
            torch.testing.assert_close(
                actual["final_hidden_state"], sample(index)["final_hidden_state"]
            )
    finally:
        dataset.close()

    receipt = tmp_path / "audit.json"
    audit_hidden_cache(tmp_path, receipt, workers=audit_workers)
    audited = RegenFullDataset(
        tmp_path,
        checked,
        required_layer_ids={0},
        max_length=2,
        validation_mode="audited",
        audit_path=receipt,
    )
    try:
        torch.testing.assert_close(
            audited[3]["hidden_states"][0], sample(3)["hidden_states"][0][:2]
        )
    finally:
        audited.close()
    shard_path = tmp_path / manifest["shards"][0]["path"]
    with shard_path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        validate_audit(tmp_path, manifest, receipt, {0})


def test_async_commit_errors_reach_finish(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("commit failure")

    monkeypatch.setattr(StreamTar, "publish", fail)
    sink = StreamTarSink(args(), tmp_path, {}, 0, Metrics())
    value = sample(0)
    sink.add(0, RawSample(value), metadata(value))
    with pytest.raises(OSError, match="commit failure"):
        sink.finish()
    assert not (tmp_path / "manifest.json").exists()


def test_missing_hidden_layers_fail_at_boundary(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "target_model": "fixture",
                "max_length": 3,
                "final_norm_layer_id": 1,
                "stored_hidden_layer_ids": [1],
                "shards": [],
            }
        )
    )
    with pytest.raises(HiddenCacheError, match=r"missing required hidden layers \[0\]"):
        load_hidden_cache_manifest(
            tmp_path,
            target_model="fixture",
            required_layer_ids={0, 1},
            max_length=3,
        )


def test_raw_short_read_cannot_become_zero_filled_training_data():
    encoded = RawSample(sample(0))
    data = encoded.header + b"".join(bytes(part) for part in encoded.parts)
    with pytest.raises(ValueError, match="Truncated raw tensor"):
        load_raw(io.BytesIO(data[:-1]), 0, len(data))


def test_hidden_cache_rejects_wrong_target_before_reading_shards(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"target_model": "other"}))
    with pytest.raises(HiddenCacheError, match="does not match training target"):
        load_hidden_cache_manifest(
            tmp_path, target_model="fixture", required_layer_ids={0}, max_length=3
        )


@pytest.mark.parametrize("corruption", ["broadcast_mask", "nonfinite_hidden"])
def test_hidden_dataset_retains_semantic_checks(tmp_path, monkeypatch, corruption):
    dataset = RegenFullDataset(
        tmp_path,
        {"final_norm_layer_id": 0, "hidden_size": 4, "shards": []},
        required_layer_ids={0},
        max_length=3,
    )
    payload = sample(0)
    if corruption == "broadcast_mask":
        payload["loss_mask"] = torch.ones(1)
        message = "token and mask shapes do not match"
    else:
        payload["hidden_states"][0][0, 0] = float("nan")
        message = "contains NaN or Inf"
    monkeypatch.setattr(dataset, "_load_payload", lambda _: payload)
    try:
        with pytest.raises(HiddenCacheError, match=message):
            dataset[0]
    finally:
        dataset.close()
