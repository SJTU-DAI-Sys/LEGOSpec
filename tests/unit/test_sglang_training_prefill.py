from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from legospec.modeling.target.sglang import SGLangTrainingTargetModel


@pytest.mark.parametrize("return_logits", [False, True])
def test_sglang_prefill_trims_suffix_and_preserves_causal_positions(return_logits):
    ids = torch.tensor([[2, 3, 0, 0], [4, 0, 5, 0], [1, 4, 1, 2]])
    attention = torch.tensor([[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]])
    loss = torch.tensor([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]])

    def capture(records):
        tokens = [record["input_ids"].tolist() for record in records]
        assert tokens == [[2, 3], [4, 0, 5], [1, 4, 1, 2]]
        causal = torch.cat(
            [torch.tensor(row).float().cumsum(0)[:, None] for row in tokens]
        )
        return SimpleNamespace(
            hidden_states={0: causal, 2: causal + 10},
            final_hidden_state=causal + 20,
            token_offsets=[0, 2, 5, 9],
        )

    engine = SimpleNamespace(layer_ids=[0, 2], generate_capture_data=capture)
    backend = SGLangTrainingTargetModel(SimpleNamespace(), adapter=None, engine=engine)
    head = lambda hidden: torch.cat((hidden, -hidden), dim=-1)
    with patch.object(
        backend, "build_shared_components", return_value=SimpleNamespace(lm_head=head)
    ):
        output = backend.generate_training_data(ids, attention, loss, return_logits)

    kept = torch.tensor(
        [[True, True, False, False], [True, True, True, False], [True] * 4]
    )
    expected = ids.float().cumsum(1).unsqueeze(-1)
    torch.testing.assert_close(
        output.hidden_states[0], expected.masked_fill(~kept[..., None], 0)
    )
    torch.testing.assert_close(
        output.hidden_states[2], (expected + 10).masked_fill(~kept[..., None], 0)
    )
    torch.testing.assert_close(
        output.final_hidden_state, (expected + 20).masked_fill(~kept[..., None], 0)
    )
    torch.testing.assert_close(output.input_ids, ids)
    torch.testing.assert_close(output.attention_mask, attention)
    torch.testing.assert_close(output.loss_mask, loss)
    if return_logits:
        logits = torch.cat((expected + 20, -expected - 20), dim=-1)
        torch.testing.assert_close(
            output.logits, logits.masked_fill(~kept[..., None], 0)
        )
    else:
        assert output.logits is None


@pytest.mark.parametrize("gpu_id", [0, 3, 7])
def test_native_capture_binds_multimodal_processor_to_runner_gpu(monkeypatch, gpu_id):
    pytest.importorskip("sglang")
    from unittest.mock import Mock

    from sglang.srt.managers import mm_schedule, multimodal_processor, tokenizer_manager

    from legospec.modeling.target.sglang_backend import capture

    monkeypatch.setenv("MASTER_PORT", "29762")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: gpu_id)
    monkeypatch.setattr(capture, "get_tp_group", lambda: None)
    monkeypatch.setattr(capture.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(capture.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(
        capture,
        "ServerArgs",
        lambda **kwargs: SimpleNamespace(**({"base_gpu_id": 0} | kwargs)),
    )
    model_config = SimpleNamespace(is_multimodal=True, hf_config=SimpleNamespace())
    monkeypatch.setattr(
        capture,
        "ModelConfig",
        SimpleNamespace(from_server_args=lambda args: model_config),
    )
    monkeypatch.setattr(capture, "publish", Mock())
    monkeypatch.setattr(capture, "SpawnRanks", SimpleNamespace)
    monkeypatch.setattr(capture, "initialize_target_parallel", Mock())
    monkeypatch.setattr(capture.bootstrap, "init_layer_runtime", Mock())
    monkeypatch.setattr(
        capture,
        "ModelRunner",
        lambda **kwargs: SimpleNamespace(
            **kwargs,
            model=torch.nn.Linear(1, 1),
            device="cpu",
            req_to_token_pool=object(),
            token_to_kv_pool_allocator=object(),
            alloc_memory_pool=Mock(),
            init_attention_backends=Mock(),
            init_cuda_graphs=Mock(),
        ),
    )
    monkeypatch.setattr(capture, "FutureMap", SimpleNamespace)
    monkeypatch.setattr(capture, "CacheInitParams", SimpleNamespace)
    monkeypatch.setattr(capture, "RadixCache", lambda params: params)
    monkeypatch.setattr(capture, "get_schedule", lambda: SimpleNamespace(page_size=1))
    monkeypatch.setattr(multimodal_processor, "import_processors", Mock())
    monkeypatch.setattr(
        multimodal_processor,
        "get_mm_processor",
        lambda config, args, *unused, **kwargs: SimpleNamespace(
            device=f"cuda:{args.base_gpu_id}"
        ),
    )
    monkeypatch.setattr(tokenizer_manager, "get_processor_wrapper", lambda: None)
    monkeypatch.setattr(mm_schedule, "init_mm_embedding_cache", Mock())

    engine = capture.NativeCapture(
        "test-target",
        capture_layer_ids=[0],
        hidden_size=1,
        adapter=SimpleNamespace(install_capture=Mock()),
        multimodal=True,
    )
    try:
        assert engine.runner.gpu_id == gpu_id
        assert engine.runner.server_args.base_gpu_id == gpu_id
        assert engine.mm_processor.device == f"cuda:{gpu_id}"
    finally:
        engine.mm_loop.close()
