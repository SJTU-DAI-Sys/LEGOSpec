"""GLM capture semantics: normalized native attention inputs, with zero-based IDs."""

import json
from types import SimpleNamespace as NS

import pytest
import torch

from legospec.modeling.config_utils import load_text_model_config
from legospec.modeling.target.adapters.base import get_model_adapter
from legospec.modeling.target.adapters.glm5_next import Glm5NextTargetAdapter


def test_glm_metadata_normalizes_mla_without_zero_head_dim(tmp_path):
    values = {
        "model_type": "glm5_next",
        "text_config": {
            "model_type": "glm5_next_text",
            "hidden_size": 4096,
            "head_dim": 0,
            "vocab_size": 154880,
            "num_hidden_layers": 45,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "intermediate_size": 12288,
            "rms_norm_eps": 1e-5,
            "eos_token_id": [154820, 154827, 154829],
            "layer_types": ["linear_attention"] * 45,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(values))
    cfg = load_text_model_config(str(tmp_path))
    assert cfg.head_dim == 64
    assert cfg.hidden_size == 4096 and cfg.num_hidden_layers == 45
    assert cfg.layer_types == ["full_attention"] * 45
    assert cfg.target_source_model_type == "glm5_next"
    assert cfg.eos_token_id == [154820, 154827, 154829]
    assert cfg.context_feature_contract == "attention_input_after_mhc_rmsnorm"
    assert isinstance(get_model_adapter(cfg), Glm5NextTargetAdapter)
    assert isinstance(get_model_adapter(values), Glm5NextTargetAdapter)


def test_glm_adapter_requires_native_hook_and_preserves_backend_options():
    adapter = Glm5NextTargetAdapter()
    calls = []
    adapter.install_capture(
        NS(set_dflux_layers_to_capture=lambda ids: calls.append(ids)), [0, 8, 44]
    )
    assert calls == [[0, 8, 44]] and not adapter._capture_handles
    with pytest.raises(RuntimeError, match="normalized attention-input"):
        adapter.install_capture(NS(set_dflash_layers_to_capture=lambda _: None), [1])
    options = {"attention_backend": "flashmla_sparse"}
    adapter.configure_backend("sglang", options)
    assert options == {"attention_backend": "flashmla_sparse"}
    with pytest.raises(ValueError, match="SGLang"):
        adapter.configure_backend("hf", {})


@pytest.mark.parametrize("ids", [[-1], [45], [1, 1], [True]])
def test_native_glm_rejects_bad_layer_ids(ids):
    from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration as Model

    model = NS(
        config=NS(num_hidden_layers=45),
        pp_group=NS(is_first_rank=True, is_last_rank=True),
        model=NS(),
    )
    with pytest.raises(ValueError, match="zero-based"):
        Model.set_dflux_layers_to_capture(model, ids)


def test_capture_is_exactly_the_tensor_consumed_by_attention():
    from sglang.srt.models.glm5_next import Glm5NextDecoderLayer as Layer

    torch.manual_seed(42)
    streams = torch.randn(3, 4, 8)
    gates = torch.softmax(torch.randn(3, 4), dim=-1)
    mixed = (streams * gates[..., None]).sum(dim=1)
    norm_weight = torch.linspace(0.5, 1.5, 8)
    normalized = (
        mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + 1e-5) * norm_weight
    )
    captured = []
    consumed = []

    class Done(Exception):
        pass

    def attention(**kwargs):
        consumed.append(kwargs["hidden_states"].clone())
        raise Done

    boundary = NS(
        prepare=lambda *a, **k: normalized, input_on_attention_tp_slices=False
    )
    layer = NS(attn_boundary=boundary, self_attn=attention)
    with pytest.raises(Done):
        Layer.forward(
            layer,
            torch.arange(3),
            streams.flatten(1),
            NS(),
            attention_input_capture=lambda x: captured.append(x.clone()),
        )
    torch.testing.assert_close(captured[0], consumed[0], rtol=0, atol=0)
    assert not torch.allclose(captured[0], streams.mean(1))
    assert not torch.allclose(captured[0], mixed)
    normalized.zero_()
    assert captured[0].count_nonzero() == 24


@pytest.mark.parametrize("enabled", [False, True])
def test_dflux_and_ordinary_dflash_select_different_native_hooks(enabled):
    from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
        configure_aux_hidden_state_capture,
    )

    calls = []
    model = NS(
        set_dflux_layers_to_capture=lambda ids: calls.append(("input", ids)),
        set_dflash_layers_to_capture=lambda ids: calls.append(("mean", ids)),
    )
    configure_aux_hidden_state_capture(
        model=model,
        eagle_use_aux_hidden_state=False,
        eagle_aux_hidden_state_layer_ids=None,
        dflash_use_aux_hidden_state=True,
        dflash_target_layer_ids=[1, 8, 43],
        is_dspark=False,
        is_dflux=enabled,
    )
    assert calls == [("input" if enabled else "mean", [1, 8, 43])]


@pytest.mark.parametrize("capture", [False, True])
def test_packed_capture_keeps_requested_order_final_layer_and_null_mode(
    monkeypatch, capture
):
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
    from sglang.srt.models import glm5_next as g

    monkeypatch.setattr(g, "BumpAllocator", lambda **_: None)
    monkeypatch.setattr(g, "check_cuda_graph_backend", lambda *a: True)
    monkeypatch.setattr(g.residual_batch, "start", lambda batch: None)
    monkeypatch.setattr(g.residual_batch, "complete_output", lambda x, b: x)
    monkeypatch.setattr(g.residual_batch, "norm", lambda x, b, n: x + 100)

    class Layer:
        def __init__(self, offset):
            self.offset = offset

        def __call__(
            self, positions, hidden, batch, *a, attention_input_capture=None, **kw
        ):
            actual = hidden + self.offset
            if attention_input_capture:
                attention_input_capture(actual)
            return actual, None

    model = object.__new__(g.Glm5NextModel)
    torch.nn.Module.__init__(model)
    model.pp_group = NS(is_first_rank=True, is_last_rank=True)
    model.start_layer = 0
    model.end_layer = 3
    model.first_k_dense_replace = 3
    model.embed_tokens = lambda ids: torch.arange(
        ids.numel() * 4, dtype=torch.float32
    ).view(-1, 4)
    model.layers = [Layer(10), Layer(20), Layer(30)]
    model.norm = None
    model.config = NS(hidden_size=4, mhc=True)
    model.layers_to_capture = []
    model.dflash_capture = False
    model.dflux_capture = True
    model._dflux_capture_layer_ids = [2, 0]
    batch = NS(
        can_run_tbo=False,
        capture_hidden_mode=CaptureHiddenMode.FULL
        if capture
        else CaptureHiddenMode.NULL,
        forward_mode=NS(is_idle=lambda: False),
    )
    ids = torch.tensor([0, 1])
    final, aux = model.forward(ids, ids, batch)
    base = model.embed_tokens(ids)
    torch.testing.assert_close(final, base + 160)
    if capture:
        torch.testing.assert_close(aux[:, :4], base + 60)
        torch.testing.assert_close(aux[:, 4:], base + 10)
    else:
        assert aux is None


def test_native_engine_defaults_allow_glm_hybrid_backend_and_page_geometry():
    import argparse

    from legospec.inference.sglang import add_arguments, engine_options

    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(
        ["--target-model", "glm-target", "--reasoning-effort", "max"]
    )
    options = engine_options(args, speculative=False)
    assert "attention_backend" not in options
    assert "page_size" not in options
    assert args.reasoning_effort == "max"
