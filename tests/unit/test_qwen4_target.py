"""Qwen4 context locations and generation request semantics."""

import json
from types import SimpleNamespace

import pytest
import torch

from legospec.modeling.config_utils import load_text_model_config
from legospec.modeling.target.adapters.base import get_model_adapter
from legospec.modeling.target.adapters.qwen4 import Qwen4TargetAdapter
from scripts.data.regenerate_train_data import parse_args, query_kwargs


def test_qwen4_metadata_keeps_native_identity_and_dense_draft_width(tmp_path):
    config = {
        "model_type": "qwen4_moe",
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    cfg = load_text_model_config(str(tmp_path))
    assert cfg.hidden_size == 2048
    assert cfg.target_source_model_type == "qwen4_moe"
    adapter = get_model_adapter(cfg)
    assert isinstance(adapter, Qwen4TargetAdapter)
    assert adapter.context_feature_contract == "attention_input_after_gated_mixing"
    captured = []
    model = SimpleNamespace(
        set_dflux_layers_to_capture=lambda ids: captured.append(ids)
    )
    adapter.install_capture(model, [1, 9, 39])
    assert captured == [[1, 9, 39]]
    assert adapter._capture_handles == []
    options = {}
    adapter.configure_backend("sglang", options)
    assert options["ple_offload_embedding"] is True
    with pytest.raises(ValueError, match="SGLang"):
        adapter.configure_backend("hf", {})


def test_generation_keeps_distinct_penalties_and_thinking_budget():
    args = parse_args(
        [
            "--model",
            "Qwen4",
            "--input-file-path",
            "prompts.jsonl",
            "--server-address",
            "localhost:30000",
            "--temperature",
            "1",
            "--top-p",
            "0.95",
            "--top-k",
            "20",
            "--min-p",
            "0",
            "--presence-penalty",
            "0",
            "--repetition-penalty",
            "1",
            "--enable-thinking",
            "--keep-special-tokens",
            "--reasoning-effort",
            "high",
            "--max-tokens",
            "8192",
        ]
    )
    request = query_kwargs(args, [{"role": "user", "content": "test"}])
    assert request["extra_body"]["skip_special_tokens"] is False
    assert request["presence_penalty"] == 0
    assert request["extra_body"]["repetition_penalty"] == 1
    assert request["extra_body"]["min_p"] == 0
    assert request["extra_body"]["top_k"] == 20
    assert request["temperature"] == 1
    assert request["top_p"] == 0.95
    assert request["max_tokens"] == 8192
    assert request["extra_body"]["chat_template_kwargs"] == {
        "enable_thinking": True,
        "reasoning_effort": "high",
        "preserve_thinking": True,
    }


def test_native_capture_snapshots_the_actual_attention_mixture():
    from sglang.srt.models.qwen4_exp import Qwen4ExpLayerExtensionMixin

    mixed = torch.randn(3, 8)
    wide = torch.randn(3, 32)
    residual = (wide, wide + 1)
    layer = SimpleNamespace(
        hc_count=4,
        hidden_size=8,
        ple=None,
        _capture_attn_mixed=True,
        attn_hyper_connection=SimpleNamespace(mix=lambda value: (mixed, residual)),
    )
    got, saved_residual = Qwen4ExpLayerExtensionMixin._prepare_qwen4_exp_attn(
        layer,
        wide,
        None,
        None,
        ple_batch=None,
    )
    assert got is mixed
    assert saved_residual is residual
    torch.testing.assert_close(layer._attn_mixed_hidden_states, mixed)
    mixed.zero_()
    assert layer._attn_mixed_hidden_states.count_nonzero().item() == 24


def test_native_qwen4_config_maps_nested_types_and_preserves_attention(tmp_path):
    from sglang.srt.utils.hf_transformers.config import get_config

    values = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        },
        "vision_config": {"model_type": "qwen4_moe_vision"},
    }
    (tmp_path / "config.json").write_text(json.dumps(values))
    native = get_config(str(tmp_path), trust_remote_code=False)
    assert native.model_type == "qwen4_exp"
    assert native.text_config.model_type == "qwen4_exp_text"
    assert native.text_config.layers_block_type == ["linear_attention"] * 3 + [
        "attention"
    ]
    assert native.text_config.hidden_size == 2048


@pytest.mark.parametrize(
    "content,thinking", [("answer", "reasoning"), (None, "truncated reasoning")]
)
def test_generation_preserves_budgeted_reasoning_and_usage(
    monkeypatch, content, thinking
):
    from unittest.mock import MagicMock
    import openai
    from scripts.data.regenerate_train_data import regenerate_record

    args = parse_args(
        [
            "--model",
            "Qwen4",
            "--input-file-path",
            "prompts.jsonl",
            "--server-address",
            "localhost:30000",
            "--is-reasoning-model",
            "--reasoning-effort",
            "high",
            "--max-tokens",
            "8192",
        ]
    )
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, reasoning_content=thinking),
                finish_reason="length",
            )
        ],
        usage=SimpleNamespace(model_dump=lambda: {"completion_tokens": 8192}),
    )
    client = MagicMock()
    client.__enter__.return_value.chat.completions.create.return_value = response
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: client)
    result = regenerate_record(
        args,
        "http://localhost:30000",
        {
            "id": "test",
            "source": "fixture",
            "category": None,
            "conversations": [{"role": "user", "content": "test"}],
        },
    )
    assistant = result["conversations"][-1]
    assert assistant["content"] == (content or "")
    assert assistant["reasoning_content"] == thinking
    assert assistant["finish_reason"] == "length"
    assert assistant["usage"]["completion_tokens"] == 8192

def test_native_capture_packs_directly_and_honors_capture_hidden_mode():
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
    from sglang.srt.models.qwen4_exp import (
        Qwen4ExpForConditionalGeneration,
        Qwen4ExpLayerExtensionMixin,
        Qwen4ExpVLModel,
    )

    class StubLayer:
        ple = None
        hc_count = 2
        hidden_size = 4

        def __init__(self, offset):
            self.offset = offset
            self._capture_attn_mixed = False
            self._dflux_capture_slots = []
            self._attn_mixed_hidden_states = None
            self.attn_hyper_connection = SimpleNamespace(
                mix=lambda h: (h[:, :4] + self.offset, (h, h))
            )

        def __call__(self, *, hidden_states, residual, forward_batch, ple_batch=None, dflux_capture=None, **_):
            mixed, res = Qwen4ExpLayerExtensionMixin._prepare_qwen4_exp_attn(
                self, hidden_states, residual, forward_batch,
                ple_batch=ple_batch, dflux_capture=dflux_capture,
            )
            return torch.cat([mixed, mixed], dim=-1), res

    vl = object.__new__(Qwen4ExpVLModel)
    torch.nn.Module.__init__(vl)
    vl.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    vl.embed_tokens = lambda ids: torch.arange(ids.numel() * 4, dtype=torch.float32).view(-1, 4)
    vl.has_ple = False
    vl.ple_ngram_size = None
    vl.ple_ngram_eos_token_id = None
    vl._start_layer = 0
    vl._end_layer = 3
    vl.layers = [StubLayer(10.0), StubLayer(20.0), StubLayer(30.0)]
    vl.hyper_connection_mixer = SimpleNamespace(mix=lambda h: (h[:, :4] + 100.0, None))
    vl._dflux_capture_layer_ids = []
    vl._last_dflux_hidden_states = None
    vl.last_hc_hidden_states = None

    cg = object.__new__(Qwen4ExpForConditionalGeneration)
    torch.nn.Module.__init__(cg)
    cg.model = vl
    cg.pp_group = vl.pp_group
    cg.set_dflux_layers_to_capture([2, 0])

    assert cg.capture_aux_hidden_states is True
    ids = torch.tensor([0, 1])

    # CaptureHiddenMode.NULL skips capture completely.
    null_batch = SimpleNamespace(
        input_ids=ids,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        mm_input_embeds=None,
    )
    final_null, aux_null = vl.forward(ids, ids, null_batch)
    assert aux_null is None
    assert all(layer._attn_mixed_hidden_states is None for layer in vl.layers)

    # CaptureHiddenMode.FULL packs directly into one [tokens, K * hidden] tensor in requested order.
    full_batch = SimpleNamespace(
        input_ids=ids,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        mm_input_embeds=None,
    )
    final_full, aux_full = vl.forward(ids, ids, full_batch)
    base = vl.embed_tokens(ids)
    expected_layer0 = base + 10.0
    expected_layer2 = base + 60.0
    assert aux_full.shape == (2, 8)
    torch.testing.assert_close(aux_full[:, :4], expected_layer2)
    torch.testing.assert_close(aux_full[:, 4:], expected_layer0)
    torch.testing.assert_close(final_full, expected_layer2 + 100.0)
    assert all(layer._attn_mixed_hidden_states is None for layer in vl.layers)
