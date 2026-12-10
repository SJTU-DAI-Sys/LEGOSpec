"""Qwen4 native SGLang attention-input capture and teacher semantics."""

from .base import TargetModelAdapter


class Qwen4TargetAdapter(TargetModelAdapter):
    captures_final_layer = True
    context_feature_contract = "attention_input_after_gated_mixing"

    def draft_config_values(self):
        values = super().draft_config_values()
        values["context_feature_contract"] = self.context_feature_contract
        return values

    def configure_backend(self, backend, kwargs):
        if backend != "sglang":
            raise ValueError("Qwen4 targets require the SGLang backend")
        kwargs["attention_backend"] = "triton"
        kwargs["disable_shared_experts_fusion"] = True
        kwargs.setdefault("ple_offload_embedding", True)

    def configure_capture(self, model, layer_ids):
        model.set_dflux_layers_to_capture(layer_ids)

    def sglang_components(self, model):
        return model.model.embed_tokens, model.lm_head
