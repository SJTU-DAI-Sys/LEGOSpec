"""GLM-5.3-Flash: capture the normalized input consumed by attention."""

from .base import TargetModelAdapter


class Glm5NextTargetAdapter(TargetModelAdapter):
    captures_final_layer = True
    context_feature_contract = "attention_input_after_mhc_rmsnorm"

    def draft_config_values(self):
        values = super().draft_config_values()
        values["context_feature_contract"] = self.context_feature_contract
        return values

    def configure_backend(self, backend, kwargs):
        if backend != "sglang":
            raise ValueError("GLM-5.3-Flash targets require the native SGLang backend")

    def configure_capture(self, model, layer_ids):
        if not hasattr(model, "set_dflux_layers_to_capture"):
            raise RuntimeError(
                "Install the LEGOSpec SGLang GLM patch: normalized attention-input "
                "capture requires set_dflux_layers_to_capture, not DFlash mean capture"
            )
        model.set_dflux_layers_to_capture(layer_ids)

    def sglang_components(self, model):
        return model.get_input_embeddings(), model.lm_head
