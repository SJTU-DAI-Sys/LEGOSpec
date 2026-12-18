# mHC hidden-state capture

DFlux captures selected per-layer attention inputs:

| Target | Capture point | Width |
| --- | --- | --- |
| Qwen4-35B-A3B | Output of `attn_hyper_connection.mix(...)`, after PLE when enabled | 2048 |
| GLM-5.3-Flash | After native mHC mixing and RMSNorm, exactly the tensor passed to `self_attn` | 4096 |

Layer IDs are zero-based and refer to the current layer, including the final
layer; no `+1` offset. Selected features are concatenated in the configured order.
The final LM-head input is stored separately for teacher supervision.

Training capture and DFlux inference use the same capture point. Hidden caches
from decoder outputs or mHC stream means must be regenerated.
