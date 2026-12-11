# SGLang Integration

The pinned `sglang==0.5.21+dflux.2` wheel adds DFlux speculative decoding along with native Qwen4 inference and tool/reasoning parsing (`--tool-call-parser qwen4`, `--reasoning-parser qwen4`).

Run `uv sync --extra sglang` to install or update to the latest release wheel from the [LEGOSpec release](https://github.com/SJTU-DAI-Sys/LEGOSpec/releases/tag/sglang-0.5.21-dflux.2).

## Qwen4 Hidden State Extraction

- **Where**: At each selected decoder layer (0-based `layer_ids`), we extract the **attention input** right after `attn_hyper_connection.mix(...)` (and after PLE addition if enabled), right before `self_attention` / `linear_attn`—not the decoder layer output. The final teacher hidden state is separately taken from the LM-head input after the final `hyper_connection_mixer.mix(...)`.
- **How**: Qwen4 carries a multi-branch HyperConnection residual stream (`hc_count * hidden_size`) between layers, and `attn_hyper_connection.mix` collapses it into a single-width (`hidden_size`) attention input. SGLang captures this mixed tensor for the layers configured via `set_dflux_layers_to_capture` / `set_dflash_layers_to_capture` and concatenates them along `dim=-1` as the draft context features.
