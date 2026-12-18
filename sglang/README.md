# SGLang Integration

The pinned `sglang==0.5.21+dflux.2` wheel adds DFlux speculative decoding along with native Qwen4 inference and tool/reasoning parsing (`--tool-call-parser qwen4`, `--reasoning-parser qwen4`).

Run `uv sync --extra sglang` to install or update to the latest release wheel from the [LEGOSpec release](https://github.com/SJTU-DAI-Sys/LEGOSpec/releases/tag/sglang-0.5.21-dflux.2).

See [mHC hidden-state capture](../docs/MHC_HIDDEN_STATES.md) for Qwen4 and
GLM-5.3-Flash capture semantics.
