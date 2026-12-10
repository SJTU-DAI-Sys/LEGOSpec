# Qwen4 training, capture and tools

Use Linux, Python 3.11 and an NVIDIA driver compatible with the pinned CUDA 13
PyTorch runtime. From the repository root:

```bash
uv sync --extra train --extra hopper --group test
source .venv/bin/activate
```

The environment pins Torch 2.13.0, Transformers 5.26.0.dev0 from commit e5f7ee3,
SGLang 0.5.21+dflux.2 and TileLang 0.1.12. SGLang is installed from the release
wheel; no sibling checkout is needed. If several CUDA toolkits are installed,
set CUDA_HOME and PATH to one complete compatible toolkit before compiling GDN
or FlashInfer kernels; do not mix a compiler with another version's headers.

## Model semantics

Generation, online target capture and offline collection use native SGLang.
Selected context features are each layer's attention input after gated residual
mixing, with zero-based layer IDs. Teacher features are stored separately as the
final LM-head input. For Qwen4-35B-A3B these features have width 2048; the widened
hyper-connection residual is not a training feature. Training capture enables
pinned PLE offload by default.

The parser delegates IDs and loss masks to the native Qwen4 segment encoder.
Keep reasoning_content (or legacy thinking), reasoning_effort and finish_reason.
For a final assistant turn ending with length, synthetic closing protocol segments
are removed. Use new token/hidden caches after changing parser semantics.
Decoded text cannot recover every original boundary; prefer native IDs when exact
continuation supervision is required.

## Training

Copy `scripts/train/qwen4_dflux.yaml`, replace model, dataset and output paths,
and select GPUs appropriate to the target's memory needs before launching.
The example uses TP=2, a five-layer DFlux draft, FFN width 6144, layer IDs
1,9,17,25,33 and mask row 248319. Full training state is saved every 15000 optimizer
steps and at the end. Resume the same run with its original configuration and
rank topology, rather than a weights-only export.

```bash
python scripts/train/launch_composable.py --config /path/to/launcher.yaml
```

## Tools and native traces

For structured tool conversations, select
`train_data_columns: [conversations, tools, reasoning_effort]`. Preserve assistant
tool_calls and reply tool_call_id fields. Tool definitions and results stay in
context while assistant output is supervised. Multimodal preprocessing preserves
tool fields and expands native image IDs with zero image-token loss.

For engine-recorded text traces, select
`train_data_columns: [input_ids, generated_ids]` instead. The loader checks target
identity and native-prefix metadata, then preserves both arrays without rendering
or tokenization. Only generated_ids have loss one. Right truncation respects the
configured maximum; an overlong prefix cannot train its continuation.

Offline capture shares this preprocessing path. Pass
`--data-columns input_ids generated_ids` to `scripts/data/capture_hidden_states.py`
for native traces, or `--data-columns conversations tools reasoning_effort` for
structured dialogue. Use --target-model-backend sglang, --chat-template qwen4,
--trust-remote-code, the intended layer IDs and matching context limits.

Native generation and regeneration accept an explicit Python executor, sharing
the token budget across continuations. No executor runs by default. See
[native inference](../scripts/eval/README.md#qwen4-tools),
[regeneration](../scripts/data/README.md#regenerating-tool-continuations) and
[server setup](../integrations/sglang/README.md).
