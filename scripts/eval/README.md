# Inference and benchmarks

HF inference uses the installed
LEGOSpec draft model and verifier; native SGLang inference uses the DFlux-enabled
SGLang package.

- [HF generation](#hf-inference)
- [Benchmark evaluation](#benchmark-evaluation)
- [SGLang generation and benchmark](#sglang-inference-and-benchmark)
- [SGLang server](#serve-dflux)

## HF inference

Install the base environment from the repository root:

```bash
uv sync
source .venv/bin/activate
```

The HF inference backend supports **Qwen3 text targets**, one unpadded request at a time. Use a draft trained for that exact target. Qwen3.5/3.6 and Gemma target capture/cache semantics are not enabled in this entrypoint yet.

Generate with LEGOSpec:

```bash
python -m scripts.eval.generate \
  --target-model /path/to/Qwen3-4B \
  --draft-model /path/to/draft/current \
  --prompt "Explain speculative decoding briefly." \
  --temperature 0 --max-new-tokens 1024
```
For target-only generation, use `--mode ar` and omit `--draft-model`.

<details>
<summary>Python API</summary>

```python
from legospec.inference.hf import load_hf, render_messages, stop_ids

target, draft, tokenizer = load_hf(
    "/path/to/Qwen3-4B", "/path/to/draft/current"
)
input_ids = render_messages(
    tokenizer, [{"role": "user", "content": "Explain speculative decoding."}]
).to(target.device)
output_ids = draft.spec_generate(
    target, input_ids,
    max_new_tokens=128, stop_token_ids=stop_ids(target, tokenizer),
    temperature=0.0, top_p=1.0, seed=42,
)
print(tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True))
```

`load_hf` loads the installed `LegoSpecModel` implementation. `spec_generate` returns prompt plus generated IDs; `draft.get_last_decode_stats()` returns decode statistics. For feature and state interfaces, see [model structure](../../legospec/modeling/DESIGN.md).

</details>

## Benchmark evaluation

Built-in datasets download automatically and convert to the same request format, using the DLite fields and prompt templates:

- `gsm8k`: `openai/gsm8k`, main/test; question field; 128 records.
- `math500`: `HuggingFaceH4/MATH-500`, test; problem field; 128 records.
- `humaneval`: `openai/openai_humaneval`, test; code prompt; all 164 records.
- `mbpp`: `google-research-datasets/mbpp`, sanitized/test; prompt field; 128 records.
- `livecodebench`: `livecodebench/code_generation_lite`, test.jsonl and test2–test6.jsonl; problem plus starter code; 128 records.
- `mt-bench`: `HuggingFaceH4/mt_bench_prompts`, train; all 80 records, retaining every user turn.
- `alpaca`: `tatsu-lab/alpaca`, train; instruction plus nonempty input; 128 records.
- `longbench_v2`: `zai-org/LongBench-v2`, train; open-ended `context` + `question` (no choices); keep rows whose prompt is 32K–100K target tokens; at most 50 rows per `domain`.
- `swe_bench_oracle`: `princeton-nlp/SWE-bench_oracle`, test; oracle `text` field; same 32K–100K filter; at most 50 rows.

```bash
python -m scripts.eval.benchmark \
  --target-model /path/to/Qwen3-4B \
  --draft-model /path/to/draft/current \
  --dataset gsm8k \
  --temperature 1 --max-new-tokens 1024 \
  --output tmp_exp/benchmarks/gsm8k/summary.json
```

Outputs:

- `summary.json`: settings, selected request IDs, dataset provenance, overall and per-category metrics.
- `summary.jsonl`: one record per evaluated turn, both outputs, timings and speculative cycle traces; flushed after each turn.

## SGLang inference and benchmark

Native SGLang execution supports the published **DFlux** recipes. The environment installs the
DFlux-enabled SGLang wheel directly:

```bash
uv sync --extra sglang
source .venv/bin/activate
```

Generate a response with the native engine:

```bash
python -m scripts.eval.sglang_generate \
  --target-model /path/to/Qwen3-4B \
  --draft-model /path/to/Qwen3-4B-DFlux \
  --prompt "Explain speculative decoding briefly." \
  --temperature 1 --top-p 0.9 --max-new-tokens 128
```

Use `--mode ar` without a draft for target-only generation. The script reads
the block size from the draft config. For Gemma, add
`--attention-backend triton`.

Compare native AR and DFlux throughput using the same built-in dataset loader
and multi-turn templates as the HF benchmark:

```bash
python -m scripts.eval.sglang_benchmark \
  --target-model /path/to/Qwen3-4B \
  --draft-model /path/to/Qwen3-4B-DFlux \
  --dataset gsm8k --max-samples 32 --batch-size 4 \
  --temperature 1 --top-p 0.9 --max-new-tokens 1024 \
  --output tmp_exp/benchmarks/sglang-qwen3-4b/summary.json
```

### Serve DFlux

DFlux checkpoints retain `model_type: legospec`; the loader maps them to `DFluxConfig` /
`DFluxDraftModel`. Set `--speculative-num-draft-tokens` to the checkpoint block
size (anchor included). For Gemma 4 on H800, use `--attention-backend triton` for the target while keeping FA3 for the draft.

```bash
python -m sglang.launch_server \
  --model-path /path/to/target \
  --speculative-draft-model-path /path/to/dflux \
  --speculative-algorithm DFLASH \
  --speculative-num-steps 1 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 8 \
  --speculative-draft-attention-backend fa3 \
  --attention-backend fa3 \
  --page-size 1 \
  --dtype bfloat16 \
  --tp-size 1 \
  --disable-radix-cache
```

Quick check: for a first run, add `--disable-cuda-graph` and `--max-total-tokens 4096`,
then try:

```bash
curl http://localhost:30000/generate \
  -H "Content-Type: application/json" \
  -d '{"text":"Explain speculative decoding briefly.","sampling_params":{"temperature":1.0,"top_p":0.9,"max_new_tokens":128}}'
```

### Multimodal requests and thinking

Native SGLang generation accepts ordered local image paths. Put an `<image>`
marker in the user message for each path:

```bash
python -m scripts.eval.sglang_generate \
  --target-model /path/to/multimodal-target \
  --draft-model /path/to/dflux \
  --prompt '<image> Describe this picture.' --image /absolute/path/picture.jpg \
  --enable-thinking --reasoning-effort medium \
  --temperature 1 --top-p 0.9 --seed 42 --max-new-tokens 1024
```


### Qwen4 DFlux

Use the Qwen4-enabled source environment described in
[Qwen4 setup](../../docs/QWEN4_TRAINING.md). The earlier `dflux.1` wheel does
not contain these Qwen4 integrations.

```bash
python -m scripts.eval.sglang_benchmark \
  --target-model /path/to/Qwen4-35B-A3B \
  --draft-model /path/to/Qwen4-DFlux \
  --trust-remote-code --attention-backend triton --tp-size 2 \
  --dataset gsm8k --enable-thinking --reasoning-effort high \
  --temperature 1 --top-p 0.9 --seed 42 --max-new-tokens 2048 \
  --output tmp_exp/benchmarks/qwen4/gsm8k.json
```

The official Qwen4 tokenizer encodes prompts directly from native protocol
segments. Images are bound to those segments and expanded by SGLang; inference
does not require the training processor sizing interface. Multi-turn evaluation
preserves assistant reasoning separately from final content using original
control token IDs, including outputs stopped during thinking.

The target retains its native compressed-QSA page size of 64. Draft anchor
windows map those pages to token addresses and use views of the existing KV
storage, without copying KV or changing absolute RoPE positions. The native
capture hook uses the same selected attention inputs after gated mixing as
training. On CUDA, native SGLang enables pinned-memory PLE offload by default.

## Qwen4 tools

`sglang_generate` accepts `--messages messages.json` (an OpenAI message list) and
`--tools tools.json` (function schemas). Use `--trust-remote-code`,
`--attention-backend triton` and `--reasoning-effort off` or `high` for Qwen4.
Without an executor it returns structured `tool_calls` to the caller.

To continue a tool conversation, pass `--tool-executor my_module:execute`. The
callable receives `(name, arguments)` and returns text or JSON-serializable data.
Only declared tools are dispatched. `--max-tool-rounds` limits execution cycles;
`--max-new-tokens` is shared across all assistant continuations. Length stops do
not execute calls. Output includes assistant/tool messages and original native
`input_ids/generated_ids` traces. Add the application executor's directory to
PYTHONPATH when needed; LEGOSpec does not supply a shell executor.

The native benchmark preserves schemas and decodes structured tool outputs. It
measures model continuations; application tool execution belongs to the generation
or regeneration loop rather than benchmark throughput.
