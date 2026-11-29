# Inference and benchmarks

Run all commands below from the repository root. HF inference uses the installed
LEGOSpec draft model and verifier; native SGLang inference uses the DFlux-enabled
SGLang package. Both benchmarks measure generation efficiency rather than answer
accuracy or task success.

- [Load a draft](#load-a-trained-draft)
- [HF generation](#hf-inference)
- [HF benchmark and shared datasets](#throughput-benchmark)
- [SGLang generation and benchmark](#sglang-inference-and-benchmark)
- [SGLang server](#serve-dflux)

See [environment installation](../../README.md#install) for the available
dependency profiles. Keep the desired extras on subsequent `uv sync` commands.
Dense/latent drafts can use the base HF environment with SDPA. Linear-attention
drafts using FLA also require its dependencies; install `--extra train` and, for
the Hopper backend, `--extra hopper`.

## Load a trained draft

A project-format inference checkpoint needs `config.json` and `model.safetensors`. Load it using the installed package:

```python
import torch
from legospec import LegoSpecConfig, LegoSpecModel

checkpoint = "/path/to/draft/current"
config = LegoSpecConfig.from_pretrained(checkpoint)
draft = LegoSpecModel.from_pretrained(
    checkpoint, config=config, dtype=torch.bfloat16
).cuda().eval()
```

The draft uses features, embeddings, and an output head from its matching target model. It is not a standalone language model. Project-format checkpoints do not require `auto_map`, generated Python files, or `trust_remote_code=True`.

See the [draft usage guide](../../legospec/modeling/draft/README.md) for a Qwen3 speculative-generation example and the lower-level feature API.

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

For target-only generation, use `--mode ar` and omit `--draft-model`. Both modes use the same temperature/top-p processing and stop-token policy. Positive temperatures use probabilistic p/q acceptance and positive p-q residual sampling for speculative verification.

The Python interface uses the same implementation:

```python
from legospec.inference.hf import load_hf, render_messages, stop_ids
from legospec.inference.generate import generate

target, draft, tokenizer = load_hf(
    "/path/to/Qwen3-4B", "/path/to/draft/current"
)
input_ids = render_messages(
    tokenizer, [{"role": "user", "content": "Explain speculative decoding."}]
).to(target.device)
result = generate(
    target, draft, input_ids,
    eos_ids=stop_ids(target, tokenizer),
    max_new_tokens=1024, temperature=0.0, top_p=0.95, seed=42,
    measure_time=True,
)
print(tokenizer.decode(result["generated_ids"], skip_special_tokens=True))
```

The result contains generated token IDs, per-cycle acceptance information, and optional timing. `draft.spec_generate()` remains a convenience method returning prompt plus generated IDs.

## Throughput benchmark

The paired AR/speculative benchmark follows the workflow of [DLite](https://github.com/SJTU-DAI-Sys/DLite/blob/main/dlite/benchmark.py), using LEGOSpec's original draft implementation and verifier. It measures generation efficiency, not answer accuracy or task success, and is separate from historical frozen acceptance campaigns.

Provide a local JSON array or JSONL file. Each record uses exactly one of these input formats:

```jsonl
{"id":"single","category":"chat","prompt":"Explain speculative decoding."}
{"id":"conversation","turns":["What is a KV cache?","How is it used in speculative decoding?"]}
{"id":"messages","messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Explain attention."}]}
{"id":"long","context":"A document to read.","question":"What does the document describe?"}
```

`messages` must contain text and end in a user turn. `turns` retains every user turn. Both methods receive identical input IDs for each pair; subsequent turns share the speculative response as conversation history. Prompts are never silently truncated. JSON arrays are recognized by content even when the filename ends in `.jsonl`.

```bash
python -m scripts.eval.benchmark \
  --target-model /path/to/Qwen3-4B \
  --draft-model /path/to/draft/current \
  --prompts /path/to/requests.jsonl \
  --temperature 1 --top-p 0.95 --seed 42 \
  --max-new-tokens 1024 --warmup 1 \
  --output tmp_exp/benchmarks/qwen3_4b/summary.json
```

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

`--max-samples N` overrides the built-in record count; selection uses `--seed` (default 42). Counts are records, not conversation turns. These are DLite's prompt formats and sample counts, not a claim to reproduce its exact sampled panel. Reference answers, solutions, and test cases are excluded from prompts. LiveCodeBench reads the six JSONL files directly rather than running a remote dataset script.

Downloads use existing Hugging Face caches. `--dataset-cache-dir /path/to/cache` selects the prepared-dataset cache under `datasets/` and the explicit LiveCodeBench download cache under `hub/`; ordinary HF Hub caching continues to honor its environment configuration. Downloaded datasets stay in cache, outside the repository. After populating the cache, set both `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` to reuse it without network access. Result metadata records the source repository/config/split, source row count, dataset fingerprint, converted-request hash, selected IDs, and multi-turn policy.

A local file takes precedence over built-in names. `--dataset-path-file` can override a built-in or define another alias with already-prepared local requests, for example `{"gsm8k": "requests/gsm8k.jsonl"}`. Relative paths resolve beside the mapping file. Local files have no default sample cap.


Outputs:

- `summary.json`: settings, selected request IDs, dataset provenance, overall and per-category metrics.
- `summary.jsonl`: one record per evaluated turn, both outputs, timings and speculative cycle traces; flushed after each turn.

Metrics use each method's actual generated-token count. End-to-end throughput is total output tokens divided by total model execution time. Token-weighted speedup is speculative throughput divided by AR throughput, not an average of request speedups. Prefill, decode, and total execution times are recorded separately, with CUDA synchronization at phase boundaries. Loading, tokenization, text decoding, and file I/O are excluded. Decode-only rates exclude the first token sampled during prefill from both token counts; a run producing only that token has no decode-only speedup.

Mean acceptance length includes the anchor (`1 + accepted draft tokens`); accepted draft tokens and acceptance rate are also reported separately. Acceptance aggregates exclude EOS/budget-censored cycles, whose traces remain in the per-turn output. The report records checkpoint/runtime block sizes, draft count, verification window, and token alignment. AR and speculative outputs are not required to match token-for-token.

Both modes warm up before measurement and alternate execution order across turns. HF target attention defaults to SDPA; `--attention-backend` can select eager or FlashAttention 2 when available. Draft attention uses SDPA. This is single-request latency/throughput evaluation, not a continuous-batching serving benchmark.

## SGLang inference and benchmark

Native SGLang execution supports the published **Qwen3-4B-DFlux**,
**Qwen3.6-35B-A3B-DFlux**, and **gemma-4-12B-it-DFlux** recipes. The locked environment installs the
DFlux-enabled SGLang wheel directly:

```bash
uv sync --extra sglang
source .venv/bin/activate
```

The wheel is selected by `pyproject.toml` and its hash is recorded in `uv.lock`.
The package is downloaded from GitHub Releases. First-use AIR/CUDA JIT
compilation requires a compatible local CUDA toolkit and C++ compiler.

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
`--attention-backend triton`; the draft retains FA3 and page size one.
`--tp-size`, `--context-length`, `--mem-fraction-static`, `--max-total-tokens`
and `--disable-cuda-graph` control deployment resources. The default context
limit is 8192 tokens; prompts are not truncated to fit.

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

`--prompts /path/to/requests.jsonl` accepts the local formats described above.
Dataset aliases, download caches, and `--dataset-path-file` work identically.
The default `--mode compare` runs DFlux first, then AR in separate processes
so both can use the same GPUs. AR replays the exact prompt token IDs and batch
membership from the DFlux phase; later user turns share the DFlux response as
history. `--mode speculative` or `--mode ar` runs a single phase.

Outputs are a JSON summary and adjacent `.speculative.jsonl` / `.ar.jsonl`
files containing prompt IDs, native responses, counters, and batch timings.
Warmup runs outside measurement once for each encountered batch size.
Throughput is total completion tokens divided by total blocking
`Engine.generate` time, including scheduler/IPC/detokenization overhead.
Loading, prompt tokenization, warmup, and file I/O are excluded. Speedup is
the ratio of aggregate token rates, with no requirement for token-identical
AR and DFlux outputs.

Acceptance fields are explicitly named `native_*`. They use SGLang's
correct-draft/proposed-draft counters and completion-tokens/verify-cycles
length; they retain EOS/budget boundary effects and are not the HF benchmark's
uncensored-cycle statistics. This benchmark measures inference efficiency,
not answer accuracy or task success.

### Serve DFlux

DFlux checkpoints retain `model_type: legospec`; the loader maps them to `DFluxConfig` /
`DFluxDraftModel`. Set `--speculative-num-draft-tokens` to the checkpoint block
size (anchor included). The draft attention backend must be FA3 with page size
one. For Gemma 4 on H800, use `--attention-backend triton` for the target while
keeping FA3 for the draft.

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


### Image requests and thinking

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

For a benchmark, add `"image": "/absolute/path/picture.jpg"` (or an ordered
list of paths) to a local prompt/messages record and pass it with `--prompts`.
Image records enable multimodal execution automatically. Both generation and
benchmark commands support `--enable-thinking` and `--reasoning-effort`;
thinking remains disabled by default. AR replay retains the same image inputs
and unexpanded token IDs as the speculative phase. SGLang performs image
preprocessing and token expansion; the benchmark never truncates the prompt.
Use the DFlux-enabled SGLang package from the installation instructions above.
