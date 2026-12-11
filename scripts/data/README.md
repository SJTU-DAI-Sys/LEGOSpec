# Preparing training data

Install from the repository root:

```bash
uv sync --extra train
source .venv/bin/activate
```

Prepare prompts, generate assistant responses, then optionally capture hidden states for offline training:

```text
source dataset → convert_dataset.py → prompt JSONL
               → regenerate_train_data.py → answer JSONL
               → capture_hidden_states.py → raw-tar cache
```

## 1. Convert a source dataset

Inspect five records, choose the prompt field and turn mode, then create an adapter under `scripts/data/adapters/`. Use `multi` for all user turns or `first` for the first user turn.

```bash
python scripts/data/convert_dataset.py inspect \
  --input /path/to/source.parquet --rows 5

python scripts/data/convert_dataset.py convert \
  --input /path/to/source.parquet \
  --adapter scripts/data/adapters/my_dataset.json \
  --output /path/to/prompts.jsonl \
  --turn-mode multi
```

Validate a small conversion with `--limit 5` before running the full dataset.

To filter a Hugging Face dataset, repeat `--hf-filter` for conditions combined with AND:

```bash
python scripts/data/convert_dataset.py convert \
  --input allenai/WildChat-4.8M \
  --input-format hf \
  --split train \
  --hf-filter language '==' Chinese \
  --hf-filter model '==' gpt-4-0314 \
  --adapter scripts/data/adapters/wildchat_4_8m.json \
  --output /path/to/wildchat_chinese.jsonl \
  --turn-mode first
```

Output records retain system/user messages:

```json
{"id": 0, "conversations": [{"role": "user", "content": "..."}], "source": "my-dataset", "category": null}
```

## 2. Generate assistant responses

Start a target-only SGLang server in a separate terminal:

```bash
python -m sglang.launch_server \
  --model-path /path/to/Qwen3-4B \
  --host 127.0.0.1 --port 30000
```

Send the prepared prompts:

```bash
python scripts/data/regenerate_train_data.py \
  --model /path/to/Qwen3-4B \
  --input-file-path /path/to/prompts.jsonl \
  --server-address localhost:30000
```

Outputs go to `./cache/data/regen_token_only/`; use `--output-file-path` to choose another location. Successful records include assistant responses; failures go to a separate error JSONL. Use `--resume` to continue by input ID.

Existing answer conversations can go directly to [online training](../train/README.md).

## 3. Capture hidden states for offline training

```bash
python -m scripts.data.capture_hidden_states \
  --target-model-path /path/to/target \
  --target-model-backend sglang \
  --data-path /path/to/regenerated.jsonl \
  --output-path /path/to/raw-cache \
  --target-layer-ids 1,9,17,25,33 \
  --max-length 4096 --batch-size 1 \
  --tar-shard-bytes 2147483648
```

Set layer IDs to match your draft recipe. The output contains raw-tar shards and a manifest. Point `launcher.train_hidden_states` to the completed cache and keep the matching target checkpoint available.

Use `--resume` to continue interrupted capture. For Hugging Face capture, use `--target-model-backend hf --no-packed-requests`.

```bash
python -m scripts.data.capture_hidden_states --help
```

Continue with [training](../train/README.md). For inference datasets, see [benchmarks](../eval/README.md#benchmark-evaluation).

### Regenerating tool continuations

The regeneration client preserves `tools`, assistant `tool_calls`, reasoning,
`tool_call_id`, usage and finish reasons. For tool trajectories it keeps the
observed prefix (including its correctly paired tool results) and regenerates
only its final continuation, replacing a terminal assistant if present.
It does not reuse historical results for newly generated calls.

Pass `--tool-executor my_module:execute` to execute declared tools and continue,
with `--max-tool-rounds` and a shared `--max-tokens` budget. With no executor,
tool-call-only output is saved and marked `generation_stop_reason: tool_calls`.
The optional separate `--max-thinking-tokens` mode is for text-only conversations;
use the shared budget for tool trajectories. Qwen4 servers should enable the
native qwen4 tool/reasoning parsers and clients should use `--keep-special-tokens`.

### Tool training data formats

Each line in the training `.jsonl` file is one JSON object (pretty-printed below for readability).

**1. Structured tool conversation** (`train_data_columns: [conversations, tools, reasoning_effort]`):

`tools` and `role: "tool"` messages stay in context (`loss_mask = 0`), while `role: "assistant"` turns (including `reasoning_content` and `tool_calls`) are supervised (`loss_mask = 1`). For multimodal rows, also include `image` and add `"image"` to `train_data_columns`.

```json
{
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather by city.",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }
  ],
  "reasoning_effort": "high",
  "conversations": [
    {"role": "user", "content": "What is the weather in Shanghai?"},
    {
      "role": "assistant",
      "reasoning_content": "I should call get_weather for Shanghai.",
      "content": "",
      "tool_calls": [
        {
          "id": "call_0",
          "type": "function",
          "function": {
            "name": "get_weather",
            "arguments": "{\"city\": \"Shanghai\"}"
          }
        }
      ],
      "finish_reason": "tool_calls"
    },
    {
      "role": "tool",
      "tool_call_id": "call_0",
      "name": "get_weather",
      "content": "{\"temp_c\": 22}"
    },
    {
      "role": "assistant",
      "reasoning_content": "The tool returned 22 C.",
      "content": "It is 22°C in Shanghai.",
      "finish_reason": "stop"
    }
  ]
}
```

**2. Engine-recorded native trace** (`train_data_columns: [input_ids, generated_ids]`):

`input_ids` and `generated_ids` are concatenated directly without re-rendering or re-tokenizing; only `generated_ids` have `loss_mask = 1`. The loader validates `generation.model.id`, `generation.native_prefix_verified: true`, and that `messages[-1].role == "assistant"`.

```json
{
  "messages": [
    {"role": "user", "content": "What is the weather in Shanghai?"},
    {
      "role": "assistant",
      "content": "",
      "tool_calls": [
        {
          "id": "call_0",
          "type": "function",
          "function": {
            "name": "get_weather",
            "arguments": "{\"city\": \"Shanghai\"}"
          }
        }
      ]
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}}
        }
      }
    }
  ],
  "input_ids": [151644, 8948, 198, 2610, 525, 264, 10950],
  "generated_ids": [151657, 198, 27, 1688, 28, 455, 62, 57407],
  "generation": {
    "model": {"id": "Qwen/Qwen4-35B-A3B"},
    "native_prefix_verified": true,
    "finish_reason": "tool_calls"
  }
}
```
