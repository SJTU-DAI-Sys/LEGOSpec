# Training

## Environment

Run from the repository root:

```bash
uv sync --extra train
source .venv/bin/activate
```

For GDN/KDA on Hopper, add `--extra hopper` to `uv sync`.

## Launcher configuration

[composable.yaml](composable.yaml) is the reference launcher. Set model, data, and output paths under `launcher`, and trainer options under `arguments`. Choose a [model recipe](../../configs/README.md) with `arguments.draft_config`.

- Online: set `launcher.train_data` to a conversation JSONL.
- Offline: set `launcher.train_hidden_states` to a complete raw-tar feature cache instead. Keep the matching target checkpoint for its tokenizer and embedding/output head.

See [data preparation](../data/README.md) for generating conversations and capturing features.

Adjust batch size, sequence length, target memory fraction, and GPU topology for your hardware. Target layer IDs, dimensions, vocabulary, and mask token must match the selected target.

```bash
bash scripts/train/run_training_composable.sh
```

The command uses `scripts/train/composable.yaml`. Pass another YAML path to use a different file. Trailing flags override YAML options:

```bash
bash scripts/train/run_training_composable.sh --learning-rate 0.0003
```



## Execution mode

- `training_mode: legacy`: padded execution.
- `training_mode: optimized`: packed contexts and cost-based batch planning. Supported offline runs also use selective cache reads and CPU prefetch.
- `schedule_window_updates` determines the lookahead window.



## Checkpoints

Set `save_interval: 15000`, `save_strategy: interval`, and `save_training_state: true`; final weights are also saved.

To continue a run, set `arguments.resume_from` to a full checkpoint with optimizer states. Use `arguments.init_from` for weights-only initialization of a new run.

## Mixed text/image training

Set `multimodal: true` with the SGLang online target. JSONL can mix text-only rows and rows with an `image` path or ordered list of paths. Include one `<image>` marker per image in the conversation.

```json
{"image":"/data/example.jpg","conversations":[{"role":"user","content":"<image> Describe this picture."},{"role":"assistant","reasoning_content":"The picture shows a cat.","content":"A cat is sitting on a chair."}]}
```

If `train_data_columns` is explicit, include `conversations` and `image`. 

## Reasoning effort

`reasoning_effort` is separate from images. It records the thinking mode used to generate that row's stored answer, for text-only and image rows. Qwen3.8 accepts `medium` or `xhigh`. A missing value uses the chat-template default, which is `medium` for `qwen3.8`. If `train_data_columns` is explicit and rows carry this field, include `reasoning_effort`.

## Tool calling

Two JSONL formats are supported (one JSON object per line; see also [data preparation](../data/README.md)):

1. **Structured tool conversation** (`train_data_columns: [conversations, tools, reasoning_effort]`; add `image` for multimodal rows). `tools` and `role: "tool"` messages stay in context (`loss_mask = 0`), while `role: "assistant"` turns are supervised (`loss_mask = 1`):

```json
{"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"reasoning_effort":"high","conversations":[{"role":"user","content":"What is the weather in Shanghai?"},{"role":"assistant","reasoning_content":"Call get_weather.","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Shanghai\"}"}}],"finish_reason":"tool_calls"},{"role":"tool","tool_call_id":"call_0","name":"get_weather","content":"{\"temp_c\": 22}"},{"role":"assistant","reasoning_content":"It is 22 C.","content":"It is 22°C in Shanghai.","finish_reason":"stop"}]}
```

2. **Engine-recorded native trace** (`train_data_columns: [input_ids, generated_ids]`). Only `generated_ids` have `loss_mask = 1`:

```json
{"messages":[{"role":"user","content":"What is the weather in Shanghai?"},{"role":"assistant","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Shanghai\"}"}}]}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],"input_ids":[151644,8948,198,2610,525],"generated_ids":[151657,198,27,1688,28],"generation":{"model":{"id":"Qwen/Qwen4-35B-A3B"},"native_prefix_verified":true,"finish_reason":"tool_calls"}}
```
