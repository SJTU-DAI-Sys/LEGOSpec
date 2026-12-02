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

## Held-out validation

Set `val_data_path` to a separate conversation JSONL and `val_interval: 1000` in `arguments`. Validation supports collocated online training, including multimodal targets.

It runs before training, at the configured optimizer-step interval, at epoch boundaries, and at the end. Results go to `validation.jsonl` in the run output directory and W&B `val/*`.

`val/teacher_forced_expected_accept_len` includes the anchor and measures teacher-forced distributions. Use the [inference benchmark](../eval/README.md#benchmark-evaluation) to measure generation acceptance.

OPD is [deferred](../../development/README.md).