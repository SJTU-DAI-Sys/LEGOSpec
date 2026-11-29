# Training and launcher configuration

Run the commands in this guide from the repository root.

## Environment

```bash
uv sync --extra train
source .venv/bin/activate
```

This includes the base HF environment, the SGLang target backend, data preparation, FLA, causal-conv1d, distributed-training utilities, and W&B. For GDN/KDA training on Hopper, use `uv sync --extra train --extra hopper`.

## Launcher configuration

The model recipe and training launcher configure different parts of a run:

- `[configs/*.json](../../configs/README.md)` set up model recipes: selects Context, Backbone, Proposal, and Objective. Choose it with `arguments.draft_config`.
- `[scripts/train/*.yaml](./)`  set up training recipes.

Start from `[composable.yaml](./composable.yaml)` for DFlux.
Other provided launchers include
`[composable_dflare_channel_shared.yaml](./composable_dflare_channel_shared.yaml)`,
`[composable_eagle3_all.yaml](./composable_eagle3_all.yaml)`, and
`[composable_eagle3_sampled.yaml](./composable_eagle3_sampled.yaml)`.
Copy a launcher before adapting its paths and settings:

```bash
cp scripts/train/composable.yaml train.yaml
```

Each YAML has three top-level fields:

- `algorithm: composable` selects the shared training entrypoint.
- `launcher` supplies `target_model`, `output_dir`, exactly one of `train_data`
and `train_hidden_states`, and torchrun topology: `nproc_per_node`, `nnodes`,
`node_rank`, `master_addr`, and `master_port`.
- `arguments` supplies trainer options.

Preview the command without starting workers:

```bash
bash scripts/train/run_training_composable.sh train.yaml --dry-run
```

Additional trainer flags are forwarded after the YAML settings, for example:

```bash
bash scripts/train/run_training_composable.sh train.yaml --learning-rate 0.0003
```

## Example training run

You need a target checkpoint, a model recipe, and training conversations. Online training computes target features during training; offline training reads previously captured features.

The following example uses Qwen3-4B and a five-layer GQA draft. Save it as `train.yaml`, replacing the model, data, and output paths with your own:

```yaml
algorithm: composable
launcher:
  target_model: /path/to/Qwen3-4B
  train_data: /path/to/answers.jsonl
  output_dir: /path/to/checkpoints
  nnodes: 1
  node_rank: 0
  nproc_per_node: 1
  master_addr: 127.0.0.1
  master_port: 29501

arguments:
  draft_config: configs/composable_parallel_dpal_renyi.json
  target_model_backend: sglang
  sglang_attention_backend: triton
  sglang_mem_fraction_static: 0.3
  attention_backend: sdpa
  chat_template: qwen
  train_data_columns: [conversations]
  training_mode: legacy
  max_length: 4096
  batch_size: 1
  accumulation_steps: 1
  tp_size: 1
  block_size: 8
  num_draft_layers: 5
  mask_token_id: 151669
  num_anchors: 64
  num_epochs: 1
  learning_rate: 0.0006
  warmup_ratio: 0.04
  seed: 42
  save_interval: 15000
  save_strategy: interval
  save_training_state: true
```

This example requires enough GPU memory for the target, draft, optimizer, and activations. Adjust the batch size, sequence length, and GPU topology for your hardware.

Start training:

```bash
bash scripts/train/run_training_composable.sh train.yaml
```

For all training arguments:

```bash
python -m scripts.train.train --help
```

For offline training, replace `launcher.train_data` with `launcher.train_hidden_states`, pointing to a complete raw-tar feature cache. Keep the matching target checkpoint available for its tokenizer and shared embedding/output head. See the [data guide](../../scripts/data/README.md) for preparing conversations and capturing features.

Use [the recipe guide](../../configs/README.md) to choose attention, proposal, and loss settings. Target layer IDs, hidden dimensions, vocabulary, and mask token must match the target model; the Qwen3 example is not a universal recipe.

## Target backends and data modes

Online training uses `launcher.train_data` and computes target features during
training. Offline training uses `launcher.train_hidden_states` and reads a
complete raw-tar cache. Both modes require the matching target checkpoint for
the tokenizer and shared embedding/output head.

Select `arguments.target_model_backend: sglang` for native target execution,
or `hf` for the Hugging Face backend. Online training and offline feature
capture share the model adapters. Raw decoder context features and normalized
teacher features are stored and consumed separately. See the
[data preparation guide](../data/README.md) for regeneration and capture.

Set target memory fraction, batch size, sequence length, and GPU topology for
your hardware. Target weights, KV allocations, draft activations, and optimizer
state all consume GPU memory.

Native target training/capture disables CUDA graphs and custom AllReduce and
forces `enforce_disable_flashinfer_allreduce_fusion=True`. The configured
`dist_timeout` is passed to SGLang in seconds after conversion from minutes.
See [model structure](../../legospec/modeling/DESIGN.md) for backend boundaries.

## Execution profiles

`training_mode: legacy` uses padded execution and full raw-cache reads by default.

`training_mode: optimized` uses packed contexts and valid anchor blocks, segmented SDPA/eager or indexed FlexAttention, and projections limited to active supervision rows. It also enables cost-based batch planning. Supported offline collocated training defaults to selective cache reads, a CPU prefetch queue of depth 2, and asynchronous planning of the next window.

Online and disaggregated training do not enable the offline CPU queue. Supported disaggregated selector/indexer recipes stream planned counts; other recipes use the window execution path.

Example fragment:

```yaml
arguments:
  training_mode: optimized
  schedule_window_updates: 1
  save_interval: 15000
  save_strategy: interval
  save_training_state: true
```

Supply model/data/output paths and GPU topology in the full launcher.

## Planning and prefetch

`schedule_window_updates: 1` preserves the set of source occurrences in each optimizer update while balancing microsteps and ranks. Larger windows change update composition and training order. Kernel shapes and reduction order can produce numerical differences between profiles.

Optional offline tuning settings include:

```yaml
arguments:
  cpu_batch_prefetch: 0
  async_schedule_planning: false
  hidden_cache_selective_read: false
  h2d_prefetch: false
```

These settings disable the corresponding optimizations. Asynchronous scheduling supports optimized collocated execution. Offline training enables it by default and reads token-only cache metadata; online training can opt in with `async_schedule_planning: true` and reads the processed token/mask dataset. One background thread plans the next window while the current window trains. The committed cursor and pending-plan checkpoint contract are unchanged.

For online training, `dataloader_num_workers` and `dataloader_prefetch_factor` control the independent DataLoader queue (up to workers × prefetch-factor batches per rank). More workers increase process and IPC costs; more queued batches use additional host memory and can advance planning requests further ahead. `cpu_batch_prefetch` and `h2d_prefetch` remain offline-only.

H2D prefetch is disabled by default. Set `h2d_prefetch: true` to transfer one future batch on a separate CUDA stream. This requires additional memory for the prefetched inputs. CPU planning metadata remain available, and prefetching does not advance the committed training cursor.

Cache finite-value validation defaults to per-read. Audited loading requires a complete audit receipt; execution profiles do not disable validation.

## Checkpoints

Use `save_interval: 15000`, `save_strategy: interval`, and `save_training_state: true` for resumable intermediate checkpoints and final weights.

A full checkpoint stores optimizer and scheduler state, FP32 master parameters, per-rank RNG, the committed cursor, and the pending planner window. To continue a run, set `resume_from` and use the original training configuration and rank topology.

A weights-only checkpoint can initialize a new run through `init_from`. It cannot restore the optimizer or training cursor.

## Validate your setup

Run `python -m scripts.train.train --help` to see supported arguments. The [test suite](../../tests/README.md) covers losses, gradients, planning, prefetch lifecycle, distributed protocols, and restoration.

Measure acceptance and decoding throughput separately on your target model and hardware. Training correctness tests do not establish end-to-end speedups.

The current training entrypoint does not support OPD.

## Held-out online validation

Set `val_data_path` to a separate conversation JSONL and `val_interval: 1000`
in the launcher arguments. Validation currently supports collocated online
training, including multimodal targets and TP-sharded draft batches. It runs
before updates, every configured number of optimizer updates, at the first
update boundary after each epoch, and at the end. Coincident triggers run once.

The resident target and draft are reused under `eval()` and `no_grad()`.
Validation anchors are fixed by the run seed and sample identity. Validation
preserves training RNG, model modes, gradients and cursor; replicated and padded
samples contribute only once. Results are written to `validation.jsonl` under
the run output directory and logged under `val/*`.

`val/teacher_forced_expected_accept_len` is a diagnostic computed from
teacher-forced, unfiltered distributions. It includes the anchor and is **not**
generation acceptance at top-p=0.9. Use the inference benchmark for actual
generation acceptance.

For one intermediate checkpoint plus final, set:

```yaml
arguments:
  save_strategy: midpoint
  save_every_epoch: false
  save_training_state: true
```

The midpoint is rounded up in optimizer-update units. Both saves retain full
training state. Validation does not create checkpoints.
