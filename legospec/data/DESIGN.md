# Data

This package prepares conversations, captures target hidden states, and reads and writes feature caches. It provides the shared data interfaces for capture and training.

## Conversation datasets

- `template.py`: chat-template definitions and registration.
- `parse.py`: General, Harmony, Thinking, and Qwen4 parsers. Qwen4 delegates token IDs and assistant masks to its official segment encoder, preserving control-token identity and reasoning content. For a final assistant turn with finish_reason=length, it removes synthetic closing protocol segments before tokenization: the message terminator and trailing separator, plus the trainable think terminator when neither final-answer content nor tool calls are present. Normal turns and prefilled thinking-off delimiters retain native encoding.
- `dataset.py`: JSONL field projection, text/image preprocessing, tokenization, loss masks, HF Dataset construction, and the shared collator. It also owns ordered image binding shared by training and native inference, processor-derived image token counts, and assistant loss masks. Preprocessed records retain paths and prompt IDs for native target preprocessing without storing pixel tensors. Optional per-record `reasoning_effort` overrides the shared template default for every turn, including the prefixes used to align assistant loss masks.
- `__init__.py`: public dataset and hidden-cache interfaces.

Processed caches use uncompressed Arrow IPC with the `.arrow` extension. Token IDs (including native vision prompt IDs) are stored as int32, and attention/loss masks as bit-packed Arrow bool. Collators receive sequence-parallel dimensions explicitly. Training samplers and DataLoader construction belong to `training/data/loader.py`.

## Hidden capture

`hidden_capture.py` owns task assignment, batch preparation, target calls, reusable pinned buffers, asynchronous GPU-to-CPU transfer, bounded writer scheduling, and capture metrics. Tensor-parallel ranks execute the same target prefill; only the TP leader writes each DP shard. Global metadata is written by global rank 0.

## Hidden cache

`hidden_cache.py` owns RawSample encoding and selective decoding, streaming tar writes and checksums, shard recovery, asynchronous durable commits, manifest publication and the training-entry manifest check, cache errors, atomic JSON writes, and persistence operations.

## Hidden dataset

`hidden_dataset.py` provides RegenFullDataset, selective reads, bounded open-file lifetime, cached sample metadata, RegenFullCollator, metadata-based anchor eligibility, complete finite-value audits, and audit-receipt validation with spawned CPU workers.

Audit and normal reading share the same reader. Optional final-norm reconstruction calls the target adapter. Raw decoding constructs tensor values and integer layer keys; datasets consume these directly and check sample identity, selected-layer shapes, and requested finite-value validation. Manifests, raw headers, and audit receipts contain their current data fields without schema-version comparisons. Audit receipts still verify cache identity, coverage, and file changes.

## Dependency flow

Conversation loading follows `dataset → parse → template`. Capture consumes datasets, target interfaces, and hidden-cache storage. Hidden datasets consume storage; storage does not import either consumer.

Caches store adapter-defined context features separately from teacher LM-head input features; capture metadata records whether context is raw decoder output or Qwen4 attention input after gated mixing. Tensor ownership, commit ordering, and sample ordering are preserved across module organization changes.

## Native generation traces

Select exactly `train_data_columns: [input_ids, generated_ids]` for engine-recorded
text traces. JSONL projection checks the generator's native-prefix verification and
assistant continuation before discarding variable message/tool metadata from Arrow.
Preprocessing concatenates the observed prefix and continuation IDs without rendering,
retokenizing, executing tools, or adding protocol closures. The entire prefix (including
historical assistant/tool messages and tools) has zero loss; every observed continuation
token has loss one. Right truncation retains only observed tokens within `max_length`;
the normal training anchor filter then excludes rows without sufficient retained labels.
This supports terminal tool inputs, assistant tool-call-only outputs and length-capped
thinking without inventing missing delimiters. Data must use the target tokenizer;
ID vocabulary bounds are checked. Native trace raw content participates in training cache
identity. Structured Qwen4 conversation parsing also passes selected `tools` to the
native encoder; it is distinct from continuation-only trace supervision.

Structured tool schemas reach both ordinary and Qwen4 parsers. Multimodal JSONL
projection keeps tool calls, reply IDs, names and finish reasons; variable call
arguments are serialized in Arrow and decoded before rendering. Qwen4 image
preprocessing expands native segment IDs/labels using image grids and masks
all vision tokens. It does not retokenize flattened rendered strings.
