# Data

This package prepares conversations, captures target hidden states, and reads and writes feature caches. It provides the shared data interfaces for capture and training.

## Conversation datasets

- `template.py`: chat-template definitions and registration.
- `parse.py`: General, Harmony, and Thinking parsers.
- `dataset.py`: JSONL field projection, text/vision preprocessing, tokenization, loss masks, HF Dataset construction, and text/vision collators.
- `multimodal.py`: ordered image binding shared by training and native inference, processor-derived image token counts, and assistant loss masks. Preprocessed records retain paths and prompt IDs for native target preprocessing without storing pixel tensors. Optional per-record `reasoning_effort` overrides the shared template default for every turn, including the prefixes used to align assistant loss masks.
- `__init__.py`: public dataset and hidden-cache interfaces.

Processed caches use uncompressed Arrow IPC with the `.arrow` extension. Token IDs (including native vision prompt IDs) are stored as int32, and attention/loss masks as bit-packed Arrow bool. Existing field shapes and token values are preserved; Torch formatting supplies runtime tensors. Image paths and native image-token expansion remain unchanged.

Collators receive sequence-parallel dimensions explicitly. Training samplers and DataLoader construction belong to `training/data/loader.py`.

## Hidden capture

`hidden_capture.py` owns task assignment, batch preparation, target calls, reusable pinned buffers, asynchronous GPU-to-CPU transfer, bounded writer scheduling, and capture metrics.

The CLI is parsed in `scripts/data/capture_hidden_states.py`. Target execution, model scaling, and final normalization remain in `modeling/target`.

## Hidden cache

`hidden_cache.py` owns RawSample encoding and selective decoding, streaming tar writes and checksums, shard recovery, asynchronous durable commits, manifest publication and validation, sample-index validation, cache errors, atomic JSON writes, and persistence operations.

Atomic JSON replacement and durable commits retain their distinct synchronization behavior. Storage does not import capture orchestration or dataset readers.

## Hidden dataset

`hidden_dataset.py` provides RegenFullDataset, selective reads, bounded open-file lifetime, cached sample metadata, RegenFullCollator, metadata-based anchor eligibility, complete finite-value audits, and audit-receipt validation with spawned CPU workers.

Audit and normal reading share the same reader. Optional final-norm reconstruction calls the target adapter.

## Dependency flow

Conversation loading follows `dataset → parse → template`. Capture consumes datasets, target interfaces, and hidden-cache storage. Hidden datasets consume storage; storage does not import either consumer.

Caches store raw decoder features separately from normalized teacher features. Raw-tar bytes, tensor ownership, commit ordering, and sample ordering are preserved across module organization changes.
