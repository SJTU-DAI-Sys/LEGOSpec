# Modeling

This package implements draft computation, frozen-target execution, configuration, and KV caches. Public model classes are `LegoSpecConfig` and `LegoSpecModel`. Training loops and dataset storage live outside this package.

## Shared utilities

- `config_utils.py`: target/text configuration loading and Qwen3.5/3.6 draft configuration derivation.
- `kv_cache.py`: preallocated target KV caches.
- `__init__.py`: package entrypoint.

## Draft configuration and execution

Within `draft/`:

- `configuration.py`: serializable configuration and default target-layer selection.
- `recipe.py`: recipe fields, defaults, supported combinations, objective settings, and expansion into per-layer execution parameters.
- `modeling.py`: Context → Backbone → Proposal orchestration, shared `forward_features`/`score` interfaces, request-local `prefill`/`propose`/`commit`, and the convenience generation call into `legospec.inference`.
- `contracts.py`: inputs, component outputs, shared embedding/head contracts, per-block `PreparedProposal` work, and `GenerationState` with confirmed/materialized lengths and pending confirmed features.
- `export.py`: optional standalone Transformers source-bundle export.
- `__init__.py`: model, configuration, input/output, and state exports.

## Context

`draft/context/fusion.py` implements concatenation followed by projection, and scalar/channelwise gated fusion. Context returns a target-feature tensor for each backbone layer. The package entrypoint builds the configured context.

## Backbone

Within `draft/backbone/`:

- `model.py`: layer traversal, indexer integration, and state publication; each Layer combines normalization, attention, residual connections, optional convolution, and MLP.
- `convolution.py`: grouped dynamic convolution and initialization.
- `state.py`: dense/latent/indexer caches, DraftState, AutoregressiveState, and rollback.
- `autoregressive.py`: shared autoregressive scheduling, masks, and state extension.

The backbone schedule is `parallel` or `autoregressive`, exposed on the loaded model as `backbone_schedule`. It describes backbone execution, independently of sequential proposal sampling.

Layers own independent attention modules. Linear-attention position additions precede input normalization and the residual path. Confirmed-history state is published after successful execution of all layers.

## Attention

Within `draft/backbone/attention/`:

- `base.py`: shared dense/latent softmax execution, KV commits, and backend dispatch.
- `dense.py`: MHA/GQA/MQA projections and RoPE.
- `latent.py`: MLA projections, expanded computation, absorbed inference, and latent caches.
- `linear/recurrence.py`: GDN/KDA history mixers, internal convolution, decay, scans, and output projection.
- `linear/block.py`: bidirectional block attention with per-head gates.
- `linear/events.py`: confirmed-context write and draft-read event layouts.
- `linear/cache.py`: recurrent states, convolution tails, and confirmed-prefix commits.
- `access/visibility.py`: position, document, and validity masks for full/SWA/DSA access.
- `access/indexer.py`: anchor-query history scoring, top-k selection, and auxiliary supervision.
- `access/dsa.py`: selected-KV gathering and attention/teacher statistics.
- `backends/flex.py`: FlexAttention compilation, masks, and kernel options.

Family selects parameterization, access selects visible history, and backend selects execution. GDN/KDA share Q/K/V/O projections between history reads and gated block attention; block reads do not write recurrent history.

## Proposal

Within `draft/proposal/`:

- `parallel.py`: independent vocabulary projections and shared output handling.
- `markov.py`: low-rank predecessor biases and Markov/RNN proposals.
- `sequential.py`: sequential hidden-replacement proposals.
- `transition.py`: shared low-rank transition scorer and block-local lattice preparation.
- `selector.py`: candidate-only selection (SelectorProposal, candidate_selector parameters).
- `corrector.py`: full-vocabulary residual correction (ResidualCorrectorProposal, residual_corrector parameters).
- `sampling.py`: probability processing, sampling, and request seeds.

## Objective

Within `draft/objective/`:

- `base.py`: supervision contracts and position weighting.
- `outputs.py`: additive loss/metric numerators and denominators.
- `token.py`: token CE, KL, TV, L1, NLA, and candidate CE.
- `block.py`: cross-position D-PACE, E2E-TV, and D-PAL objectives, including D-PAL credit, local actors, and custom gradients.
- `composition.py`: named loss branches, selector/corrector base-final losses, and weighted objectives.
- `vocab.py`: teacher distributions, indexed projections, and temporary reuse.
- `kernels.py`: shared vocabulary-loss kernels and compilation.

Objectives are independent of training orchestration. Training consumes their additive outputs for accumulation and distributed reduction.

## Frozen targets

Within `target/`:

- `training_target_model.py`: backend construction and feature-output contracts.
- `hf.py`: Hugging Face loading, forwards, layer capture, and shared components.
- `sglang.py`: SGLang entrypoint and packed-to-padded output adaptation.
- `components.py`: embeddings/output heads, scaling/softcap, vocabulary TP communication, and component loading.
- `adapters/base.py`: default model structure and feature semantics.
- `adapters/gemma.py`: Gemma scaling, softcap, configuration, and final-norm reconstruction.
- `adapters/qwen35.py`: Qwen3.5/3.6 native capture differences.
- adapters/qwen4.py: native SGLang capture of the selected decoder layers' 2048-wide attention inputs after gated residual mixing. Final teacher features are the separate LM-head input, after the final gated mixer.
- `sglang_backend/capture.py`: packed prefill, request boundaries, feature capture, native multimodal embedding-cache initialization, and KV-pool lifetime.
- `sglang_backend/parallel.py`: collocated/disaggregated process-group integration.

Adapter-defined context features and final LM-head input features are separate outputs. Qwen4 layer IDs are zero-based attention-input locations, not decoder-output locations. Adapters own model semantics; backends own execution and resources. Online training and offline collection share the target interface.

`target/custom_backend/` contains architecture-specific model implementations; the unified HF/SGLang constructors do not currently select them. OPD implementations are deferred under repository-level `development/`.

## Inference boundary

`legospec/inference/hf.py` owns HF inference loading and raw layer capture. `inference/generate.py` owns target execution, probabilistic verification, stopping, and request state lifetimes. Draft scheduling and confirmed-state updates are methods on `LegoSpecModel`, with the cursor passed explicitly. CLI entrypoints and throughput evaluation live under `scripts/eval/`: `generate.py` for single-prompt generation, `benchmark.py` for paired AR/speculative throughput, and `datasets.py` for local/built-in request loading. These consumers reuse the draft model and do not implement a second backbone or proposal. The initial HF entrypoint supports Qwen3 text targets.

## Shared execution contract

Training calls `LegoSpecModel.forward_features` and `score` for both backbone
schedules. The model owns masked block construction, rollout dispatch, proposal
input layouts and output normalization. Training retains supervision, packing,
chunking and objective calculation. Autoregressive raw feedback hidden remains
distinct from normalized vocabulary-scoring hidden.

Draft commit is logical confirmation. Autoregressive commit materializes confirmed
target features immediately after discarding speculative state. Parallel commit
queues confirmed features; the next proposal consumes them once in its backbone
pass. `confirmed_length` and `materialized_length` expose this distinction.
Native Qwen4 DFlux decoding configures the same attention-input capture through the SGLang `set_dflash_layers_to_capture` interface; layer IDs and the feature contract are identical to training capture.

`inference/tools.py` owns the shared optional tool executor lifecycle and
assistant token/round budgets for native generation and regeneration. Native
Qwen4 decoding distinguishes protocol control IDs from literal text and uses
the companion SGLang detector for schema-aware argument values. External
applications supply executors; the model/verifier does not execute tools.
