# Using a LEGOSpec draft

A draft combines selected target hidden states, runs its backbone, and proposes tokens. The matching target provides the shared token embedding and output head.

## Load a checkpoint

```python
import torch
from legospec import LegoSpecConfig, LegoSpecModel

path = "/path/to/draft/current"
config = LegoSpecConfig.from_pretrained(path)
draft = LegoSpecModel.from_pretrained(
    path, config=config, dtype=torch.bfloat16
).cuda().eval()
```

Project-format checkpoints contain configuration and weights. Loading through these classes uses the installed LEGOSpec implementation directly.

## Generate with a Qwen3 target

This example is for a Qwen3 causal language model with decoder layers at `target.model.layers`, and a draft trained for that exact target. It accepts one nonempty, unpadded prompt per call. Other target architectures may need different feature capture or embedding/head semantics; this helper is not a universal wrapper for Gemma or multimodal targets.

After loading `draft` above:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

target_path = "/path/to/Qwen3-4B"
tokenizer = AutoTokenizer.from_pretrained(target_path)
target = AutoModelForCausalLM.from_pretrained(
    target_path, dtype=torch.bfloat16
).cuda().eval()

text = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Explain speculative decoding briefly."}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
input_ids = tokenizer(
    text, return_tensors="pt", add_special_tokens=False
).input_ids.cuda()
eos = target.generation_config.eos_token_id
stop_ids = [] if eos is None else eos if isinstance(eos, list) else [eos]

with torch.inference_mode():
    output_ids = draft.spec_generate(
        target,
        input_ids,
        max_new_tokens=128,
        stop_token_ids=stop_ids,
        temperature=0.0,
        top_p=1.0,
        seed=42,
    )

print(tokenizer.decode(
    output_ids[0, input_ids.shape[1]:], skip_special_tokens=True
))
```

`spec_generate` returns the prompt followed by generated tokens. Set a positive temperature for stochastic sampling. The verifier applies probabilistic acceptance and residual sampling. `draft.get_last_decode_stats()` returns the most recent decode statistics.

## Draft generation methods

The loaded draft is a `LegoSpecModel`. The generation loop calls its `prefill(input_ids, target_hidden_states, anchor_token_id, shared_ops=...)`, `propose(state, temperature, top_p, generator, shared_ops=...)`, and `commit(state, target_hidden_states, accepted_tokens, next_anchor_token_id, shared_ops=...)` methods. `prefill` returns a request-local `GenerationState`; it is passed explicitly to later calls rather than stored on the model. `propose` returns draft IDs (excluding the anchor) and the actual sampling distributions. `commit` receives target features for the anchor and accepted prefix; the next anchor has not yet passed through the target. Parallel and autoregressive backbone schedules are handled inside the model.

## Work with features directly

Import `DraftInputs`, `SharedOps`, and `DraftState` from `legospec.modeling.draft`.

- `target_hidden_states`: selected raw decoder features, shaped `[N, S, T*D]` or `[N, S, T, D]`.
- `draft_embeddings`: target token embeddings for the anchor and draft slots, shaped `[N, A*Q, D]`.
- `anchor_positions` and `block_keep_mask`: absolute anchor positions and validity, shaped `[N, A]`.
- `mode="features"`: return draft features without a vocabulary projection.
- `mode="teacher_forcing"`: score supervised slots; selector and residual-corrector recipes also need predecessor IDs.
- `mode="sample"`: propose tokens using the shared output head and required anchor IDs.

Here, N is batch size, S is history length, T is the number of selected target layers, A is the number of anchors, and Q is block size. A block contains an anchor plus Q−1 prediction slots. Context positions are absolute; cached calls supply newly confirmed history.

Both backbone schedules use the same split computation interface:
`features = model.forward_features(inputs, shared_ops=shared)` followed by
`output = model.score(features, inputs, shared_ops=shared)`.
Training can supply `DraftInputs.input_ids` with `draft_embeddings=None`;
the model constructs its schedule-specific inputs. Parallel inputs may instead
provide precomputed draft embeddings. Training owns supervision layouts, chunking,
teacher distributions and objectives; it does not call proposal modules directly.

Autoregressive features retain raw feedback hidden states; `score` applies their
final norm. Parallel features already include the backbone final norm and anchor
slots. The model owns this distinction so feedback computation and parameter names
remain unchanged.

During HF inference, parallel proposals call `prepare` once per block and
`score_step` for each sampled predecessor. Vocabulary base logits and transition
candidate lattices are reused. Recurrent proposal state is local to that block.
Sampling preserves the request RNG, temperature, top-p, and actual conditional
probabilities returned to the verifier.

`GenerationState.confirmed_length` excludes the next anchor.
`materialized_length` records confirmed history already written to the draft
cache; it excludes temporary autoregressive proposal entries.
Autoregressive `commit` rebuilds confirmed state immediately. Parallel `commit`
stores `pending_target_hidden_states` and `pending_position_ids`, consumed once
by the next `propose`. This is logical confirmation with deferred cache
materialization, not a second backbone pass.


## Configure a model

See the [recipe guide](../../../configs/README.md) and [model structure](../DESIGN.md). Context, Backbone, and Proposal form the forward path; Objective supplies training losses separately.

### Backbone schedule

`backbone.schedule` is `parallel` (the default) or `autoregressive`. EAGLE3 uses an autoregressive backbone: each draft step consumes the previous draft hidden state and token embedding. DFlash and DFlux use a parallel backbone that computes the block in one pass. The loaded model exposes the resolved value as `model.backbone_schedule`. This setting describes backbone execution, independently of proposal sampling: DFlux can sample tokens sequentially with its residual corrector while keeping a parallel backbone.

### Selector and residual corrector

Use proposal.type=selector for candidate-only selection (the DFlash2 recipe).
Its final distribution is normalized over top-K candidates, and its training
objective is selector_losses with base and final branches.

Use proposal.type=residual_corrector for DFlux. It adds candidate transition
corrections to the full-vocabulary base logits; tokens outside top-K retain their
base logits. Its training objective is corrector_losses with base and final
branches. Both types accept rank, top_k and stop_gradient. Their distribution
support is fixed by type, with no selector_mode setting.

Checkpoint keys use proposal.candidate_selector.* for selection and
proposal.residual_corrector.* for correction. The two proposals share transition
math and block preparation, but have separate scoring and sampling implementations.
