# Model recipes

Select a JSON recipe with `arguments.draft_config` in your [training launcher](../scripts/train/README.md#example-training-run). JSON configures Context, Backbone, Proposal, and Objective; YAML configures paths, GPUs, and training settings.

## Choose a recipe

- [DFlux](dflux.json): four SWA-512 layers and one full GQA layer, grouped convolution, residual corrector, and soft-CE + D-PAL loss.
- [DFlash](dflash.json): five full GQA layers, parallel proposal, and decayed hard-CE loss.
- [DFlash2](dflash2.json): five full GQA layers, grouped convolution, top-k candidate selector, and base + final hard-CE losses.
- [DSpark](dspark.json): five full GQA layers, low-rank Markov proposal, and hard-CE + L1 loss.
- [EAGLE3](composable_eagle3.json): autoregressive drafting.
- [Parallel + D-PAL](composable_parallel_dpal_renyi.json): five GQA layers, parallel proposal, and D-PAL loss.
- [RNN + D-PAL](composable_rnn_dpal_renyi.json): RNN proposal with D-PAL loss.

When changing targets, check target layer IDs, hidden size, vocabulary, RoPE, and mask token. Layer IDs are zero-based. Draft and target attention layouts may differ.

## Attention and proposals

Set each layer's attention family, variant, and access:

```json
{"attention": {"family": "dense", "variant": "gqa", "access": "swa"}}
```

Set shared parameters in `attention_configs` and `access_configs`. Dense attention supports MHA/GQA/MQA; latent attention uses MLA; linear attention uses GDN/KDA. See [attention configuration](../docs/ATTENTION_CONFIG.md) for supported combinations.

`backbone.schedule` is `parallel` by default; EAGLE3 uses `autoregressive`.

- `proposal.type: selector` selects among top-k candidates and uses `selector_losses`.
- `proposal.type: residual_corrector` corrects full-vocabulary logits and uses `corrector_losses`.

Both accept `rank`, `top_k`, and `stop_gradient`, with `base` and `final` loss branches.
