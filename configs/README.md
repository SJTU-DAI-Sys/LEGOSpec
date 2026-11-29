# Model recipes

LEGOSpec uses two configuration files:

- A **JSON model recipe** selects Context, Backbone, Proposal, and Objective.
- A **YAML launcher** selects model/data paths, GPUs, batching, optimizer, logging, and checkpoint settings.

Start with the complete launcher example in the [training guide](../scripts/train/README.md#example-training-run). Set `arguments.draft_config` to a JSON recipe in this directory.

## Choose a recipe

- [DFlux](dflux.json): SWA–GQA hybrid backbone (4× SWA-512 + 1× full GQA) with block-local grouped convolution, residual corrector, and soft-CE + D-PAL supervision.
- [DFlash](dflash.json): original DFlash recipe with five full GQA layers, parallel proposal, and decayed hard-CE loss.
- [DFlash2](dflash2.json): original DFlash2 recipe with five full GQA layers, block-local grouped convolution, candidate-only top-k selector, and base + final hard-CE losses.
- [DSpark](dspark.json): original DSpark recipe with five full GQA layers, low-rank Markov proposal, and weighted hard-CE + L1 loss.
- [EAGLE3](composable_eagle3.json): autoregressive drafting.
- [Parallel + D-PAL](composable_parallel_dpal_renyi.json): five GQA layers, parallel token prediction, and D-PAL supervision.
- [RNN + D-PAL](composable_rnn_dpal_renyi.json): an RNN proposal with D-PAL supervision.
- ... Many combinations! Build your own draft.

Inspect the selected recipe before changing targets. Target layer IDs are zero-based decoder layer indices. Hidden size, vocabulary, RoPE, and mask token need to match the intended draft/target pair. Draft and target backbone type and head layouts may differ.

## Attention settings

Attention is described by family, variant, and access:

```json
{"attention": {"family": "dense", "variant": "gqa", "access": "swa"}}
```

Dense attention includes MHA, GQA, and MQA; latent attention uses MLA. Full, sliding-window (`swa`), and DSA access are available for supported dense/latent combinations. Set shared parameters in `attention_configs` and `access_configs`.

GDN and KDA use the linear family and include gated block attention internally. See [attention configuration](../docs/ATTENTION_CONFIG.md) for supported fields and combinations.

For YAML fields, launch commands, online/offline modes, and checkpoint settings,
see [training and launcher configuration](../scripts/train/README.md).
