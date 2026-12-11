![LEGOSpec logo](assets/legospec_logo.svg)

# LEGOSpec

**A Composable and Efficient Framework for Speculative Draft Design and Training**

<p align="center">
  <a href="https://arxiv.org/abs/2611.33004"><img alt="Paper" src="https://img.shields.io/badge/Paper-arXiv-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white"></a>
  <a href="https://huggingface.co/collections/SJTU-DAI-Sys/legospec"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-DFlux-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black"></a>
  <a href="https://github.com/SJTU-DAI-Sys/LEGOSpec/compare"><img alt="Pull Request" src="https://img.shields.io/badge/Pull%20Request-Welcome-2EA44F?style=for-the-badge&logo=github&logoColor=white"></a>
</p>

LEGOSpec trains and evaluates speculative draft models. Compose a draft from **Context**, **Backbone**, **Proposal**, and **Objective** components, using shared data preparation and training workflows.

The framework collects building blocks from [DFlare](https://arxiv.org/abs/2606.02091),
[DFlash](https://arxiv.org/abs/2602.06036), [DSpark](https://arxiv.org/abs/2607.05147),
[DFlash2](https://inco.ai/blog/dflash2/), [DLite](https://arxiv.org/abs/2610.23787),
[DistillSpec](https://arxiv.org/abs/2310.08461), [LK Loss](https://arxiv.org/abs/2602.23881),
[D-PACE](https://arxiv.org/abs/2605.18810), [D-PAL](https://arxiv.org/abs/2610.28355),
[MLA](https://arxiv.org/abs/2405.04434), [GDN](https://arxiv.org/abs/2412.06464),
[DSA](https://arxiv.org/abs/2512.02556), and related work.
Draft components can be mixed arbitrarily, and the draft may use a backbone
and attention layout that differs from the target.

[DFlux](https://huggingface.co/collections/SJTU-DAI-Sys/legospec) is a provided
recipe with a convolution-equipped SWA–GQA backbone, Residual Corrector, and
hierarchical supervision.

![LEGOSpec overview](assets/overview.png)

## Install

Use Linux, Python 3.11, and [uv](https://docs.astral.sh/uv/). GPU execution
requires an NVIDIA driver compatible with the pinned CUDA 13 PyTorch runtime.

Choose an environment from the repository root:

```bash
uv sync                  # Basic HF inference and benchmarks
uv sync --extra sglang   # HF + native SGLang inference
uv sync --extra train    # Full training, including the SGLang backend
```

Then activate it:

```bash
source .venv/bin/activate
```



## Features

- **[Data preparation](scripts/data/README.md)** — Convert source datasets,
generate target responses, and capture hidden-state caches for offline training.
- **[Draft design and training](scripts/train/README.md)** — Select a
[model recipe](configs/README.md), configure a YAML launcher, train with online
or cached target features, and save or resume complete training checkpoints.
- **[HF inference](scripts/eval/README.md)** — Load LEGOSpec drafts
and run target-only or speculative generation. The current HF target entrypoint
supports Qwen3 text models.
- **[SGLang inference](scripts/eval/README.md)** —
Run DFlux with the native SGLang engine, tensor parallelism, or a serving endpoint.
- **[Benchmarks](scripts/eval/README.md)** — Compare
autoregressive and speculative throughput on local requests or automatically
downloaded datasets, including multi-turn conversations. HF and SGLang report
their respective timing and acceptance metrics.

Each linked guide contains the commands, configuration examples, and output
descriptions for that feature.

## Citation

```bibtex
@article{wang2026legospec,
  title={LEGOSpec: A Composable and Efficient Framework for Speculative Draft Design and Training},
  author={Wang, Hanzhen and Xu, Jiaming and Dai, Guohao},
  journal={arXiv preprint arXiv:2611.33004},
  year={2026}
}
```

## Qwen4 and tools

Qwen4 uses the native SGLang target adapter and segment tokenizer for training,
feature capture and DFlux inference. Follow [Qwen4 setup](docs/QWEN4_TRAINING.md)
and the [SGLang wheel guide](integrations/sglang/README.md). The pinned release
wheel is installed automatically by `uv sync --extra sglang`.

Structured conversations preserve tool schemas, calls and replies. Engine-native
`input_ids/generated_ids` traces support exact continuation-only supervision.
[Native generation](scripts/eval/README.md#qwen4-tools) and
[regeneration](scripts/data/README.md#regenerating-tool-continuations) accept an
explicit Python executor and enforce shared token and tool-round budgets.
