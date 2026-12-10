# DFlux-enabled SGLang wheel

`uv sync --extra sglang` installs `sglang==0.5.21+dflux.2` from the
[LEGOSpec release](https://github.com/SJTU-DAI-Sys/LEGOSpec/releases/tag/sglang-0.5.21-dflux.2).
A separate SGLang source checkout is not required. The release includes the wheel
and SHA256SUMS. It contains native Qwen4 config normalization, attention-input
capture, DFlux decoding and schema-aware tool parsing.

For an OpenAI-compatible Qwen4 server, select `--tool-call-parser qwen4` and
`--reasoning-parser qwen4`; preserve special delimiters using the request's
`skip_special_tokens: false`. Native inference parses original control token IDs.
DFlux configuration mapping stays local to SGLang so generic HF exports keep
using their own LEGOSpec configuration.

`qwen4-tools.patch` documents changes for source maintainers. It is already
included in the wheel; do not apply it to an installed package. To rebuild the
corresponding companion source checkout:

```bash
SETUPTOOLS_SCM_PRETEND_VERSION=0.5.21+dflux.2 SGLANG_BUILD_RUST_EXTS=none python -m build --wheel --no-isolation
```

This customization wheel is pure Python. GPU kernels come from its separately
declared CUDA dependencies, including `sglang-kernel==0.4.7`.
