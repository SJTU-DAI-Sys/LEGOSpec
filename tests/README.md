# Running tests

Install the base HF environment and test tools from the repository root:

```bash
uv sync --group test
source .venv/bin/activate
```

For the full training suite, use `uv sync --extra train --group test`. Add
`--extra hopper` for GDN coverage on Hopper GPUs. Native SGLang runtime tests
can use `uv sync --extra sglang --group test`.

Run the HF inference tests in the base environment:

```bash
python -m pytest tests/unit/test_hf_eval.py tests/unit/test_eval_datasets.py tests/unit/test_block_generation.py -q
```

With the training dependencies installed, run CPU coverage:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -m pytest tests/unit -q -rs
```

Run with an available CUDA device:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python -m pytest tests/unit -q -rs
```

Tests that require unavailable hardware or optional dependencies report skips. Use `-k` to select a topic, for example `-k selector`.

The suite covers model outputs and gradients, attention and cache state, data loading, training losses, distributed protocols, checkpoint restoration, and export. These checks do not measure end-to-end decoding speed or acceptance on a language-model benchmark.

- `unit/` contains runnable correctness and regression tests.
- `reference/` contains small fixed numerical references and source provenance.
- `conftest.py` configures shared fixtures and temporary storage.

Generated files and default compilation caches are written under `tmp_exp/artifacts/`.

HF inference and benchmark regression coverage: `python -m pytest tests/unit/test_hf_eval.py tests/unit/test_eval_datasets.py tests/unit/test_block_generation.py -q`. Fixtures use tiny random models and local synthetic requests; throughput experiments belong in `tmp_exp/`.

## SGLang DFlux entrypoints

`test_sglang_eval.py` checks native engine options, shared multi-turn prompts,
AR replay, and batch-weighted throughput/counter aggregation without model downloads.
SGLang kernel regressions run from the fork against the installed wheel.
