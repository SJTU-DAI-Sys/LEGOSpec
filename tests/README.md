# Running tests

Install from the repository root:

```bash
uv sync --group test
source .venv/bin/activate
```

For training tests, use `uv sync --extra train --group test`; add `--extra hopper` for GDN on Hopper. Native SGLang tests use `--extra sglang --group test`.

## Run

HF inference and benchmarks:

```bash
python -m pytest tests/unit/test_hf_eval.py tests/unit/test_eval_datasets.py tests/unit/test_block_generation.py -q
```

Full CPU suite with training dependencies:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -m pytest tests/unit -q -rs
```

With an available GPU:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python -m pytest tests/unit -q -rs
```

Use `-k selector` to select a topic. Tests skip when required hardware or optional dependencies are unavailable. Generated files and compilation caches go under `tmp_exp/artifacts/`.

## Test files

- `unit/`: correctness and regression tests.
- `reference/`: fixed D-PAL/EAGLE3 sources, verifier, numerical fixtures, and provenance JSON files.
- `conftest.py`: shared temporary-storage setup.

Keep reference notices, licenses, revisions, and hashes. Do not change reference math to make a test pass.

[Deferred tests](../development/README.md) are outside default test discovery. Run [inference benchmarks](../scripts/eval/README.md#benchmark-evaluation) for decoding speed and acceptance.
