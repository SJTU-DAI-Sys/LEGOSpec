"""Exercise the native packed engine and its online/offline entrypoints."""

import asyncio
import importlib.util
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch
from torch import nn

from legospec.modeling.target.adapters.gemma import GemmaTargetAdapter
from legospec.modeling.target.sglang import SGLangTrainingTargetModel
from legospec.modeling.target.training_target_model import get_training_target_model


@pytest.fixture
def native_module():
    class ServerArgs(SimpleNamespace):
        def __init__(self, **kwargs):
            super().__init__(page_size=1, **kwargs)

    class Request(SimpleNamespace):
        def set_extend_range(self, start, end):
            self.extend_range = (start, end)

        def init_next_round_input(self):
            self.fill_ids = self.origin_input_ids

        def extend_image_inputs(self, vision):
            self.multimodal_inputs = vision

    class Batch(SimpleNamespace):
        def prepare_for_extend(self):
            self.prepared = True

    class Processor(nn.Module):
        def forward(self, ids, hidden):
            return hidden

    class Runner:
        def __init__(self, *, model_config, server_args, **kwargs):
            self.model = nn.Linear(4, 4)
            self.model.logits_processor = Processor()
            self.model.set_eagle3_layers_to_capture = lambda ids: setattr(
                self.model, "capture_ids", ids
            )
            self.model_config, self.server_args = model_config, server_args
            self.device = "cpu"
            self.req_to_token_pool = SimpleNamespace(clear=Mock())
            self.token_to_kv_pool_allocator = SimpleNamespace(clear=Mock())
            self.fail = False
            self.teacher_padding = 0
            self.alloc_memory_pool = Mock()
            self.init_attention_backends = Mock()
            self.init_cuda_graphs = Mock()

        def forward(self, batch):
            assert batch.prepared
            if self.fail:
                raise RuntimeError("prefill failed")
            # Separate causal sums ensure adjacent requests never share context.
            values = torch.cat(
                [torch.tensor(list(r.origin_input_ids)).cumsum(0) for r in batch.reqs]
            )
            values = values.float()[:, None].expand(-1, 4)
            aux = torch.cat(
                [values + 10 * layer for layer in self.model.capture_ids],
                -1,
            )
            self.model.logits_processor(
                None,
                torch.nn.functional.pad(values + 100, (0, 0, 0, self.teacher_padding)),
            )
            return SimpleNamespace(
                logits_output=SimpleNamespace(
                    hidden_states=aux,
                    next_token_logits=torch.ones(len(batch.reqs), 32),
                )
            )

    publish = Mock()
    shim = {
        "sglang.srt.configs.model_config": SimpleNamespace(
            ModelConfig=SimpleNamespace(
                from_server_args=lambda args: SimpleNamespace(vocab_size=32)
            )
        ),
        "sglang.srt.distributed": SimpleNamespace(
            bootstrap=SimpleNamespace(init_layer_runtime=Mock())
        ),
        "sglang.srt.managers.overlap_utils": SimpleNamespace(
            FutureMap=lambda **kwargs: SimpleNamespace(**kwargs),
            resolve_forward_inputs=lambda batch, future: None,
        ),
        "sglang.srt.managers.schedule_batch": SimpleNamespace(
            Req=Request,
            ScheduleBatch=SimpleNamespace(init_new=lambda **kwargs: Batch(**kwargs)),
        ),
        "sglang.srt.mem_cache.cache_init_params": SimpleNamespace(
            CacheInitParams=SimpleNamespace
        ),
        "sglang.srt.mem_cache.radix_cache": SimpleNamespace(
            RadixCache=lambda params: params
        ),
        "sglang.srt.model_executor.forward_batch_info": SimpleNamespace(
            CaptureHiddenMode=SimpleNamespace(FULL=1),
            ForwardBatch=SimpleNamespace(
                init_new=lambda batch, runner, **kwargs: batch
            ),
        ),
        "sglang.srt.model_executor.model_runner": SimpleNamespace(ModelRunner=Runner),
        "sglang.srt.runtime_context": SimpleNamespace(
            SpawnRanks=SimpleNamespace,
            get_schedule=lambda: SimpleNamespace(page_size=1),
            publish=publish,
        ),
        "sglang.srt.sampling.sampling_params": SimpleNamespace(
            SamplingParams=SimpleNamespace
        ),
        "sglang.srt.server_args": SimpleNamespace(ServerArgs=ServerArgs),
        "sglang.srt.speculative.spec_info": SimpleNamespace(
            SpeculativeAlgorithm=SimpleNamespace(NONE=0)
        ),
    }
    path = (
        Path(__file__).parents[2] / "legospec/modeling/target/sglang_backend/capture.py"
    )
    name = "legospec.modeling.target.sglang_backend.capture_fixture"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict("sys.modules", shim):
        spec.loader.exec_module(module)
    module.publish = publish
    with (
        patch.object(module, "initialize_target_parallel") as initialize,
        patch.object(module, "get_tp_group", return_value="target-tp"),
        patch.object(module.dist, "get_world_size", return_value=2),
        patch.object(module.dist, "get_rank", return_value=1),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.dict("os.environ", {"MASTER_PORT": "29599"}),
    ):
        module.initialize = initialize
        yield module


def make_engine(module):
    return module.NativeCapture(
        "any-native-model",
        capture_layer_ids=[1, 3],
        hidden_size=4,
        adapter=GemmaTargetAdapter(),
        torch_dtype=torch.bfloat16,
        cache_dir="weights",
        trust_remote_code=True,
        attention_backend="triton",
        context_length=64,
        max_running_requests=2,
        max_total_tokens=128,
        mem_fraction_static=0.3,
    )


def test_native_engine_preserves_initialization_and_request_boundaries(native_module):
    engine = make_engine(native_module)
    args = engine.runner.server_args
    assert (
        args.tp_size == 2 and args.download_dir == "weights" and args.trust_remote_code
    )
    assert engine.runner.model.capture_ids == [1, 3]
    assert args.context_length == 64 and args.max_total_tokens == 128
    assert args.disable_cuda_graph and args.enable_return_hidden_states
    assert args.enforce_disable_flashinfer_allreduce_fusion
    native_module.initialize.assert_called_once_with(server_args=args, local_rank=0)
    assert native_module.publish.call_args.kwargs["ranks"].world_rank == 1
    assert all(not p.requires_grad for p in engine.runner.model.parameters())
    records = [
        dict(source_index=2, input_ids=torch.tensor([1, 2])),
        dict(source_index=9, input_ids=torch.tensor([4, 5, 6])),
    ]
    output = engine.generate_capture_data(records)
    assert output.token_offsets == [0, 2, 5] and output.packed
    expected = torch.tensor([1, 3, 4, 9, 15]).float()[:, None].expand(-1, 4)
    torch.testing.assert_close(output.hidden_states[1], expected + 10)
    torch.testing.assert_close(output.hidden_states[3], expected + 30)
    torch.testing.assert_close(output.final_hidden_state, expected + 100)
    assert output.packed_aux.data_ptr() == output.hidden_states[1].data_ptr()
    assert output.packed_last is output.final_hidden_state
    engine.runner.req_to_token_pool.clear.assert_called_once()
    engine.runner.token_to_kv_pool_allocator.clear.assert_called_once()


@pytest.mark.parametrize("padding", [0, 3])
def test_native_engine_removes_prefill_graph_teacher_padding(native_module, padding):
    engine = make_engine(native_module)
    engine.runner.teacher_padding = padding
    output = engine.generate_capture_data(
        [dict(source_index=0, input_ids=torch.tensor([1, 2]))]
    )
    expected = torch.tensor([101, 103]).float()[:, None].expand(-1, 4)
    torch.testing.assert_close(output.final_hidden_state, expected)
    assert output.packed_last.shape[0] == output.token_offsets[-1]


def test_native_multimodal_prefill_preserves_canonical_token_offsets(
    native_module, tmp_path
):
    from PIL import Image

    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (4, 3), color=(10, 20, 30)).save(image_path)
    engine = make_engine(native_module)
    model_config = engine.runner.model_config
    model_config.requires_mm_token_modalities = False
    processed = SimpleNamespace(input_ids=[1, 7, 7, 2])
    mrope = torch.arange(4).repeat(3, 1)
    vision = SimpleNamespace(mrope_positions=mrope, release_features=Mock())
    engine.mm_processor = SimpleNamespace(
        process_mm_data_async=AsyncMock(return_value=processed)
    )
    pack_vision = Mock(return_value=vision)
    engine.runner.model.pad_input_ids = Mock(return_value=array("q", [1, 27, 27, 2]))
    shim = {
        "sglang.srt.managers.io_struct": SimpleNamespace(
            GenerateReqInput=SimpleNamespace
        ),
        "sglang.srt.managers.mm_utils": SimpleNamespace(
            duplicate_pad_mm_input_ids=lambda ids, payload, pad: pad(ids, payload)
        ),
        "sglang.srt.managers.schedule_batch": SimpleNamespace(
            MultimodalInputs=SimpleNamespace(from_processor_output=pack_vision)
        ),
    }
    records = [
        dict(source_index=0, input_ids=torch.tensor([3, 4])),
        dict(
            source_index=1,
            input_ids=torch.tensor(processed.input_ids),
            vision={"image_paths": [str(image_path)], "prompt_ids": [1, 7, 2]},
        ),
    ]
    with asyncio.Runner() as loop, patch.dict("sys.modules", shim):
        engine.mm_loop = loop
        output = engine.generate_capture_data(records)
        assert output.token_offsets == [0, 2, 6]
        torch.testing.assert_close(
            output.final_hidden_state[:, 0],
            torch.tensor([103, 107, 101, 128, 155, 157.0]),
        )
        engine.mm_processor.process_mm_data_async.assert_awaited_once()
        request = engine.mm_processor.process_mm_data_async.await_args.kwargs
        assert len(request["image_data"]) == 1
        decoded_image = request["image_data"][0]
        assert isinstance(decoded_image, Image.Image)
        assert decoded_image.size == (4, 3)
        assert decoded_image.mode == "RGB"
        assert decoded_image.getpixel((0, 0)) == (10, 20, 30)
        assert request["input_text"] == [1, 7, 2]
        pack_vision.assert_called_once_with(
            processed, requires_mm_token_modalities=False
        )
        vision.release_features.assert_called_once()
        assert records[1]["input_ids"].tolist() == [1, 7, 7, 2]

        records[1]["input_ids"] = torch.tensor([1, 8, 8, 2])
        with pytest.raises(ValueError, match="disagrees with supervision"):
            engine.generate_capture_data(records)


def test_native_engine_releases_pools_on_forward_failure(native_module):
    engine = make_engine(native_module)
    engine.runner.fail = True
    with pytest.raises(RuntimeError, match="prefill failed"):
        engine.generate_capture_data(
            [dict(source_index=0, input_ids=torch.tensor([1, 2]))]
        )
    engine.runner.req_to_token_pool.clear.assert_called_once()
    engine.runner.token_to_kv_pool_allocator.clear.assert_called_once()


def test_same_factory_serves_packed_collection_and_padded_training(native_module):
    config = SimpleNamespace(
        model_type="gemma4_unified_text", num_hidden_layers=4, hidden_size=4
    )
    with (
        patch(
            "legospec.modeling.config_utils.load_text_model_config", return_value=config
        ),
        patch.dict(
            "sys.modules",
            {"legospec.modeling.target.sglang_backend.capture": native_module},
        ),
    ):
        target = get_training_target_model(
            "fixture", backend="sglang", capture_layer_ids=[3, 1], context_length=64
        )
    assert isinstance(target, SGLangTrainingTargetModel)
    assert isinstance(target.adapter, GemmaTargetAdapter)
    ids = torch.tensor([[1, 2, 0], [4, 5, 6]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    online = target.generate_training_data(ids, mask, mask, return_logits=False)
    offline = target.generate_capture_data(
        [dict(source_index=i, input_ids=ids[i, : int(mask[i].sum())]) for i in range(2)]
    )
    for layer in [1, 3]:
        torch.testing.assert_close(
            online.hidden_states[layer][mask.bool()], offline.hidden_states[layer]
        )
        assert not torch.is_inference(online.hidden_states[layer])
    torch.testing.assert_close(
        online.final_hidden_state[mask.bool()], offline.final_hidden_state
    )
    projection = nn.Linear(4, 2)
    projection(online.hidden_states[1]).sum().backward()
    assert projection.weight.grad is not None


@pytest.mark.parametrize("model_type", ["gemma4_unified_text", "qwen3"])
def test_offline_collector_uses_shared_loader_and_distributed_setup(
    tmp_path, model_type
):
    import legospec.data.dataset as data_module
    from transformers import AutoTokenizer

    import legospec.args as arguments
    import legospec.distributed as distributed
    import legospec.modeling.target as target_api
    from legospec.data import hidden_capture
    from legospec.data.hidden_capture import run_generation

    data = tmp_path / "prompts.json"
    data.write_text("[]")
    config = SimpleNamespace(model_type=model_type, num_hidden_layers=4, hidden_size=4)
    args = SimpleNamespace(
        data_columns=None,
        cache_dir=str(tmp_path / "cache"),
        target_model_path="fixture",
        model_download_dir="model-cache",
        trust_remote_code=True,
        target_model_backend="sglang",
        recompute_gemma4_final_norm=False,
        tp_size=2,
        dist_timeout=30,
        output_path=str(tmp_path / "output"),
        data_path=str(data),
        target_layer_ids=[1],
        max_length=63,
        batch_size=2,
        resume=False,
    )
    tokenizer = SimpleNamespace(pad_token_id=0)
    options = SimpleNamespace(
        to_kwargs=lambda: dict(
            context_length=None, max_running_requests=None, max_total_tokens=None
        )
    )
    with (
        patch(
            "legospec.modeling.config_utils.load_text_model_config", return_value=config
        ),
        patch.object(distributed, "init_distributed") as initialize,
        patch.object(distributed, "destroy_distributed") as destroy,
        patch.object(distributed, "get_dp_group", return_value="dp"),
        patch.object(hidden_capture.dist, "get_rank", return_value=0),
        patch.object(hidden_capture.dist, "get_world_size", return_value=1),
        patch.object(hidden_capture.dist, "new_group", return_value="cpu"),
        patch.object(hidden_capture.dist, "barrier"),
        patch.object(AutoTokenizer, "from_pretrained", return_value=tokenizer),
        patch.object(arguments.SGLangBackendArgs, "from_args", return_value=options),
        patch.object(
            target_api, "get_training_target_model", return_value=object()
        ) as load,
        patch.object(
            data_module,
            "load_training_json",
            side_effect=RuntimeError("stop after construction"),
        ),
    ):
        with pytest.raises(RuntimeError, match="stop after construction"):
            run_generation(args, None)
    initialize.assert_called_once_with(timeout=30, tp_size=2)
    destroy.assert_called_once()
    load.assert_called_once_with(
        "fixture",
        backend="sglang",
        capture_layer_ids=[1, 3],
        torch_dtype=torch.bfloat16,
        device=None,
        cache_dir="model-cache",
        trust_remote_code=True,
        context_length=64,
        max_running_requests=2,
        max_total_tokens=126,
    )


def test_default_training_backend_keywords_match_pinned_sglang():
    import argparse
    import inspect
    from legospec.args import SGLangBackendArgs

    server = pytest.importorskip("sglang.srt.server_args")
    parser = argparse.ArgumentParser()
    SGLangBackendArgs.add_args(parser)
    options = SGLangBackendArgs.from_args(parser.parse_args([])).to_kwargs()
    inspect.signature(server.ServerArgs).bind_partial(model_path="fixture", **options)


def test_training_target_passes_timeout_minutes_as_seconds(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from legospec.training.target import setup

    args = SimpleNamespace(
        target_model_path="model",
        trust_remote_code=False,
        target_model_backend="sglang",
        dist_timeout=65,
        max_length=8192,
        batch_size=2,
    )
    monkeypatch.setattr(
        setup, "load_text_model_config", lambda *a, **k: SimpleNamespace()
    )
    monkeypatch.setattr(
        setup.SGLangBackendArgs,
        "from_args",
        lambda a: SimpleNamespace(
            to_kwargs=lambda: dict(max_running_requests=None, max_total_tokens=None)
        ),
    )
    constructor = Mock()
    monkeypatch.setattr(setup, "get_training_target_model", constructor)
    setup.build_target_model(args, [])
    assert constructor.call_args.kwargs["dist_timeout"] == 3900


def test_native_tp_groups_inherit_server_timeout(monkeypatch):
    from datetime import timedelta
    from types import SimpleNamespace
    from unittest.mock import Mock, patch
    from legospec.modeling.target.sglang_backend import parallel
    import legospec.distributed as distributed

    timeouts = []
    state = SimpleNamespace(_WORLD=None, _MODEL_PARALLEL_GROUP_TIMEOUT=None)

    def coordinator(**kwargs):
        timeouts.append(state._MODEL_PARALLEL_GROUP_TIMEOUT)
        return SimpleNamespace()

    state.GroupCoordinator = coordinator
    context = SimpleNamespace(override_permanently=Mock())
    shim = {
        "sglang.srt.distributed": SimpleNamespace(parallel_state=state),
        "sglang.srt.layers.dp_attention": SimpleNamespace(
            initialize_dp_attention=Mock()
        ),
        "sglang.srt.runtime_context": SimpleNamespace(get_parallel=lambda: context),
    }
    monkeypatch.setattr(parallel.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        parallel.dist, "get_world_size", lambda group=None: 2 if group else 16
    )
    monkeypatch.setattr(parallel.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(parallel.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(parallel.dist, "get_process_group_ranks", lambda group: [0, 1])
    monkeypatch.setattr(distributed, "get_tp_group", lambda: "tp")
    monkeypatch.setattr(distributed, "get_disaggregated_topology", lambda: None)
    with patch.dict("sys.modules", shim):
        parallel.initialize_target_parallel(
            server_args=SimpleNamespace(tp_size=2, dist_timeout=3900), local_rank=0
        )
    assert timeouts == [timedelta(seconds=3900)] * 2


def test_multimodal_initialization_owns_native_embedding_cache(native_module):
    cache_init = Mock()
    config = SimpleNamespace(
        vocab_size=32, is_multimodal=True, hf_config=SimpleNamespace()
    )
    shim = {
        "sglang.srt.environ": SimpleNamespace(
            envs=SimpleNamespace(
                SGLANG_VLM_CACHE_SIZE_MB=SimpleNamespace(get=lambda: 7)
            )
        ),
        "sglang.srt.managers.mm_schedule": SimpleNamespace(
            init_mm_embedding_cache=cache_init
        ),
        "sglang.srt.managers.multimodal_processor": SimpleNamespace(
            import_processors=Mock(), get_mm_processor=Mock(return_value=object())
        ),
        "sglang.srt.managers.tokenizer_manager": SimpleNamespace(
            get_processor_wrapper=lambda: object()
        ),
    }
    with (
        patch.dict("sys.modules", shim),
        patch.object(
            native_module.ModelConfig, "from_server_args", return_value=config
        ),
    ):
        engine = native_module.NativeCapture(
            "vlm",
            capture_layer_ids=[1],
            hidden_size=4,
            adapter=GemmaTargetAdapter(),
            multimodal=True,
            attention_backend="triton",
        )
    cache_init.assert_called_once_with(7 * 1024 * 1024)
    assert engine.mm_processor is not None
    assert not engine.runner.model.training
    engine.mm_loop.close()
