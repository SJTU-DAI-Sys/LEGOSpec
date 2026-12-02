"""Packed prefill using SGLang native aux capture and a LEGOSpec TP mesh."""

import asyncio
import os
from array import array
from types import SimpleNamespace

import torch
import torch.distributed as dist
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.distributed import bootstrap
from sglang.srt.managers.overlap_utils import FutureMap, resolve_forward_inputs
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import SpawnRanks, get_schedule, publish
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from legospec.distributed import get_tp_group

from .parallel import initialize_target_parallel


class NativeCapture:
    def __init__(
        self,
        model_path,
        *,
        capture_layer_ids,
        hidden_size,
        adapter,
        torch_dtype=None,
        cache_dir=None,
        trust_remote_code=False,
        multimodal=False,
        **backend_kwargs,
    ):
        if torch_dtype not in (None, torch.bfloat16):
            raise ValueError("Native SGLang capture uses bfloat16")
        self.layer_ids = list(capture_layer_ids)
        self.hidden_size = hidden_size
        self.adapter = adapter
        gpu_id = torch.cuda.current_device()
        options = dict(backend_kwargs)
        if multimodal:
            options["enable_multimodal"] = True
        options["context_length"] = options.get("context_length") or 4097
        options["max_running_requests"] = options.get("max_running_requests") or 1
        options["max_total_tokens"] = (
            options.get("max_total_tokens") or options["context_length"]
        )
        options.setdefault("mem_fraction_static", 0.4)
        options.update(
            base_gpu_id=gpu_id,
            disable_custom_all_reduce=True,
            enforce_disable_flashinfer_allreduce_fusion=True,
            disable_cuda_graph=True,
            disable_prefill_cuda_graph=True,
            disable_overlap_schedule=True,
            disable_radix_cache=True,
            enable_return_hidden_states=True,
        )
        server_args = ServerArgs(
            model_path=model_path,
            dtype="bfloat16",
            tp_size=dist.get_world_size(get_tp_group()),
            trust_remote_code=trust_remote_code,
            download_dir=cache_dir,
            **options,
        )
        port = int(os.environ["MASTER_PORT"])
        publish(
            server_args,
            role="scheduler",
            ranks=SpawnRanks(world_rank=dist.get_rank(get_tp_group()), gpu_id=gpu_id),
        )
        model_config = ModelConfig.from_server_args(server_args)
        # Both online training and offline collection own a LEGOSpec WORLD.
        initialize_target_parallel(server_args=server_args, local_rank=gpu_id)
        bootstrap.init_layer_runtime(model_config=model_config)
        self.runner = ModelRunner(
            model_config=model_config,
            mem_fraction_static=server_args.mem_fraction_static,
            gpu_id=gpu_id,
            nccl_port=port,
            server_args=server_args,
        )
        self.runner.model.requires_grad_(False).eval()
        self.mm_processor = None
        if multimodal:
            from sglang.srt.environ import envs
            from sglang.srt.managers.mm_schedule import init_mm_embedding_cache
            from sglang.srt.managers.multimodal_processor import (
                get_mm_processor,
                import_processors,
            )
            from sglang.srt.managers.tokenizer_manager import get_processor_wrapper

            if not model_config.is_multimodal:
                raise ValueError("The target must enable native multimodal inputs")
            import_processors("sglang.srt.multimodal.processors")
            self.mm_processor = get_mm_processor(
                model_config.hf_config,
                server_args,
                get_processor_wrapper(),
                "default",
                model_config=model_config,
            )
            init_mm_embedding_cache(envs.SGLANG_VLM_CACHE_SIZE_MB.get() * 1024 * 1024)
            self.mm_loop = asyncio.Runner()
        self.runner.alloc_memory_pool()
        self.runner.init_attention_backends()
        self.adapter.install_capture(self.runner.model, self.layer_ids)
        self.runner.init_cuda_graphs(capture_decode_cuda_graph=False)
        self.future_map = FutureMap(
            device=self.runner.device,
            spec_algo=SpeculativeAlgorithm.NONE,
            req_to_token_pool=self.runner.req_to_token_pool,
            needs_cpu_seq_lens=False,
        )
        self.tree_cache = RadixCache(
            CacheInitParams(
                disable=True,
                req_to_token_pool=self.runner.req_to_token_pool,
                token_to_kv_pool_allocator=self.runner.token_to_kv_pool_allocator,
                page_size=get_schedule().page_size,
            )
        )

    async def _process_vision(self, records):
        from PIL import Image

        from sglang.srt.managers.io_struct import GenerateReqInput

        async def process(record):
            vision = record.get("vision")
            if not vision or not vision["image_paths"]:
                return None
            # Decode on CPU: nvJPEG failures can poison the training CUDA context.
            images = []
            for path in vision["image_paths"]:
                with Image.open(path) as image:
                    images.append(image.copy())
            request = GenerateReqInput(
                input_ids=vision["prompt_ids"],
                image_data=images,
            )
            return await self.mm_processor.process_mm_data_async(
                image_data=request.image_data,
                input_text=request.input_ids,
                request_obj=request,
            )

        return await asyncio.gather(*(process(record) for record in records))

    def _attach_vision(self, request, processed, expected_ids):
        from sglang.srt.managers.mm_utils import duplicate_pad_mm_input_ids
        from sglang.srt.managers.schedule_batch import MultimodalInputs

        actual_ids = processed.input_ids
        if list(actual_ids) != list(expected_ids):
            raise ValueError(
                f"Native image tokenization disagrees with supervision for sample {request.rid}: "
                f"{len(actual_ids)} native tokens, {len(expected_ids)} prepared tokens"
            )
        vision = MultimodalInputs.from_processor_output(
            processed,
            requires_mm_token_modalities=self.runner.model_config.requires_mm_token_modalities,
        )
        request.origin_input_ids = duplicate_pad_mm_input_ids(
            expected_ids,
            vision,
            self.runner.model.pad_input_ids,
        )
        if len(request.origin_input_ids) != len(expected_ids):
            raise ValueError(
                "Native image padding changed the supervised sequence length"
            )
        request.extend_image_inputs(vision)

    @torch.inference_mode()
    def generate_capture_data(self, records):
        requests = []
        offsets = [0]
        sampling = SamplingParams(temperature=0, max_new_tokens=1)
        has_images = any(
            record.get("vision") and record["vision"]["image_paths"]
            for record in records
        )
        if has_images and self.mm_processor is None:
            raise ValueError("Image records require the native multimodal target")
        processed_images = (
            self.mm_loop.run(self._process_vision(records))
            if has_images
            else [None] * len(records)
        )
        for record, processed in zip(records, processed_images, strict=True):
            ids = array("q", record["input_ids"].reshape(-1).tolist())
            request = Req(
                rid=str(record["source_index"]),
                origin_input_text="",
                origin_input_ids=ids,
                sampling_params=sampling,
                return_hidden_states=True,
                vocab_size=self.runner.model_config.vocab_size,
            )
            if processed is not None:
                self._attach_vision(request, processed, ids)
            request.init_next_round_input()
            request.set_extend_range(0, len(ids))
            requests.append(request)
            offsets.append(offsets[-1] + len(ids))

        batch = ScheduleBatch.init_new(
            reqs=requests,
            req_to_token_pool=self.runner.req_to_token_pool,
            token_to_kv_pool_allocator=self.runner.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            model_config=self.runner.model_config,
            enable_overlap=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        try:
            batch.prepare_for_extend()
            resolve_forward_inputs(batch, self.future_map)
            forward = ForwardBatch.init_new(
                batch,
                self.runner,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                return_hidden_states_before_norm=False,
            )
            teacher = {}

            def capture_teacher(module, inputs):
                teacher["hidden"] = inputs[1]

            # SGLang 0.5.21 returns auxiliary context in output.hidden_states.
            # The normalized teacher is the LM-head input, captured explicitly.
            handle = self.runner.model.logits_processor.register_forward_pre_hook(
                capture_teacher
            )
            try:
                output = self.runner.forward(forward).logits_output
                # Prefill graph buckets pad the eager LM-head input.
                final = teacher["hidden"][: offsets[-1]]
            finally:
                handle.remove()
        finally:
            for request in requests:
                if getattr(request, "multimodal_inputs", None) is not None:
                    request.multimodal_inputs.release_features()
            self.runner.req_to_token_pool.clear()
            self.runner.token_to_kv_pool_allocator.clear()

        token_count = offsets[-1]
        aux = output.hidden_states
        if aux is None or aux.shape != (
            token_count,
            len(self.layer_ids) * self.hidden_size,
        ):
            raise ValueError(
                "Native SGLang capture did not return all requested decoder layers"
            )
        if final is None or final.shape != (token_count, self.hidden_size):
            raise ValueError(
                "Native SGLang capture did not return the final normalized state"
            )
        viewed = aux.view(token_count, len(self.layer_ids), self.hidden_size)
        return SimpleNamespace(
            hidden_states={
                layer: viewed[:, i] for i, layer in enumerate(self.layer_ids)
            },
            final_hidden_state=final,
            packed=True,
            token_offsets=offsets,
            packed_aux=aux,
            packed_last=final,
            last_token_logits=output.next_token_logits,
        )
