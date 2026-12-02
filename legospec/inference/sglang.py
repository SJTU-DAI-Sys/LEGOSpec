"""Native SGLang Engine options and text generation for DFlux checkpoints."""

import argparse
from time import perf_counter


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--draft-model")
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--attention-backend", default="fa3")
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--max-total-tokens", type=int)
    parser.add_argument("--mem-fraction-static", type=float, default=0.8)
    parser.add_argument("--max-running-requests", type=int, default=16)
    parser.add_argument("--cuda-graph-max-bs", type=int, default=16)
    parser.add_argument("--disable-cuda-graph", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--multimodal", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument(
        "--reasoning-effort", choices=("low", "medium", "high", "xhigh")
    )


def engine_options(args, *, speculative: bool) -> dict:
    """Keep the native DFlux attention and proposal window contract explicit."""
    options = {
        "model_path": args.target_model,
        "tp_size": args.tp_size,
        "dtype": "bfloat16",
        "attention_backend": args.attention_backend,
        "context_length": args.context_length,
        "max_total_tokens": args.max_total_tokens,
        "mem_fraction_static": args.mem_fraction_static,
        "max_running_requests": args.max_running_requests,
        "cuda_graph_max_bs_decode": args.cuda_graph_max_bs,
        "disable_cuda_graph": args.disable_cuda_graph,
        "disable_radix_cache": True,
        "disable_custom_all_reduce": True,
        "enforce_disable_flashinfer_allreduce_fusion": True,
        "page_size": 1,
        "random_seed": args.seed,
        "log_level": "warning",
    }
    if args.multimodal:
        options["enable_multimodal"] = True
    if speculative:
        if not args.draft_model:
            raise ValueError("--draft-model is required for DFlux inference")
        from transformers import PretrainedConfig

        config, _ = PretrainedConfig.get_config_dict(args.draft_model)
        options.update(
            speculative_draft_model_path=args.draft_model,
            speculative_algorithm="DFLASH",
            speculative_num_steps=1,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=int(config["block_size"]),
            speculative_draft_attention_backend="fa3",
        )
    return options


def sampling_options(args) -> dict:
    return {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "max_new_tokens": args.max_new_tokens,
        "ignore_eos": args.ignore_eos,
    }


def render_messages(
    tokenizer,
    messages: list[dict],
    *,
    processor=None,
    images=None,
    enable_thinking=False,
    reasoning_effort=None,
) -> list[int]:
    """Render unexpanded image placeholders; native SGLang expands vision tokens."""
    options = {}
    if processor is not None:
        from legospec.data.multimodal import bind_image_messages, image_paths

        messages = bind_image_messages(messages, image_paths(images))
        options["chat_template"] = processor.chat_template
    if reasoning_effort is not None:
        options["reasoning_effort"] = reasoning_effort
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        **options,
    )


def generate_batch(
    engine, input_ids: list[list[int]], sampling_params: dict, *, image_data=None
) -> tuple[list[dict], float]:
    """Time the blocking native API, including scheduling, IPC and detokenization."""
    media = {"image_data": image_data} if image_data is not None else {}
    start = perf_counter()
    results = engine.generate(
        input_ids=input_ids, sampling_params=sampling_params, **media
    )
    elapsed = perf_counter() - start
    return results, elapsed
