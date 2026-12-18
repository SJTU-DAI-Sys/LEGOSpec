"""Native SGLang Engine options and text generation for DFlux checkpoints."""

import argparse
from time import perf_counter


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--draft-model")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--attention-backend", default="auto",
                        help="auto uses native target defaults, including GLM KDA/DSA")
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
        "--reasoning-effort", choices=("off", "low", "medium", "high", "xhigh", "max")
    )


def engine_options(args, *, speculative: bool) -> dict:
    """Keep the native DFlux attention and proposal window contract explicit."""
    options = {
        "model_path": args.target_model,
        "trust_remote_code": args.trust_remote_code,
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
    if args.attention_backend == "auto":
        # Hybrid targets own their attention backend and KV page geometry.
        options.pop("attention_backend")
        options.pop("page_size")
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
    tools=None,
) -> list[int]:
    """Render unexpanded image placeholders; native SGLang expands vision tokens."""
    options = {}
    if processor is not None or images:
        from legospec.data.dataset import bind_image_messages, image_paths

        messages = bind_image_messages(messages, image_paths(images))
        if processor is not None:
            options["chat_template"] = processor.chat_template
    if reasoning_effort is not None:
        options["reasoning_effort"] = reasoning_effort
    if tools is not None:
        options["tools"] = tools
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


def decode_assistant(tokenizer, input_ids, result, *, tools=None):
    """Decode Qwen4 control IDs with its native protocol, keeping budget stops open."""
    import importlib

    message = {"role": "assistant", "content": result["text"]}
    if type(tokenizer).__name__ == "Qwen4Tokenizer":
        controls = {tag: tokenizer.tokenize_segment(tag, allow_special=True)[0]
                    for tag in ("<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>")}
        opened = [i for i, token in enumerate(input_ids) if token == controls["<think>"]]
        body = (input_ids[opened[-1]:] if opened else []) + result["output_ids"]
        if controls["<|im_end|>"] in body:
            body = body[:body.index(controls["<|im_end|>"]) ]
        if body and body[0] == controls["<think>"] and controls["</think>"] not in body:
            message.update(content="", reasoning_content=tokenizer.decode(body[1:]))
        else:
            # A partial tool block is content, never an executable call.
            starts = [i for i, token in enumerate(body) if token == controls["<tool_call>"]]
            partial = None
            if starts and controls["</tool_call>"] not in body[starts[-1]:]:
                partial, body = body[starts[-1]:], body[:starts[-1]]
            module = importlib.import_module(type(tokenizer).__module__)
            encoder_module = importlib.import_module(module.Qwen4ChatEncoder.__module__)
            parsed = encoder_module.parse_assistant_response_ids(body, tokenizer)
            message.update(content=parsed["content"] or "")
            if parsed["reasoning_content"] is not None:
                message["reasoning_content"] = parsed["reasoning_content"]
            if partial:
                message["content"] += tokenizer.decode(partial)
            if parsed["tool_calls"]:
                from sglang.srt.function_call.qwen4_detector import Qwen4Detector
                detector = Qwen4Detector()
                calls = []
                for start in starts:
                    if controls["</tool_call>"] not in body[start + 1:]:
                        continue
                    close = body.index(controls["</tool_call>"], start + 1)
                    text = "<tool_call>" + tokenizer.decode(body[start + 1:close]) + "</tool_call>"
                    calls.extend(detector.detect_and_parse(text, tools or []).calls)
                message["tool_calls"] = [
                    {"id": f"call_{index}", "type": "function",
                     "function": {"name": call.name, "arguments": call.parameters}}
                    for index, call in enumerate(calls)
                ]
    return message


def generate_conversation(engine, tokenizer, messages, sampling, *, tools=None,
                          executor=None, max_tool_rounds=8, processor=None,
                          images=None, enable_thinking=False, reasoning_effort=None, context_length=None):
    """Native generation with original token traces and optional tool continuation."""
    from .tools import run_tool_loop

    traces = []
    def generate(history, remaining):
        ids = render_messages(tokenizer, history, tools=tools, processor=processor,
                              images=images, enable_thinking=enable_thinking,
                              reasoning_effort=reasoning_effort)
        results, elapsed = generate_batch(
            engine, [ids], dict(sampling, max_new_tokens=remaining),
            image_data=[images] if images else None,
        )
        result = results[0]
        message = decode_assistant(tokenizer, ids, result, tools=tools)
        for index, call in enumerate(message.get("tool_calls", [])):
            call["id"] = f"call_{len(traces)}_{index}"
        meta = result["meta_info"]
        finish = meta.get("finish_reason", {})
        finish_type = finish.get("type") if isinstance(finish, dict) else finish
        message["finish_reason"] = "length" if finish_type == "length" else ("tool_calls" if message.get("tool_calls") else "stop")
        message["usage"] = {"prompt_tokens": len(ids), "completion_tokens": meta["completion_tokens"]}
        from .tools import chat_message
        traces.append({"input_ids": ids, "generated_ids": result["output_ids"],
                       "messages": history + [chat_message(message)], "tools": tools,
                       "generation": {"native_prefix_verified": True,
                                      "model": {"id": tokenizer.name_or_path},
                                      "finish_reason": message["finish_reason"]},
                       "elapsed_seconds": elapsed, "output": result})
        return message
    def context_budget(history):
        return context_length - len(render_messages(
            tokenizer, history, tools=tools, processor=processor, images=images,
            enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
        ))
    events, reason = run_tool_loop(generate, messages, tools=tools, executor=executor,
                                  max_tool_rounds=max_tool_rounds,
                                  max_new_tokens=sampling["max_new_tokens"],
                                  context_budget=context_budget if context_length is not None else None)
    return {"messages": events, "generation_stop_reason": reason, "traces": traces}
