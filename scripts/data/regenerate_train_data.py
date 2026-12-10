#!/usr/bin/env python3
"""Regenerate assistant turns in standard LEGOSpec conversation JSONL."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import random
import re
import sys
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from functools import lru_cache
from pathlib import Path
from typing import Any

from tqdm import tqdm


class RegenerationError(ValueError):
    pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-file-path", required=True)
    parser.add_argument("--output-file-path")
    parser.add_argument("--server-address", required=True, nargs="+")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument(
        "--load-balance",
        choices=("round-robin", "least-inflight"),
        default="round-robin",
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--repetition-penalty", type=float)
    parser.add_argument("--presence-penalty", type=float)
    parser.add_argument("--min-p", type=float)
    parser.add_argument("--keep-special-tokens", action="store_true",
                        help="Preserve special reasoning delimiters for the server reasoning parser.")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--is-reasoning-model", action="store_true")
    parser.add_argument("--is-gpt-oss", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--multimodal", action="store_true",
        help="Read local image paths from the image field and populate user <image> markers.",
    )
    parser.add_argument("--reasoning-effort", help="Request a fixed reasoning effort.")
    parser.add_argument("--tool-executor", help="Explicit Python module:callable taking (name, arguments).")
    parser.add_argument("--max-tool-rounds", type=int, default=8)
    parser.add_argument("--seed", type=int, help="Base seed for per-turn sampling.")
    parser.add_argument(
        "--max-thinking-tokens", type=int,
        help="Use native SGLang generation with a separate thinking budget. "
             "--max-tokens then caps the final answer.",
    )
    parser.add_argument("--tokenizer-path", help="Local chat tokenizer for native SGLang generation.")
    parser.add_argument("--context-length", type=int, help="Text context budget; preserve history and save the generated prefix when full.")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args(argv)
    if args.max_tool_rounds < 0:
        parser.error("--max-tool-rounds must be nonnegative")
    if args.num_samples is not None and args.num_samples <= 0:
        parser.error("--num-samples must be positive")
    if args.concurrency <= 0:
        parser.error("--concurrency must be positive")
    if not 0 <= args.temperature <= 2:
        parser.error("--temperature must be between 0 and 2")
    if args.max_tokens <= 0 or args.request_timeout <= 0:
        parser.error("--max-tokens and --request-timeout must be positive")
    if args.max_thinking_tokens is not None and (
        args.max_thinking_tokens <= 0 or not args.enable_thinking or args.is_gpt_oss
    ):
        parser.error("--max-thinking-tokens must be positive and requires --enable-thinking with a <think> model")
    if args.context_length is not None and (args.context_length <= 0 or args.multimodal or args.max_thinking_tokens is not None):
        parser.error("--context-length requires a positive budget and text-only shared-budget chat generation")
    return args


def normalize_server_address(address: str) -> str:
    address = address.rstrip("/")
    if not address.startswith(("http://", "https://")):
        address = f"http://{address}"
    return address


def dataset_name(path: str) -> str:
    name = re.sub(r"\.jsonl?$", "", Path(path).name)
    return re.sub(r"_\d+$", "", name)


def default_output_path(args: argparse.Namespace) -> Path:
    count = args.num_samples if args.num_samples is not None else "all"
    thinking = "on" if args.enable_thinking else "off"
    model = args.model.replace("/", "_").replace("\\", "_")
    filename = f"{dataset_name(args.input_file_path)}_think_{thinking}_samples_{count}_{model}_regen.jsonl"
    return Path("./cache/data/regen_token_only") / filename


def error_path_for(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}_errors.jsonl")


def _record_key(value: Any) -> tuple[str, str]:
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise RegenerationError("record id must be a string or integer")
    return type(value).__name__, str(value)


def validate_record(value: Any, line_number: int, *, multimodal: bool = False) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RegenerationError(f"line {line_number}: record must be an object")
    required_field_names = {"id", "conversations", "source"}
    missing_field_names = required_field_names - value.keys()
    if missing_field_names:
        raise RegenerationError(
            f"line {line_number}: missing fields {sorted(missing_field_names)}"
        )
    _record_key(value["id"])
    if not isinstance(value["source"], str) or not value["source"].strip():
        raise RegenerationError(f"line {line_number}: source must be non-empty text")
    conversations = value["conversations"]
    if not isinstance(conversations, list) or not conversations:
        raise RegenerationError(f"line {line_number}: conversations must be non-empty")
    user_count = 0
    normalized = []
    for index, message in enumerate(conversations):
        if not isinstance(message, dict):
            raise RegenerationError(
                f"line {line_number}: message {index} is not an object"
            )
        role, content = message.get("role"), message.get("content")
        if role not in {"system", "user", "assistant", "tool"}:
            raise RegenerationError(
                f"line {line_number}: message {index} has unsupported role {role!r}"
            )
        calls = message.get("tool_calls")
        if content is None and role == "assistant" and (calls or message.get("reasoning_content")):
            content = ""
        if not isinstance(content, str) or (role in {"system", "user"} and not content.strip()):
            raise RegenerationError(
                f"line {line_number}: message {index} content must be non-empty text"
            )
        user_count += role == "user"
        normalized.append(dict(message, content=content))
    if user_count == 0:
        raise RegenerationError(f"line {line_number}: conversation has no user turn")
    record = {
        "id": value["id"],
        "conversations": normalized,
        "source": value["source"],
        "category": value.get("category"),
    }
    if "tools" in value:
        tools = value["tools"]
        record["tools"] = json.loads(tools) if isinstance(tools, str) else tools
    if multimodal:
        image = value.get("image")
        paths = [image] if isinstance(image, str) else image if image is not None else []
        if not isinstance(paths, list) or any(
            not isinstance(path, str) or not Path(path).is_absolute() for path in paths
        ):
            raise RegenerationError(f"line {line_number}: image must contain absolute local paths")
        markers = sum(
            message["content"].count("<image>") for message in normalized
            if message["role"] == "user"
        )
        if markers != len(paths):
            raise RegenerationError(f"line {line_number}: user image markers do not match the image paths")
        if image is not None:
            record["image"] = image
            if "image_id" in value:
                record["image_id"] = value["image_id"]
    return record


def iter_records(path: Path, *, multimodal: bool = False):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RegenerationError(
                    f"line {line_number}: invalid JSON: {exc}"
                ) from exc
            yield validate_record(value, line_number, multimodal=multimodal)


def load_processed_ids(paths: list[Path]) -> set[tuple[str, str]]:
    processed = set()
    for path in paths:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                    key = _record_key(value["id"])
                except Exception as exc:
                    raise RegenerationError(
                        f"cannot resume: invalid record in {path}:{line_number}: {exc}"
                    ) from exc
                if key in processed:
                    raise RegenerationError(
                        f"duplicate processed id in resume files: {value['id']!r}"
                    )
                processed.add(key)
    return processed


def reasoning_effort() -> str:
    return random.choices(["low", "medium", "high"], weights=[4, 4, 2], k=1)[0]


def query_kwargs(
    args: argparse.Namespace, messages: list[dict], max_tokens: int | None = None
):
    kwargs = {
        "model": args.model,
        "messages": messages,
        "max_tokens": max_tokens if max_tokens is not None else args.max_tokens,
        "temperature": args.temperature,
        "stream": False,
        "timeout": args.request_timeout,
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": args.enable_thinking}
        },
    }
    if getattr(args, "multimodal", False) and not args.enable_thinking:
        kwargs["extra_body"].pop("chat_template_kwargs")
    if getattr(args, "keep_special_tokens", False):
        kwargs["extra_body"]["skip_special_tokens"] = False
    if args.top_p is not None:
        kwargs["top_p"] = args.top_p
    if args.repetition_penalty is not None:
        kwargs["extra_body"]["repetition_penalty"] = args.repetition_penalty
    if getattr(args, "presence_penalty", None) is not None:
        kwargs["presence_penalty"] = args.presence_penalty
    if getattr(args, "min_p", None) is not None:
        kwargs["extra_body"]["min_p"] = args.min_p
    if args.top_k is not None:
        kwargs["extra_body"]["top_k"] = args.top_k
    effort = getattr(args, "reasoning_effort", None)
    if effort is not None or args.is_gpt_oss:
        kwargs["reasoning_effort"] = effort if effort is not None else reasoning_effort()
        kwargs["extra_body"].setdefault("chat_template_kwargs", {}).update(
            reasoning_effort=kwargs["reasoning_effort"], preserve_thinking=True
        )
    return kwargs


def image_message(message, paths, *, native):
    """Place images at their original user-text markers."""
    if message["role"] != "user" or "<image>" not in message["content"]:
        return message, []
    blocks = []
    images = []
    for index, segment in enumerate(message["content"].split("<image>")):
        if index:
            path = next(paths)
            images.append(path)
            if native:
                blocks.append({"type": "image", "image": path})
            else:
                mime = mimetypes.guess_type(path)[0] or "image/jpeg"
                data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
                blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
        if segment:
            blocks.append({"type": "text", "text": segment})
    return {"role": "user", "content": blocks}, images


@lru_cache(maxsize=1)
def context_tokenizer(path, trust_remote_code):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=trust_remote_code,
    )


@lru_cache(maxsize=1)
def budget_tokenizer(path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if any(token not in tokenizer.get_added_vocab() for token in ("<think>", "</think>")):
        raise RegenerationError("the tokenizer must expose <think> and </think> tokens")
    return tokenizer


def generate_budgeted(args, client, history, images, seed):
    tokenizer = budget_tokenizer(getattr(args, "tokenizer_path", None) or args.model)
    template_args = {}
    if args.reasoning_effort is not None:
        template_args["reasoning_effort"] = args.reasoning_effort
    ids = tokenizer.apply_chat_template(
        history, tokenize=True, return_dict=False, add_generation_prompt=True,
        enable_thinking=True, **template_args,
    )
    close = tokenizer.convert_tokens_to_ids("</think>")
    eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    sampling = {"temperature": args.temperature, "no_stop_trim": True}
    for name in ("top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty"):
        if (value := getattr(args, name)) is not None:
            sampling[name] = value

    def generate(input_ids, limit, **params):
        response = client.post("/generate", json={
            "input_ids": input_ids, "image_data": images or None,
            "sampling_params": {**sampling, "max_new_tokens": limit, **params},
        })
        if response.is_error:
            raise RegenerationError(f"SGLang /generate returned HTTP {response.status_code}: {response.text[:1000]}")
        result = response.json()
        output_ids = result["output_ids"]
        if len(output_ids) > limit:
            raise RegenerationError(f"server exceeded the {limit}-token budget")
        while output_ids and output_ids[-1] in eos:
            output_ids.pop()
        return output_ids

    first_seed = {} if seed is None else {"sampling_seed": seed}
    thought = generate(ids, args.max_thinking_tokens, stop_token_ids=[close], **first_seed)
    if close in thought:
        thought = thought[:thought.index(close)]
    separator = tokenizer.encode("\n\n", add_special_tokens=False)
    second_seed = {} if seed is None else {"sampling_seed": seed + 1}
    answer = generate(ids + thought + [close] + separator, args.max_tokens, **second_seed)
    content = tokenizer.decode(answer, skip_special_tokens=False)
    if not content.strip():
        raise RegenerationError("server returned an empty assistant response")
    return {
        "role": "assistant", "content": content,
        "reasoning_content": tokenizer.decode(thought, skip_special_tokens=False),
        "thinking_tokens": len(thought), "answer_tokens": len(answer),
    }


def regenerate_record(args, server_address, record):
    from contextlib import ExitStack
    from legospec.inference.tools import chat_message, load_tool_executor, run_tool_loop

    native = args.max_thinking_tokens is not None
    tools = record.get("tools")
    media = record.get("image", [])
    paths = iter([media] if isinstance(media, str) else media)
    images, regenerated, history = [], [], []
    seed_base = args.seed
    context_status = {}
    try:
        executor = load_tool_executor(args.tool_executor)
        tool_trace = bool(tools) or any(turn["role"] == "tool" or turn.get("tool_calls") for turn in record["conversations"])
        if native and tool_trace:
            raise RegenerationError("Tool calls use the shared --max-tokens budget; omit --max-thinking-tokens")
        turns = list(record["conversations"])
        if tool_trace:
            # Regenerate only the continuation; old tool outputs belong to their observed calls.
            if turns[-1]["role"] == "assistant":
                turns.pop()
            prefix, turns = turns[:-1], turns[-1:]
            regenerated.extend(prefix)
            for turn in prefix:
                request, new_images = image_message(turn, paths, native=native) if args.multimodal else (turn, [])
                images.extend(new_images)
                history.append(chat_message(request))
        with ExitStack() as stack:
            if native:
                import httpx
                client = stack.enter_context(httpx.Client(base_url=server_address, timeout=args.request_timeout))
            else:
                from openai import OpenAI
                client = stack.enter_context(OpenAI(base_url=f"{server_address}/v1", api_key="None"))
            for index, message in enumerate(turns):
                if message["role"] == "assistant":
                    continue
                regenerated.append(message)
                request, new_images = image_message(message, paths, native=native) if args.multimodal else (message, [])
                images.extend(new_images)
                history.append(chat_message(request))
                if message["role"] not in {"user", "tool"}:
                    continue
                def context_budget(messages):
                    tokenizer = context_tokenizer(args.tokenizer_path or args.model, args.trust_remote_code)
                    options = dict(tokenize=True, add_generation_prompt=True,
                                   enable_thinking=args.enable_thinking,
                                   reasoning_effort=args.reasoning_effort, preserve_thinking=True)
                    if tools is not None:
                        options["tools"] = tools
                    return args.context_length - len(tokenizer.apply_chat_template(messages, **options))
                seed = None
                if seed_base is not None:
                    key = json.dumps((seed_base, record["id"], index)).encode()
                    seed = int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "big") & 0x7FFFFFFE
                def generate(messages, remaining, seed=seed):
                    if native:
                        return generate_budgeted(args, client, messages, images, seed)
                    kwargs = query_kwargs(args, messages, max_tokens=remaining)
                    if tools is not None:
                        kwargs["tools"] = tools
                    if seed is not None:
                        kwargs["seed"] = seed
                    response = client.chat.completions.create(**kwargs)
                    choice = response.choices[0]
                    response_message = choice.message
                    content = getattr(response_message, "content", None) or ""
                    thinking = getattr(response_message, "reasoning_content", None) if args.is_reasoning_model else None
                    calls = getattr(response_message, "tool_calls", None)
                    if not content and not thinking and not calls and choice.finish_reason != "length":
                        raise RegenerationError("server returned an empty assistant response")
                    assistant = {"role": "assistant", "content": content, "finish_reason": choice.finish_reason}
                    if thinking is not None:
                        assistant.update(thinking=thinking, reasoning_content=thinking)
                    if calls:
                        assistant["tool_calls"] = [call if isinstance(call, dict) else call.model_dump() for call in calls]
                    if response.usage is not None:
                        assistant["usage"] = response.usage.model_dump()
                    return assistant
                events, reason = run_tool_loop(
                    generate, history, tools=tools, executor=executor,
                    max_tool_rounds=args.max_tool_rounds, max_new_tokens=args.max_tokens,
                    context_budget=context_budget if args.context_length is not None else None,
                )
                regenerated.extend(events)
                history.extend(chat_message(event) for event in events)
                if args.context_length is not None and events:
                    usage = events[-1].get("usage", {})
                    if usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0) >= args.context_length:
                        reason = "context_length"
                if reason == "context_length" and not events:
                    regenerated.pop()
                    if not any(turn["role"] == "assistant" for turn in regenerated):
                        raise RegenerationError("PromptExceedsContext: prompt exceeds context budget")
                if reason == "length" and not tool_trace:
                    reason = "stop"
                if reason != "stop":
                    context_status = {"generation_stop_reason": reason,
                                      "unanswered_messages": [turn for turn in turns[index + (1 if events else 0):] if turn["role"] != "assistant"]}
                    break
        result = {**record, "conversations": regenerated, **context_status}
        if args.reasoning_effort is not None:
            result["reasoning_effort"] = args.reasoning_effort
        return result
    except Exception as exc:
        return {"id": record["id"], "source": record["source"], "category": record.get("category"),
                "error_type": "PromptExceedsContext" if str(exc).startswith("PromptExceedsContext") else type(exc).__name__,
                "error": str(exc)}


def check_server(args: argparse.Namespace, server_address: str) -> tuple[bool, str]:
    probe = {
        "id": "__healthcheck__",
        "conversations": [{"role": "user", "content": "Hi"}],
        "source": "healthcheck",
        "category": None,
    }
    old_timeout = args.request_timeout
    try:
        args.request_timeout = min(old_timeout, 30.0)
        result = regenerate_record(args, server_address, probe)
        return "error" not in result, result.get("error", "")
    finally:
        args.request_timeout = old_timeout


def _append_json(handle, value: dict[str, Any]) -> None:
    handle.write(json.dumps(value, ensure_ascii=False) + "\n")
    handle.flush()


def regenerate(args: argparse.Namespace) -> dict[str, Any]:
    input_path = Path(args.input_file_path)
    if not input_path.is_file():
        raise RegenerationError(f"input does not exist: {input_path}")
    output_path = (
        Path(args.output_file_path)
        if args.output_file_path
        else default_output_path(args)
    )
    error_path = error_path_for(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.resume and (output_path.exists() or error_path.exists()):
        raise RegenerationError(
            f"output or error file exists; use --resume or choose another path: {output_path}"
        )
    processed = load_processed_ids([output_path]) if args.resume else set()

    if getattr(args, "max_thinking_tokens", None) is not None:
        budget_tokenizer(getattr(args, "tokenizer_path", None) or args.model)
    if args.context_length is not None:
        context_tokenizer(args.tokenizer_path or args.model, args.trust_remote_code)
    servers = [normalize_server_address(address) for address in args.server_address]
    valid_servers = []
    for server in servers:
        healthy, error = check_server(args, server)
        if healthy:
            valid_servers.append(server)
        else:
            print(f"warning: server {server} is unavailable: {error}", file=sys.stderr)
    if not valid_servers:
        raise RegenerationError("no server passed the health check")

    mode = "a" if args.resume else "w"
    successes = failures = submitted = already_processed = 0
    seen_input: set[tuple[str, str]] = set()
    workers = args.concurrency * len(valid_servers)
    pending: dict[Future, Any] = {}
    pending_servers: dict[Future, int] = {}
    inflight = [0] * len(valid_servers)
    next_server = 0
    print(
        f"Dispatch: {args.load_balance}; servers={len(valid_servers)}; "
        f"total_concurrency={workers}; resume_ids={len(processed)}",
        flush=True,
    )

    def save_finished(done, output_handle, error_handle):
        nonlocal successes, failures
        for future in done:
            pending.pop(future, None)
            inflight[pending_servers.pop(future)] -= 1
            result = future.result()
            if "error" in result:
                _append_json(error_handle, result)
                failures += 1
            else:
                _append_json(output_handle, result)
                successes += 1

    with (
        output_path.open(mode, encoding="utf-8") as output_handle,
        error_path.open(mode, encoding="utf-8") as error_handle,
        ThreadPoolExecutor(max_workers=workers) as executor,
    ):
        progress = tqdm(desc="Regenerating", unit="sample")
        try:
            for record in iter_records(input_path, multimodal=getattr(args, "multimodal", False)):
                key = _record_key(record["id"])
                if key in seen_input:
                    raise RegenerationError(f"duplicate input id: {record['id']!r}")
                seen_input.add(key)
                if key in processed:
                    already_processed += 1
                    continue
                if args.num_samples is not None and submitted >= args.num_samples:
                    break
                while len(pending) >= workers:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    save_finished(done, output_handle, error_handle)
                    progress.update(len(done))
                if args.load_balance == "least-inflight":
                    server_index = min(
                        range(len(valid_servers)),
                        key=lambda i: (
                            inflight[i],
                            (i - next_server) % len(valid_servers),
                        ),
                    )
                else:
                    server_index = submitted % len(valid_servers)
                next_server = (server_index + 1) % len(valid_servers)
                server = valid_servers[server_index]
                future = executor.submit(regenerate_record, args, server, record)
                pending[future] = record["id"]
                pending_servers[future] = server_index
                inflight[server_index] += 1
                submitted += 1
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                save_finished(done, output_handle, error_handle)
                progress.update(len(done))
        finally:
            progress.close()

    summary = {
        "save_mode": "regen_token_only",
        "input": str(input_path),
        "output": str(output_path),
        "errors": str(error_path),
        "already_processed": already_processed,
        "load_balance": args.load_balance,
        "submitted": submitted,
        "succeeded": successes,
        "failed": failures,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    try:
        regenerate(parse_args(argv))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
