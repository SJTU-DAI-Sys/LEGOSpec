"""Generate a text response with native SGLang AR or DFlux decoding."""

import argparse
import json

from legospec.inference.sglang import (
    add_arguments,
    engine_options,
    generate_conversation,
    sampling_options,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--messages", help="JSON file containing structured messages.")
    parser.add_argument("--tools", help="JSON file containing OpenAI tool definitions.")
    parser.add_argument("--tool-executor", help="Python module:callable taking (name, arguments).")
    parser.add_argument("--max-tool-rounds", type=int, default=8)
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        help="Ordered local image paths for <image> markers.",
    )
    parser.add_argument("--mode", choices=("ar", "speculative"), default="speculative")
    args = parser.parse_args()
    args.multimodal = args.multimodal or bool(args.image)
    options = engine_options(args, speculative=args.mode == "speculative")
    import sglang as sgl
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.target_model, trust_remote_code=args.trust_remote_code
    )
    processor = None
    if args.multimodal and type(tokenizer).__name__ != "Qwen4Tokenizer":
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(
            args.target_model, trust_remote_code=args.trust_remote_code
        )
    from pathlib import Path
    from legospec.inference.tools import load_tool_executor
    messages = json.loads(Path(args.messages).read_text()) if args.messages else [{"role": "user", "content": args.prompt}]
    tools = json.loads(Path(args.tools).read_text()) if args.tools else None
    if args.max_tool_rounds < 0:
        parser.error("--max-tool-rounds must be nonnegative")
    engine = sgl.Engine(**options)
    try:
        conversation = generate_conversation(
            engine, tokenizer, messages, sampling_options(args), tools=tools,
            executor=load_tool_executor(args.tool_executor), max_tool_rounds=args.max_tool_rounds,
            processor=processor, images=args.image, enable_thinking=args.enable_thinking,
            reasoning_effort=args.reasoning_effort, context_length=args.context_length,
        )
        print(
            json.dumps(
                {
                    "backend": "sglang",
                    "mode": args.mode,
                    "sampling": sampling_options(args),
                    "engine": options,
                    "elapsed_seconds": sum(trace["elapsed_seconds"] for trace in conversation["traces"]),
                    "result": conversation["traces"][-1]["output"] if conversation["traces"] else None,
                    **conversation,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
