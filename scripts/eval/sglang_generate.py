"""Generate a text response with native SGLang AR or DFlux decoding."""

import argparse
import json

from legospec.inference.sglang import (
    add_arguments,
    engine_options,
    generate_batch,
    render_messages,
    sampling_options,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--prompt", required=True)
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
    from transformers import AutoTokenizer
    import sglang as sgl

    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    processor = None
    if args.multimodal:
        from legospec.data.multimodal import load_image_processor

        processor = load_image_processor(args.target_model)
    ids = render_messages(
        tokenizer,
        [{"role": "user", "content": args.prompt}],
        processor=processor,
        images=args.image,
        enable_thinking=args.enable_thinking,
        reasoning_effort=args.reasoning_effort,
    )
    engine = sgl.Engine(**options)
    try:
        results, elapsed = generate_batch(
            engine,
            [ids],
            sampling_options(args),
            image_data=[args.image] if args.image else None,
        )
        print(
            json.dumps(
                {
                    "backend": "sglang",
                    "mode": args.mode,
                    "sampling": sampling_options(args),
                    "engine": options,
                    "elapsed_seconds": elapsed,
                    "result": results[0],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
