"""CLI for single-prompt HF AR / speculative generation."""

import argparse
import json

from legospec.inference.generate import generate, target_generate
from legospec.inference.hf import add_arguments, load_hf, render_messages, stop_ids


def main():
    parser = argparse.ArgumentParser(description="Generate text with a HF Qwen3 target")
    add_arguments(parser)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--mode", choices=["ar", "speculative"], default="speculative")
    args = parser.parse_args()
    if args.mode == "speculative" and args.draft_model is None:
        parser.error("--draft-model is required for speculative generation")
    target, draft, tokenizer = load_hf(
        args.target_model,
        args.draft_model if args.mode == "speculative" else None,
        device=args.device,
        dtype=args.dtype,
        attention_backend=args.attention_backend,
    )
    input_ids = render_messages(tokenizer, [{"role": "user", "content": args.prompt}])
    input_ids = input_ids.to(target.device)
    options = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "eos_ids": stop_ids(target, tokenizer),
        "measure_time": True,
    }
    result = (
        generate(target, draft, input_ids, **options)
        if args.mode == "speculative"
        else target_generate(target, input_ids, **options)
    )
    result["text"] = tokenizer.decode(result["generated_ids"], skip_special_tokens=True)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
