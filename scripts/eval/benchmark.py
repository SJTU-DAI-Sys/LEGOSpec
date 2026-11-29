"""Paired AR/speculative throughput evaluation on local or built-in dataset requests.

Benchmark workflow reference:
https://github.com/SJTU-DAI-Sys/DLite/blob/main/dlite/benchmark.py
LEGOSpec keeps its own sampler, verifier, and cycle accounting.
"""

import argparse
import hashlib
import json
from pathlib import Path

from legospec.inference.generate import generate, target_generate
from legospec.inference.hf import add_arguments, load_hf, render_messages, stop_ids
from scripts.eval.datasets import BUILTIN_DATASETS, LENGTH_FILTERED, load_records


def summarize(turns):
    """Aggregate tokens and elapsed time before dividing; never average speedups."""
    report = {"turns": len(turns)}
    for method in ("ar", "speculative"):
        values = [row[method] for row in turns]
        total_tokens = sum(v["generated_tokens_total"] for v in values)
        decode_tokens = sum(v["decode_generated_tokens"] for v in values)
        total_seconds = sum(v["total_seconds"] for v in values)
        decode_seconds = sum(v["decode_seconds"] for v in values)
        report[method] = {
            "output_tokens": total_tokens,
            "decode_tokens": decode_tokens,
            "prefill_seconds": sum(v["prefill_seconds"] for v in values),
            "decode_seconds": decode_seconds,
            "total_seconds": total_seconds,
            "tokens_per_second": total_tokens / total_seconds
            if total_seconds
            else None,
            "decode_tokens_per_second": (
                decode_tokens / decode_seconds
                if decode_tokens and decode_seconds
                else None
            ),
        }
    ar, spec = report["ar"], report["speculative"]
    report["token_weighted_speedup"] = (
        spec["tokens_per_second"] / ar["tokens_per_second"]
        if ar["tokens_per_second"] and spec["tokens_per_second"] is not None
        else None
    )
    report["decode_token_weighted_speedup"] = (
        spec["decode_tokens_per_second"] / ar["decode_tokens_per_second"]
        if ar["decode_tokens_per_second"]
        and spec["decode_tokens_per_second"] is not None
        else None
    )
    cycles = [cycle for row in turns for cycle in row["speculative"]["cycles"]]
    complete = [cycle for cycle in cycles if not cycle["censored"]]
    accepted = sum(cycle["accepted_draft_tokens"] for cycle in complete)
    proposed = sum(cycle["proposed_draft_tokens"] for cycle in complete)
    report.update(
        complete_cycles=len(complete),
        censored_cycles=len(cycles) - len(complete),
        acceptance_rate=accepted / proposed if proposed else None,
        mean_accepted_draft_tokens=accepted / len(complete) if complete else None,
        mean_accept_length=sum(c["tau"] for c in complete) / len(complete)
        if complete
        else None,
    )
    return report


def evaluate(
    target,
    draft,
    tokenizer,
    records,
    *,
    output,
    temperature=0.0,
    top_p=0.95,
    max_new_tokens=1024,
    seed=42,
    warmup=1,
    metadata=None,
):
    """Evaluate identical input IDs per pair; retain speculative history across turns."""
    if max_new_tokens < 1 or warmup < 0 or temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid benchmark generation settings")
    if not records:
        raise ValueError("The benchmark dataset is empty")
    options = {
        "temperature": temperature,
        "top_p": top_p,
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "eos_ids": stop_ids(target, tokenizer),
        "measure_time": True,
    }
    if warmup:
        warm_ids = render_messages(
            tokenizer, [{"role": "user", "content": "Warmup."}]
        ).to(target.device)
        warm_options = dict(options, max_new_tokens=min(16, max_new_tokens))
        for index in range(warmup):
            target_generate(
                target, warm_ids, sample_id=f"warmup:{index}", **warm_options
            )
            generate(
                target, draft, warm_ids, sample_id=f"warmup:{index}", **warm_options
            )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    turns_path = output.with_suffix(".jsonl")
    if turns_path == output:
        raise ValueError("--output must name a JSON summary, not a .jsonl file")
    turns = []
    with turns_path.open("w", encoding="utf-8") as stream:
        for record in records:
            messages = list(record.get("messages", []))
            questions = record.get("turns", [None])
            for turn_index, question in enumerate(questions):
                if question is not None:
                    messages.append({"role": "user", "content": question})
                input_ids = render_messages(tokenizer, messages).to(target.device)
                # Never silently truncate a benchmark prompt.
                if (
                    input_ids.shape[1] + max_new_tokens + draft.block_size
                    > target.config.max_position_embeddings
                ):
                    raise ValueError(
                        f"Request {record['id']} exceeds the target context window"
                    )
                request_id = f"{record['id']}:{turn_index}"
                results = {}
                # Alternate ordering to avoid always giving one method the second run.
                order = (
                    ("ar", "speculative")
                    if len(turns) % 2 == 0
                    else ("speculative", "ar")
                )
                for method in order:
                    results[method] = (
                        target_generate(
                            target, input_ids, sample_id=request_id, **options
                        )
                        if method == "ar"
                        else generate(
                            target, draft, input_ids, sample_id=request_id, **options
                        )
                    )
                    results[method]["text"] = tokenizer.decode(
                        results[method]["generated_ids"], skip_special_tokens=True
                    )
                row = dict(
                    id=record["id"],
                    turn=turn_index,
                    category=record["category"],
                    input_tokens=input_ids.shape[1],
                    input_ids_sha256=hashlib.sha256(
                        json.dumps(input_ids[0].tolist()).encode()
                    ).hexdigest(),
                    **results,
                )
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                turns.append(row)
                messages.append(
                    {"role": "assistant", "content": results["speculative"]["text"]}
                )
    report = {
        "benchmark": "hf_throughput",
        "samples": len(records),
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "thinking": False,
        "warmup": warmup,
        "checkpoint_block_size": draft.config.block_size,
        "runtime_block_size": draft.block_size,
        "draft_tokens_per_cycle": draft.ttt_length,
        "verify_window": 1 + draft.ttt_length,
        "token_alignment": "anchor_plus_draft; target row j predicts draft token j",
        "verification": "greedy" if temperature == 0 else "probabilistic_rejection",
        "timing": "synchronized model execution; excludes tokenization, model loading and output I/O",
        "decode_token_accounting": "excludes the first token sampled during prefill",
        "multi_turn_history": "speculative response shared by both methods on the next turn",
        "metadata": metadata or {},
        "results_path": str(turns_path.resolve()),
        "summary": summarize(turns),
        "categories": {
            category: summarize([row for row in turns if row["category"] == category])
            for category in sorted({row["category"] for row in turns})
        },
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Compare HF AR and LEGOSpec throughput"
    )
    add_arguments(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompts", type=Path, help="Local JSON/JSONL request file")
    source.add_argument(
        "--dataset",
        help="Built-in name ("
        + ", ".join(BUILTIN_DATASETS)
        + "), local file, or mapped alias",
    )
    parser.add_argument("--dataset-path-file", type=Path)
    parser.add_argument(
        "--dataset-cache-dir",
        type=Path,
        help="HF dataset cache root; defaults to existing HF caches",
    )
    parser.add_argument(
        "--max-samples", type=int, help="Override the built-in default sample count"
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Summary JSON; per-turn JSONL is adjacent",
    )
    args = parser.parse_args()
    if args.draft_model is None:
        parser.error("--draft-model is required")
    if (
        args.max_new_tokens < 1
        or args.warmup < 0
        or args.temperature < 0
        or not 0 < args.top_p <= 1
    ):
        parser.error("Invalid generation setting")
    target, draft, tokenizer = load_hf(
        args.target_model,
        args.draft_model,
        device=args.device,
        dtype=args.dtype,
        attention_backend=args.attention_backend,
    )
    dataset = args.prompts or args.dataset
    records, source_info = load_records(
        dataset,
        dataset_path_file=args.dataset_path_file,
        cache_dir=args.dataset_cache_dir,
        max_samples=args.max_samples,
        seed=args.seed,
        tokenizer=tokenizer if str(dataset) in LENGTH_FILTERED else None,
    )
    report = evaluate(
        target,
        draft,
        tokenizer,
        records,
        output=args.output,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        warmup=args.warmup,
        metadata={
            "target_model": args.target_model,
            "draft_model": args.draft_model,
            "attention_backend": args.attention_backend,
            "draft_attention_backend": "sdpa",
            "dtype": args.dtype,
            "device": args.device,
            "dataset": source_info,
        },
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
