"""Native SGLang throughput benchmark with shared prompts for AR and DFlux."""

import argparse
import hashlib
import json
import multiprocessing
from itertools import groupby
from pathlib import Path

from legospec.inference.sglang import (
    add_arguments,
    engine_options,
    generate_batch,
    render_messages,
    sampling_options,
)
from scripts.eval.datasets import BUILTIN_DATASETS, LENGTH_FILTERED, load_records


def request_batches(
    records,
    tokenizer,
    batch_size,
    *,
    processor=None,
    enable_thinking=False,
    reasoning_effort=None,
):
    """Yield turn batches; the consumer appends each generated assistant response."""
    for start in range(0, len(records), batch_size):
        group = records[start : start + batch_size]
        histories = [list(record.get("messages", [])) for record in group]
        questions = [record.get("turns", [None]) for record in group]
        for turn in range(max(map(len, questions))):
            batch = []
            for record, history, turns in zip(group, histories, questions, strict=True):
                if turn >= len(turns):
                    continue
                if history and history[-1]["role"] == "assistant" and history[-1].get("tool_calls"):
                    continue
                if turns[turn] is not None:
                    history.append({"role": "user", "content": turns[turn]})
                batch.append(
                    {
                        "id": record["id"],
                        "turn": turn,
                        "category": record["category"],
                        "input_ids": render_messages(
                            tokenizer,
                            history,
                            processor=processor,
                            images=record.get("image"),
                            enable_thinking=enable_thinking,
                            reasoning_effort=reasoning_effort,
                            tools=record.get("tools"),
                        ),
                        "image_data": record.get("image"),
                        "messages": history, "tools": record.get("tools"),
                    }
                )
            if batch:
                yield batch


def replay_batches(rows):
    """Replay exactly the token IDs and batch membership used by the first phase."""
    for _, group in groupby(rows, key=lambda row: row["batch_index"]):
        yield [
            {
                key: row[key]
                for key in ("id", "turn", "category", "input_ids", "image_data")
                if key in row
            }
            for row in group
        ]


def evaluate_batches(engine, batches, sampling, *, output, warmup, tokenizer=None):
    """Persist native responses and one elapsed time per blocking API batch."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    warmed = set()
    with output.open("w", encoding="utf-8") as stream:
        for batch_index, batch in enumerate(batches):
            ids = [row["input_ids"] for row in batch]
            images = [row.get("image_data") for row in batch]
            media = {"image_data": images} if any(images) else {}
            if len(batch) not in warmed:
                for _ in range(warmup):
                    generate_batch(
                        engine,
                        ids,
                        dict(
                            sampling, max_new_tokens=min(16, sampling["max_new_tokens"])
                        ),
                        **media,
                    )
                warmed.add(len(batch))
            results, elapsed = generate_batch(engine, ids, sampling, **media)
            for row, result in zip(batch, results, strict=True):
                if "messages" in row:
                    from legospec.inference.sglang import decode_assistant
                    message = decode_assistant(tokenizer, row["input_ids"], result, tools=row.get("tools")) if tokenizer is not None else {"role": "assistant", "content": result["text"]}
                    row["messages"].append(message)
                saved = {
                    key: row[key]
                    for key in ("id", "turn", "category", "input_ids", "image_data")
                    if key in row
                }
                saved.update(
                    input_ids_sha256=hashlib.sha256(
                        json.dumps(row["input_ids"]).encode()
                    ).hexdigest(),
                    batch_index=batch_index,
                    batch_elapsed_seconds=elapsed,
                    output=result,
                )
                stream.write(json.dumps(saved, ensure_ascii=False) + "\n")
            stream.flush()


def read_rows(path):
    return [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]


def summarize(rows):
    batches = {row["batch_index"]: row["batch_elapsed_seconds"] for row in rows}
    seconds = sum(batches.values())
    metadata = [row["output"]["meta_info"] for row in rows]
    tokens = sum(meta["completion_tokens"] for meta in metadata)
    verifies = sum(meta.get("spec_verify_ct", 0) for meta in metadata)
    correct = sum(meta.get("spec_num_correct_drafts", 0) for meta in metadata)
    proposed = sum(meta.get("spec_num_proposed_drafts", 0) for meta in metadata)
    return {
        "turns": len(rows),
        "batches": len(batches),
        "output_tokens": tokens,
        "total_seconds": seconds,
        "tokens_per_second": tokens / seconds if seconds else None,
        "native_verify_cycles": verifies,
        "native_correct_draft_tokens": correct,
        "native_proposed_draft_tokens": proposed,
        "native_acceptance_rate": correct / proposed if proposed else None,
        "native_mean_accept_length": tokens / verifies if verifies else None,
    }


def run_phase(
    *,
    options,
    sampling,
    output,
    records,
    batch_size,
    warmup,
    replay_path=None,
    enable_thinking=False,
    reasoning_effort=None,
):
    import sglang as sgl
    from transformers import AutoTokenizer

    if replay_path is None:
        tokenizer = AutoTokenizer.from_pretrained(
            options["model_path"], trust_remote_code=options["trust_remote_code"]
        )
        processor = None
        if options.get("enable_multimodal") and type(tokenizer).__name__ != "Qwen4Tokenizer":
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(
                options["model_path"], trust_remote_code=options["trust_remote_code"]
            )
        batches = request_batches(
            records,
            tokenizer,
            batch_size,
            processor=processor,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
    else:
        batches = replay_batches(read_rows(replay_path))
    engine = sgl.Engine(**options)
    try:
        evaluate_batches(
            engine, batches, sampling, output=output, warmup=warmup,
            tokenizer=tokenizer if replay_path is None else None,
        )
    finally:
        engine.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument(
        "--mode", choices=("compare", "ar", "speculative"), default="compare"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompts", type=Path)
    source.add_argument(
        "--dataset", help="Built-in name: " + ", ".join(BUILTIN_DATASETS)
    )
    parser.add_argument("--dataset-path-file", type=Path)
    parser.add_argument("--dataset-cache-dir", type=Path)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.warmup < 0 or args.max_new_tokens < 1:
        parser.error(
            "batch-size/max-new-tokens must be positive and warmup nonnegative"
        )
    if args.output.suffix != ".json":
        parser.error("--output must name a .json summary")
    dataset = args.prompts or args.dataset
    tokenizer = None
    if str(dataset) in LENGTH_FILTERED:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.target_model, trust_remote_code=args.trust_remote_code
        )
    records, provenance = load_records(
        dataset,
        dataset_path_file=args.dataset_path_file,
        cache_dir=args.dataset_cache_dir,
        max_samples=args.max_samples,
        seed=args.seed,
        tokenizer=tokenizer,
    )
    if not records:
        parser.error("The benchmark dataset is empty")
    args.multimodal = args.multimodal or any(record.get("image") for record in records)
    modes = ("speculative", "ar") if args.mode == "compare" else (args.mode,)
    options = {
        mode: engine_options(args, speculative=mode == "speculative") for mode in modes
    }
    sampling = sampling_options(args)
    paths = {}
    rows = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        path = args.output.with_suffix(f".{mode}.jsonl")
        # Separate processes release all target/draft memory before the next phase.
        process = multiprocessing.get_context("spawn").Process(
            target=run_phase,
            kwargs=dict(
                options=options[mode],
                sampling=sampling,
                output=path,
                records=records,
                batch_size=args.batch_size,
                warmup=args.warmup,
                enable_thinking=args.enable_thinking,
                reasoning_effort=args.reasoning_effort,
                replay_path=paths.get("speculative") if mode == "ar" else None,
            ),
        )
        process.start()
        process.join()
        if process.exitcode:
            raise RuntimeError(
                f"{mode} benchmark process exited with code {process.exitcode}"
            )
        paths[mode] = str(path.resolve())
        rows[mode] = read_rows(path)
    summaries = {mode: summarize(values) for mode, values in rows.items()}
    speedup = None
    if args.mode == "compare":
        for spec, ar in zip(rows["speculative"], rows["ar"], strict=True):
            if (spec["id"], spec["turn"], spec["input_ids"]) != (
                ar["id"],
                ar["turn"],
                ar["input_ids"],
            ):
                raise ValueError("AR and speculative requests do not match")
        ar_rate = summaries["ar"]["tokens_per_second"]
        speedup = (
            summaries["speculative"]["tokens_per_second"] / ar_rate if ar_rate else None
        )
    block_size = options.get("speculative", {}).get("speculative_num_draft_tokens")
    report = {
        "benchmark": "sglang_native_throughput",
        "mode": args.mode,
        "samples": len(records),
        "batch_size": args.batch_size,
        "warmup_per_batch_size": args.warmup,
        "sampling": sampling,
        "seed": args.seed,
        "thinking": args.enable_thinking,
        "reasoning_effort": args.reasoning_effort,
        "dataset": provenance,
        "engine_options": options,
        "checkpoint_block_size": block_size,
        "runtime_block_size": block_size,
        "draft_tokens_per_cycle": block_size - 1 if block_size is not None else None,
        "verify_window": block_size,
        "token_alignment": "anchor_plus_draft; target row j predicts draft token j",
        "phase_order": list(modes),
        "multi_turn_history": "speculative responses shared by both phases"
        if args.mode == "compare"
        else "current method responses",
        "timing": "blocking Engine.generate; includes scheduling, IPC, detokenization; excludes model loading, warmup, prompt tokenization and file I/O",
        "acceptance": "native SGLang counters, including EOS/budget boundary effects; not HF uncensored-cycle metrics",
        "summary": summaries,
        "token_weighted_speedup": speedup,
        "results_paths": paths,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
